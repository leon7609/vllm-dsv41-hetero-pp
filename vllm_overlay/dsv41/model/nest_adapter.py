# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 v2 model/nest_adapter: the model's side of B2 decode nesting.

A decode micro-batch nested between two layers of a prefill forward shares the backbone and the model state with it.

  B2NestAdapterMixin  DeepseekV4Model (nvidia/model.py): the B2NestAdapter members of dsv41_b2_lanes (bar the
                      ``b2_layer_hook`` attribute, set in ``__init__``): the buffers to stash, the memos to drop,
                      whether the rank quiesces, the drafter's aux-state refusal
  NestStateMixin      DeepseekV41ModelState (nvidia/model_state.py): the replay starts to stash and the outer
                      prefill's replay batch around a nested decode (dsv41 RPP)

Moved from those files unchanged.
"""

from itertools import islice

import torch


class B2NestAdapterMixin:
    """DeepseekV4Model's part: the model adapter of decode nesting."""

    # dsv41 B2: the model adapter of decode nesting (dsv41_b2_lanes.B2NestAdapter), the seam for the next model.
    def b2_nest_buffers(self) -> list[tuple[str, torch.Tensor]]:
        """NEST' audit: token-row buffers an outer prefill forward writes in one layer and
        reads in a later one (or ships after its last layer) on this rank, which a decode micro-batch nested
        between two of its layers would overwrite: the shared top-k buffer, the candidate buffer (ranks that run
        or receive the candidate layer) and the runner-staged Engram rows of this rank's Engram layers."""
        if self.engram_batch is not None:
            raise RuntimeError("[B2] the EngramBatch staging (DP-sharded tables) is not stashed by NEST'")
        out: list[tuple[str, torch.Tensor]] = [("topk", self.topk_indices_buffer)]
        cand_src = getattr(self.config, "candidate_source_layer_id", -1)
        if self.candidate_block_buffer is not None and cand_src >= 0 and self.end_layer > cand_src:
            out.append(("cand", self.candidate_block_buffer))
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            engram = getattr(layer, "engram", None)
            rows = getattr(engram, "staged_rows", None) if engram is not None else None
            if rows is not None:
                out.append(("engram%d" % engram.layer_hash_index, rows))
        return out


    def b2_after_nest(self) -> None:
        """The ragged top-k memos live for one forward and are keyed by compress ratio or prefix only: a nested
        decode resets and refills them for its own rows, so the outer prefill's later layers would attend over the
        decode's global block ids.  Emptied, they rebuild from the restored top-k buffer."""
        layers = getattr(self, "_b2_memo_layers", None)
        if layers is None:
            layers = self._b2_memo_layers = [m for m in self.modules() if hasattr(m, "_topk_ragged_cache")]
        for layer in layers:
            layer._topk_ragged_cache = {}
            layer._prefill_topk_ragged_cache = {}


    def b2_quiesce_rank(self) -> bool:
        """A rank with Engram rows: the decode prologue stages them (a host round trip that syncs the stream), so
        a nested decode waits until the outer prefill's queued layers have finished."""
        return any(name.startswith("engram") for name, _ in self.b2_nest_buffers())


    def b2_aux_states_local(self, speculative_config, use_aux_hidden_state_outputs) -> str:
        """R9: NEST' does not stash the drafter's target state (_mtp_hidden_buffer); DSpark reads the aux hidden
        states, allocated per layer, so a drafter on this rank needs its aux layers local."""
        aux = tuple(self.aux_hidden_state_layers or ())
        here = [x for x in aux if self.start_layer < x <= self.end_layer]
        if not use_aux_hidden_state_outputs or len(here) != len(aux) or not here:
            return (
                "needs every aux hidden state on this rank's layers (aux layers %s, layers %d-%d, "
                "use_aux_hidden_state_outputs=%s): NEST' does not stash the target hidden-state buffer, and "
                "upstream's PP relay would hand it views of a landing slot"
                % (aux, self.start_layer, self.end_layer, use_aux_hidden_state_outputs)
            )
        return ""



class NestStateMixin:
    """DeepseekV41ModelState's part: its replay state around a nested decode."""

    # dsv41 RPP: the model state's part of B2 nesting.  A decode
    # nested between two layers of a prefill forward runs this state's prepare_attn: it uploads its own replay
    # starts over the prefill's rows and resets the replay batch.
    def b2_nest_buffers(self) -> list[tuple[str, torch.Tensor]]:
        """Device rows the outer prefill's later layers still read: stashed around a nested decode unit."""
        return [("replay_start", self._replay_start)]


    def b2_before_nest(self) -> None:
        """The outer prefill's replay batch, which the nested decode's prepare_attn resets."""
        layers = self.decoder_replay_layers
        self._b2_outer_replay_batch = (None if layers is None else layers.replay_batch,)


    def b2_after_nest(self) -> None:
        saved = self.__dict__.pop("_b2_outer_replay_batch", None)
        if saved is None:
            raise RuntimeError("[B2] replay state restored without a stash")
        layers = self.decoder_replay_layers
        if layers is not None:
            if layers.replay_batch is not None:
                raise RuntimeError("[B2] a nested decode built a replay batch")
            layers.replay_batch = saved[0]
