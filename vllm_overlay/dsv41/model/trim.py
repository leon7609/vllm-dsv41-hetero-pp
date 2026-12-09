# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 v2 model/trim: the decoder-side trim across pipeline ranks.

When the last KV source layer opens a pipeline stage, its rank writes every row's KV and runs on the replay batch,
and every later rank runs all of its layers on it (the hops carry every row: the full wire).  Three hosts take a
part each, as a base class:

  PipelineTrimMixin    DeepseekV4Model (nvidia/model.py): the boot decision and refusals (``_dsv41_rpp_init``,
                       called from ``__init__`` with the ``DecoderReplayLayers`` class), the trim's layer check and
                       the hop's tag
  TrimStateMixin       DeepseekV41ModelState (nvidia/model_state.py): the tag the previous rank's hop must carry,
                       and the replay batch's own metadata builders at boot
  ReplayLayersPPMixin  DecoderReplayLayers (decoder_replay_layers.py): one rank's share of a replay batch

The replay code comes from those files.  Nothing here imports a host file: ``DecoderReplayLayers`` is a parameter,
``DeepseekV4DecoderLayer`` and ``ReplayBatch`` are string annotations / a string cast.
"""

import typing
from itertools import islice

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.distributed.utils import get_pp_indices
from vllm.forward_context import override_forward_context
from vllm.logger import init_logger
from vllm.utils import dsv41_replay_pp as _rpp
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


def _dsv41_trim_check_layer(layer: int, cut: int, end_layer: int) -> int:
    """The layer whose window cache must be bounded-replay for the decoder-side trim starting at ``layer`` on a rank
    ending at ``end_layer``.  dsv41 route C (dsv41 v2: fixed): the cut layer's cache is prefix-cacheable (it writes
    every row's window KV), so the cut is checked on the first trimmed layer when this rank holds it."""
    if layer == cut and cut + 1 < end_layer:
        return cut + 1
    return layer


class PipelineTrimMixin:
    """DeepseekV4Model's part: decide at boot, check the trimmed layers, tag the hops."""

    def _dsv41_trim_layer_ok(self, layer: int, cut: int) -> bool:
        """The decoder-side trim needs the layers it trims to keep no prefix-cached window: their window cache is
        bounded-replay (upstream, the complete version); see ``_dsv41_trim_check_layer``."""
        chk = _dsv41_trim_check_layer(layer, cut, self.end_layer)
        return bool(self.layers[chk].attn.swa_cache_layer.bounded_replay)


    def _dsv41_rpp_init(self, vllm_config: VllmConfig, cut: int, DecoderReplayLayers: type) -> bool:
        """dsv41 RPP: decoder replay when the last KV source layer opens a pipeline rank.

        The rank holding the cut writes its KV for every row and runs on the replay batch; every later rank runs
        all of its layers on it.  Returns False on a rank before the cut and without pipeline parallelism (then
        upstream's single-rank rule applies).  Every rank evaluates the same refusals, so all of them raise.
        """
        pp = get_pp_group()
        if pp.world_size <= 1:
            logger.info_once("%s: decoder replay over PP has no effect without pipeline parallelism", _rpp.MARK)
            return False
        config = self.config
        num_layers = config.num_hidden_layers
        ranges = [get_pp_indices(num_layers, r, pp.world_size) for r in range(pp.world_size)]
        if any(start < cut < end == num_layers for start, end in ranges):
            # One stage holds the cut, not as its first layer, and every later layer: upstream's own rule.
            return False
        reason = self._dsv41_rpp_refusal(vllm_config, cut)
        mode = None
        if not reason:
            try:
                mode = _rpp.rank_mode(ranges, pp.rank_in_group, cut)
            except ValueError as e:
                reason = str(e)
        first = cut if mode == "cut" else self.start_layer
        if not reason and mode is not None:
            chk = _dsv41_trim_check_layer(first, cut, self.end_layer)
            if not self.layers[chk].attn.swa_cache_layer.bounded_replay:
                reason = "layer %d's sliding-window cache has bounded replay off" % chk
        if reason:
            raise RuntimeError("%s: decoder replay over PP refused: %s" % (_rpp.MARK, reason))
        if mode is None:
            return False
        assert (self.start_layer, self.end_layer) == tuple(ranges[pp.rank_in_group])
        metadata_prefixes = set()
        for layer in islice(self.layers, first, self.end_layer):
            attn = typing.cast("DeepseekV4DecoderLayer", layer).attn
            metadata_prefixes.add(attn.swa_cache_layer.prefix)
            if attn.compressed_cache_prefix is not None:
                metadata_prefixes.add(attn.compressed_cache_prefix)
            if attn.indexer is not None:
                metadata_prefixes.add(attn.indexer.k_cache.prefix)
        cut_layer = self.layers[cut] if mode == "cut" else None
        if cut_layer is not None:
            assert cut_layer.attn.compress_ratio <= 1
        plan = _rpp.RankPlan(mode)
        self.decoder_replay_start = first
        self.decoder_replay_layers = DecoderReplayLayers(
            config.sliding_window,
            self._run_replay_layers,
            cut_layer.write_kv if cut_layer is not None else _rpp.no_batch_kv,
            metadata_prefixes,
            cut_layer.attn.swa_cache_layer.prefix if cut_layer is not None else None,
            lambda: any(i < first for i in self.aux_hidden_state_layers),
            pp=plan,
        )
        # Aux state i is the post of layer i - 1: the layers after this rank's first capture first + 1 .. end - 1,
        # the collapse captures end.
        self.decoder_replay_layers.local_aux = lambda: [
            i for i in self.aux_hidden_state_layers if first < i <= self.end_layer
        ]
        self._dsv41_rpp = plan
        logger.info(
            "dsv41 RPP rank %d: decoder replay over PP (%s, wire %s), layers %d-%d on the last %d rows%s",
            pp.rank_in_group,
            mode,
            "full",
            first,
            self.end_layer - 1,
            config.sliding_window,
            "; layer %d writes its KV for every row" % cut if mode == "cut" else "",
        )
        return True


    def _dsv41_rpp_refusal(self, vllm_config: VllmConfig, cut: int) -> str:
        """dsv41 RPP: "" or why this configuration cannot replay across ranks; rank-independent."""
        parallel_config = vllm_config.parallel_config
        spec_config = vllm_config.speculative_config
        draft_config = spec_config.draft_model_config if spec_config else None
        draft_hf_config = getattr(draft_config, "hf_config", None)
        draft_window = getattr(draft_hf_config, "sliding_window", None)
        draft_layer_types = getattr(draft_hf_config, "layer_types", None) or ()
        window = self.config.sliding_window
        # dsv41 v2: the switch-combination refusals (B2 without REPLAY_B2, the rows wire, the KV connector keys) are
        # gone with the switches; profile.check_host checks the RAM tier connector.
        if not vllm_config.cache_config.swa_bounded_replay:
            return "SWA bounded replay is off (--no-swa-bounded-replay)"
        if (
            parallel_config.tensor_parallel_size != 1
            or parallel_config.prefill_context_parallel_size != 1
            or parallel_config.data_parallel_size != 1
            or self.use_sequence_parallel
            or parallel_config.use_ubatching
        ):
            return "needs TP=1, PCP=1, DP=1 and no microbatching"
        if vllm_config.lora_config is not None:
            return "LoRA is configured"
        if any(i >= cut for i in getattr(self.config, "engram_layer_ids", ())):
            return "an Engram layer sits at or after the last KV source layer"
        if draft_config is not None and (
            draft_window is None
            or draft_window > window
            or any(t != "sliding_attention" for t in draft_layer_types)
        ):
            return (
                f"the drafter (sliding window {draft_window}) reads hidden states "
                f"outside the target's {window}-token window"
            )
        if getattr(spec_config, "enable_adaptive_verification", False):
            # The decodes' row boundaries then exist on the device only; the agreement tag cannot see them.
            return "adaptive verification is on"
        return ""

    def _dsv41_route_c_check(self) -> None:
        """dsv41 route C (fixed): refuse a rank whose layers hold per-request window caches without the decoder-side
        trim; boot only, from ``DeepseekV4Model.__init__`` right after the trim's decision."""
        if (
            self.decoder_replay_layers is None
            and any(
                typing.cast("DeepseekV4DecoderLayer", layer).attn.swa_cache_layer.bounded_replay
                for layer in islice(self.layers, self.start_layer, self.end_layer)
            )
        ):
            # dsv41 route C (v2): the scratch window groups get the request's floor only through the
            # decoder-side trim's model state; without it they would read window KV no step of the request wrote.
            raise RuntimeError(
                "dsv41 route C refused: layers %d-%d hold per-request window caches but the decoder-side trim did not "
                "start on this rank (bounded replay off, or the cut is not a stage's first layer)"
                % (self.start_layer, self.end_layer - 1)
            )

    def _dsv41_rpp_tag(self, tensors: dict, late_aux: list) -> None:
        """dsv41 RPP: mark a hop computed on the replay batch (a non-tensor entry both transports carry)."""
        assert self.decoder_replay_layers is not None and self._dsv41_rpp is not None
        replay_batch = self.decoder_replay_layers.replay_batch
        if replay_batch is None:
            return
        assert replay_batch.pp_tag is not None
        tensors[_rpp.TAG_KEY] = replay_batch.pp_tag


class TrimStateMixin:
    """Track the expected hop tag and manage replay metadata across KV cache setup."""

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        # dsv41 RPK: the group indices below are taken at the first
        # prepare_attn, which the memory profiling's capture makes against a
        # rank-local KV cache config. The real config is the global group list
        # projected per worker, with other indices under pipeline parallel: the
        # pad kernel then padded a sliding-window group (or a row past the
        # table) and the replayed rows rewrote the cached KV.
        self._replay = None
        if self.decoder_replay_layers is not None:
            self._replay_attn_groups = None

    def dsv41_rpp_expect(self) -> tuple[int, int, int] | None:
        """dsv41 RPP: the tag the previous rank's hop must carry for the step just prepared: this rank's own
        replay batch on a rank past the cut, None otherwise (the cut rank starts the replay batch)."""
        plan = self._dsv41_rpp
        if plan is None or not plan.expects_tag:
            return None
        assert self.decoder_replay_layers is not None
        replay_batch = self.decoder_replay_layers.replay_batch
        return None if replay_batch is None else replay_batch.pp_tag


    def dsv41_rpp_boot(self, attn_groups: list[list[AttentionGroup]]) -> None:
        """dsv41 RPP: build the replay batch's own metadata builders once the KV cache is bound, so their
        buffers are allocated at boot on the replaying ranks and not at the first trimmed step in service."""
        layers = self.decoder_replay_layers
        if self._dsv41_rpp is None or layers is None:
            return
        # dsv41 v2: the rows wire's refusal (aux states captured on a non-last rank) is gone with the rows wire.
        if self._replay_attn_groups is None:
            self._replay_attn_groups = (
                self._copy_attn_groups(attn_groups, layers.metadata_prefixes),
                self._copy_attn_groups(attn_groups, {layers.first_swa_prefix}),
            )

class ReplayLayersPPMixin:
    """DecoderReplayLayers' part: one rank's share of a replay batch."""

    def _run_pp(
        self,
        replay_batch: "ReplayBatch",
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor,
        post_mix: torch.Tensor | None,
        res_mix: torch.Tensor | None,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        """dsv41 RPP: one rank's share of a replay batch that spans pipeline ranks.

        ``positions``, ``input_ids`` and the layer state from the previous rank hold every row of the step (the
        hops carry every row); this rank selects the replay batch's rows and scatters its outputs back to the
        step's rows.
        """
        pp = self.pp
        assert pp is not None and replay_batch.run_graph is None
        assert replay_batch.num_padded is None
        rows = replay_batch.rows
        num_tokens, num_rows = positions.shape[0], rows.numel()
        state = (hidden_states, pre_mix, post_mix, res_mix, residual)
        want = num_tokens
        bad = [tuple(t.shape) for t in state if t is not None and t.shape[0] != want]
        if bad:
            raise RuntimeError(
                "%s: layer state with %s rows on a %s rank; the step has %d rows, the replay batch %d"
                % (_rpp.MARK, bad, pp.mode, num_tokens, num_rows)
            )
        state = tuple(None if t is None else t.index_select(0, rows) for t in state)
        hidden_states, pre_mix, post_mix, res_mix, residual = state
        with override_forward_context(replay_batch.forward_context):
            row_outputs = self.run_layers(
                hidden_states,
                positions.index_select(0, rows),
                None if input_ids is None else input_ids.index_select(0, rows),
                pre_mix,
                post_mix,
                res_mix,
                residual,
            )
        # The trimmed rows' outputs stay zero; nothing reads them.
        return tuple(
            out.new_zeros((num_tokens, *out.shape[1:])).index_copy_(
                0, rows, out[:num_rows]
            )
            for out in row_outputs
        )
