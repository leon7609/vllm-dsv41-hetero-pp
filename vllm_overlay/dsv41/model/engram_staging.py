# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 v2 model/engram_staging: the runner-side row staging of disk-backed Engram tables.

``DeepseekV41ModelState`` keeps the backbone when ``has_disk_engram`` and calls ``stage_engram_rows`` in
``prepare_inputs``, eagerly before each forward (the row gather needs a host round trip).

  DiskEngramStagingMixin  DeepseekV4Model (nvidia/model.py): which local layers stage rows, and the staging
  EngramFeedStateMixin    DeepseekV41ModelState (nvidia/model_state.py): the B2 relay's decode feed of the host
                          mirror (dsv41 neon-engram; called from dsv41/b2/runner_mixin.py)

Import order: ``mm_preprocess`` lives in ``vllm.models.deepseek_v41``, whose ``__init__`` imports the model, which
imports this module; the engine always enters through that package (the model, the model state), so this module is
never the first one imported.  Importing it on its own first is a circular import.
"""

from itertools import islice

import torch

from vllm.models.deepseek_v41.common.mm_preprocess import image_sentinel_mask


class DiskEngramStagingMixin:
    """DeepseekV4Model's part: which local layers stage rows, and the staging."""

    @property
    def has_disk_engram(self) -> bool:
        """Any local engram layer whose table is served from disk."""
        return self.engram_hash is not None and any(
            getattr(layer, "engram", None) is not None
            and layer.engram.rows_staged_by_runner
            for layer in islice(self.layers, self.start_layer, self.end_layer)
        )


    def stage_engram_rows(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
        lookback_token_ids: torch.Tensor,
        neon_host_tokens: int = 0,  # dsv41 neon-engram
    ) -> None:
        """Runner-side (eager, pre-forward) row staging for disk-backed tables:
        recompute the n-gram hashes from the inputs the forward will see and
        gather the rows into each layer's ``staged_rows``."""
        assert self.engram_hash is not None
        if not self.engram_hash.ensure_cache():
            return  # KV cache unbound (profile run): the forward skips engram too
        if neon_host_tokens > 0:  # dsv41 neon-engram: skip GPU _hash_ids_kernel when host plan proved all rows
            for layer in islice(self.layers, self.start_layer, self.end_layer):
                engram = getattr(layer, "engram", None)
                if engram is not None and engram.rows_staged_by_runner:
                    engram.prepare_embeddings_host(neon_host_tokens)
            return
        image_mask = image_sentinel_mask(input_ids)
        engram_hashes = self.engram_hash(
            input_ids,
            positions,
            query_start_loc,
            image_mask,
            lookback_token_ids,
            image_sentinel_mask(lookback_token_ids),
        )
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            engram = getattr(layer, "engram", None)
            if engram is not None and engram.rows_staged_by_runner:
                engram.prepare_embeddings(engram_hashes[:, engram.layer_hash_index])


class EngramFeedStateMixin:
    """Feed the host mirror from the B2 relay and release its per-request state."""

    def remove_request(self, req_id: str) -> None:  # dsv41 neon-engram
        if self._neon_engram is not None:
            self._neon_engram.remove_request(req_id)
        super().remove_request(req_id)

    def dsv41_neon_engram_feed(self, idx, sampled, num_sampled, num_rejected, draft) -> None:  # dsv41 neon-engram
        if self._neon_engram is not None:
            self._neon_engram.feed_relay(idx, sampled, num_sampled, num_rejected, draft)
