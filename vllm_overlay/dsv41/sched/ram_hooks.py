# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 sched/ram_hooks: the scheduler's side of the RAM tier (KVO / KVOX / KVOX2), route C's row rule and the
COLDDIAG boot, as methods ``Scheduler`` inherits (the names did not change; ``self`` is the scheduler).

The scheduler talks to the RAM tier only through the connector's ``ram_*`` methods:
``self._ram`` is the connector when it is the RAM tier (``is_dsv41_ram_tier``), else None; ``_b2_init`` sets it.
With the RAM tier its capture of evicted blocks, pre-copy and entry loads are always on: ``self._ram is not None`` is
the one condition (the connector's old ``dsv41_evict_store`` / ``dsv41_precopy`` / ``dsv41_early_load`` were folded).
``DSV41_KVO_CARRIER_MS`` (unset in production: 200) is the constant ``_KVO_CARRIER_S``.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from vllm.dsv41.kv.route_c import scratch_group_ids, tail_window
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.request import Request

logger = init_logger(__name__)

_KVO_CARRIER_S = 0.2  # dsv41 KVO: a lifecycle carrier P at most this often while stores are pending, s


class RamHooksMixin:
    """The RAM-tier hooks, route C's row rule and the COLDDIAG boot on the scheduler."""

    _cold = None  # dsv41 COLDDIAG: also off on objects built without __init__

    def _route_c_setup(self, kv_cache_config) -> None:
        """``Scheduler.__init__``, after the prefix replay windows: route C's tail window (0 without route C).  The
        KV cache manager's coordinator gets it too (``dsv41_tail_window``): the prompt-end retention also keeps the
        tail a capped hit lands on (replay_boundaries)."""
        # dsv41 route C (formerly DSV41_SWA_TAILS): the decoder-side trim's window groups are
        # per-request scratch; a prefix hit leaves at least that window of new tokens (so no trimmed layer reads a
        # cached position) and sets the request's decoder floor (the trimmed layers' window starts at the hit).
        self.swa_tail_window = tail_window(kv_cache_config)
        assert not (self.swa_tail_window and self.prefix_replay_tokens), "dsv41 route C replays nothing"

    def _cold_boot(self, kv_cache_config, hash_block_size) -> None:
        """Was the COLDDIAG block of ``Scheduler.__init__`` (called from the same place, after the connector is
        bound to the KV cache manager)."""
        # dsv41 COLDDIAG: per-request "why cold" record and line.
        from vllm.v1.core.sched import dsv41_colddiag as _dsv41_colddiag

        self._cold = _dsv41_colddiag.setup(
            kv_cache_config,
            self.kv_cache_manager.block_pool,
            getattr(getattr(self.connector, "scheduler_manager", None), "cpu_block_pool", None),
            hash_block_size,
            self.dcp_world_size,
            bool(self.cache_config.enable_prefix_caching),
            self.requests,
        )
        if self._cold is not None:  # dsv41 1111: per-group hit depth of each tier in the record
            self._cold.gpu_coord = self.kv_cache_manager.coordinator
            self._cold.ram_coord = getattr(
                getattr(self.connector, "scheduler_manager", None), "cpu_coordinator", None
            )
            if self.swa_tail_window:  # dsv41 route C: the scratch window groups are never looked up (-1)
                self._cold.replay_gids = scratch_group_ids(kv_cache_config)

    def _kvo_carrier_due(self) -> bool:  # dsv41 KVO
        """A zero-token P every KVO_CARRIER_S while the offload has stores queued or in flight: only P replies come
        from every rank, so store completions (and finish-time stores) would otherwise wait for the next prefill
        with their GPU blocks pinned."""
        c = self.connector
        if c is None or not c.has_pending_push_work():
            return False
        return time.monotonic() - self._kvo_last_p >= _KVO_CARRIER_S

    def _kvo_should_wait_for_pins(self, bp) -> bool:  # dsv41 KVOX2
        """_b2_should_wait_for_fenced with the blocks pinned by RAM pre-copies counted as waitable; when the pins
        are what makes it wait, new pre-copies pause (the wait lasts at most until the outstanding ones report)."""
        pinned = bp.num_pinned()
        held = bp.b2_num_fenced + pinned
        wait = held > 0 and bp.get_num_free_blocks() + held >= self.kv_cache_manager.b2_last_need
        if wait and pinned:
            self._ram.ram_precopy_pressure()
        return wait

    def _kvo_precopy_quiet(self, so) -> bool:  # dsv41 KVOX2
        """Idle / decode-only: no tokens in this P, no P with tokens unprocessed, nothing waiting."""
        return bool(
            self._ram is not None
            and so.total_num_scheduled_tokens == 0
            and self._kvo_p_tok_seq <= self._b2_done[0]
            and not self.waiting
            and not self.kv_holding_waiting
            and not self.async_kv_waiting
        )

    def _route_c_floor(self, request: Request, num_hit_tokens: int) -> int:
        # dsv41 route C: nothing replays; the trimmed layers' window starts at the hit.  The cap leaves at least
        # one window of new tokens: decode rows and the drafter (no floor) rely on it (v2).
        assert num_hit_tokens == 0 or request.num_tokens - num_hit_tokens >= self.swa_tail_window, (
            request.request_id, num_hit_tokens, request.num_tokens)
        request.decoder_floor = num_hit_tokens
        return 0

    def _route_c_cap(self, request: Request, max_cache_hit_length):
        """dsv41 route C: the local prefix hit's cap.  Was ``Scheduler.schedule``'s WAITING
        loop before the local lookup."""
        if not self.swa_tail_window:
            return max_cache_hit_length
        # dsv41 route C: leave at least one window of new tokens.  A request
        # that keeps every prompt row (prompt logprobs, routed experts) is not trimmed, so its rows
        # after a hit would read the trimmed layers' window from the floor: no hit (v2).
        tail_cap = max(0, request.num_tokens - self.swa_tail_window)
        if self._dsv41_keeps_rows(request):
            tail_cap = 0
        max_cache_hit_length = (
            tail_cap
            if max_cache_hit_length is None
            else min(max_cache_hit_length, tail_cap)
        )
        return max_cache_hit_length

    def _route_c_ext(self, request: Request, ext_tokens, load_kv_async, block_aligned_local):
        """dsv41 route C: external-hit rules extracted from ``Scheduler.schedule``'s WAITING
        loop after the connector lookup."""
        if self.swa_tail_window and self._dsv41_keeps_rows(request):
            # dsv41 route C: skip external hit for requests that keep every row
            # (prompt logprobs already skip external reads; routed experts do not).
            ext_tokens, load_kv_async = 0, False
        if (
            self.swa_tail_window
            and ext_tokens
            and block_aligned_local + ext_tokens
            > request.num_tokens - self.swa_tail_window
        ):
            # dsv41 route C: the RAM tier caps its lookup the same way (tail_window); a longer
            # external hit cannot be cut back (its window tail ends at the reported length), so it
            # is not used at all.  Should not happen.
            logger.warning_once(
                "dsv41 route C: an external hit past the tail cap was dropped"
            )
            ext_tokens, load_kv_async = 0, False
        return ext_tokens, load_kv_async

    def _ram_take_plan(self, request: Request, num_external_computed_tokens, load_kv_async):
        """dsv41 neon-cross-tier: take the RAM tier's stitch plan of this request (its lookup made it) and check its
        length against the external hit; a mismatch drops the plan and the external hit.  Was
        ``Scheduler.schedule``'s WAITING loop after the external lookup."""
        stitched_plan = (  # dsv41 neon-cross-tier
            self._ram.ram_plan(request.request_id)
            if self._ram is not None
            else None
        )
        if stitched_plan is not None:
            if num_external_computed_tokens != stitched_plan.ext_tokens:
                num_external_computed_tokens = 0
                load_kv_async = False
                self._ram.ram_drop_plan(request.request_id)
                stitched_plan = None
            elif stitched_plan.shared_prefix_boundary > request.shared_prefix_boundary:
                request.shared_prefix_boundary = stitched_plan.shared_prefix_boundary
        return stitched_plan, num_external_computed_tokens, load_kv_async

    def _ram_drop_plan(self, request: Request, stitched_plan) -> None:
        """dsv41 neon-cross-tier: a request that is not admitted after all (zero tokens) gives its stitch plan
        back.  Was ``Scheduler.schedule``'s WAITING loop."""
        if stitched_plan is not None and self.connector is not None:  # dsv41 neon-cross-tier
            self._ram.ram_drop_plan(request.request_id)

    def _ram_note_early_load(self, request_id) -> None:
        """dsv41 KVOX2: after a P's ``update_state_after_alloc``, the blocks its early sync load writes are kept
        off this P's zeroing.  Was ``Scheduler.schedule``'s WAITING loop."""
        if self._ram is not None and self.needs_kv_cache_zeroing:  # dsv41 KVOX2
            # the early load writes these blocks BEFORE this P's zeroing would run: never zero them
            # (the load overwrites every byte of each, as the late load did after the zeroing)
            self._skip_zero_block_ids.update(self._ram.ram_load_gpu_blocks(request_id))

    def _dsv41_keeps_rows(self, request: Request) -> bool:
        """dsv41 route C: the worker keeps every prompt row of this request (model_state ``_keeps_rows_np``)."""
        params = request.sampling_params
        return (
            params is not None
            and (params.prompt_logprobs is not None or getattr(params, "prompt_logprob_token_ids", None) is not None)
        ) or bool(getattr(getattr(self.vllm_config, "aux_output_config", None), "enable_return_routed_experts", False))
