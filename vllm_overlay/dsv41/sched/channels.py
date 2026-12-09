# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 sched/channels: the scheduler half of B2, "decode nested into prefill", plus D43 / D44 / V1, as methods ``Scheduler`` inherits (the names did
not change; ``self`` is the scheduler).

Two channels.  P (b2_chan 0): prefill chunks, waiting admission and every lifecycle event (finished / preempted ids,
mm frees, CoW copies); a 0-token P carries lifecycle when nothing else is due.  D (b2_chan 1): pure decode rows (with
their spec tokens), nothing else.  Never a mixed micro-batch.  Each channel has its own contiguous chan_seq; every
sent MB has a unique b2_mb_id (the build step).  Decode eligibility is data dependency only (no s + pp cadence):
<= N MBs of a request in flight (structured output: 1), and a request's first D only after its last P (the one with
its final prefill chunk) was processed.  K1: a released request's blocks stay fenced until both channels processed
its last MBs.  The incarnation gate (``schedule()``'s WAITING loop): a request re-entering through the waiting queue
(resumed after preemption, a streaming session's next turn) is re-added on the workers only once NONE of its earlier
MBs is in flight: a D of it may otherwise still run on some rank after the P that re-adds it.

The runtime shape decides it, no switch: ``profile.pipeline()`` (PP >= 2) runs ``_b2_init``; the boot refusals
(was ``dsv41_b2.check_config``) are ``profile.check_host``.  The scheduler shares its D quota and nesting threshold with the worker through ``profile``.
The V1 thresholds are defined here.  Was the ``_b2_*`` / D43 / D44 methods of ``v1/core/sched/scheduler.py`` and
``v1/core/sched/dsv41_b2.py`` (``Knobs``; its ``B2_P`` / ``B2_D`` channel constants had no reader and went).
"""
from __future__ import annotations

import itertools
import time
from typing import TYPE_CHECKING

from vllm.dsv41 import config, profile
from vllm.logger import init_logger
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import DraftTokenIds
    from vllm.v1.request import Request

logger = init_logger(__name__)


B2_P_DEC_CHUNK = 1024  # original DSV41_B2_P_DEC_CHUNK
B2_P_DEC_CTX = 131072  # original DSV41_B2_P_DEC_CTX


class Knobs:
    """dsv41 B2: the scheduler's channel policy (was dsv41_b2.Knobs, read from DSV41_B2_*): production's values.

      n             1    in-flight MBs per decoding request (structured output: always 1); g149 PRESEND pre-sends a
                         second D (lone decoder or the FAT cohort, no structured rows)
      d_b           DSV41_B2_D_B       D-channel in-flight quota (the P quota is max_concurrent_batches)
      pace_min      DSV41_B2_PACE_MIN  a P with >= this many tokens (and b2_decoding > 0) arms nesting

    Fixed policy, no attribute (production's values; the boot line still prints them): g144 FAT on (while a P that
    arms nesting is in flight, one D carries every decodable request); g149 cohorts on (PRESEND 2; the HOLD of
    in-flight members is gone: production's hold of 0 ms never held); a D with grammar rows is not nestable.
    """

    def __init__(self):
        self.n = 1
        self.d_b = profile.B2_D_B
        self.pace_min = profile.B2_PACE_MIN

    def describe(self):
        return ("N %d (structured output 1), D quota %d, FAT 1 (P >= %d tokens with decodes), cohort 1, grammar D "
                "nestable 1" % (self.n, self.d_b, self.pace_min))


class B2ChannelsMixin:
    """B2 channels, D43 / D44 and V1 on the scheduler."""

    b2_enabled = False  # off on objects built without __init__

    def _dsv41_boot(self, vllm_config) -> None:
        """``Scheduler.__init__``'s first hook: the boot check of the DSV41_* names (and the config line, once), the
        runtime profile (PP >= 2 = the two-channel runtime), and its boot refusals.  Was its first three lines."""
        config.boot_check()  # dsv41 v2: unregistered DSV41_* names refuse the boot; the config line, once
        profile.resolve(vllm_config)  # dsv41 v2: PP >= 2 = the two-channel runtime
        profile.check_host(vllm_config)  # dsv41 v2: its boot refusals (was dsv41_b2.check_config)

    def _b2_setup(self, vllm_config) -> None:
        """``Scheduler.__init__``'s last hook: the state without the pipeline runtime (``_b2_defaults``), then B2's in
        the pipeline shape (``_b2_init``).  Was its last three lines."""
        self._b2_defaults(vllm_config)  # dsv41 v2: U1, KVO and B2 state off (vllm/dsv41/sched)
        if profile.pipeline():  # dsv41 v2: the two-channel runtime (was DSV41_B2=1)
            self._b2_init(vllm_config)

    def _b2_defaults(self, vllm_config) -> None:
        """Was the block of ``Scheduler.__init__`` before the B2 switch (called from the same place): the values
        without the pipeline runtime (``_b2_init`` sets B2's), and U1 (``AdmissionMixin._u1_init``) in between."""
        self._u1_init(vllm_config)  # dsv41 U1 (admission.py)

        self._kvo_last_p = 0.0  # dsv41 KVO: last P sent (carrier pacing)
        self._kvo_pc_quiet = False  # dsv41 KVOX2: the P being finalized may carry a pre-copy
        self._kvo_p_tok_seq = 0  # dsv41 KVOX2: chan seq of the last sent P with tokens
        # dsv41 KVOX2: blocks an early sync load writes before this P's zeroing runs (never zeroed)
        self._skip_zero_block_ids: set[int] = set()
        self._ram = None  # dsv41 v2: the RAM tier connector (its ram_* interface, ram_hooks.py); set by _b2_init
        # dsv41 B2: two channels (P, D), the B2 design (GLM g140 / g144 / g148 / g149).  Off: False and
        # nothing below is touched.
        self.b2_enabled = False
        self._v1_chunk = 0  # dsv41 V1: off unless B2 (_b2_init)
        self._v1_ctx = 0

    def _apply_output_drafts(self, draft_token_ids: DraftTokenIds) -> None:
        """dsv41 D44: replace the -1 placeholder drafts of structured-output requests with the drafts
        delivered in the batch output (upstream's trim_spec_tokens keeps the reasoning-aware bounds; -1 marks a
        grammar-invalid draft: the bitmask builder stops there and masked verification rejects it)."""
        if not self.b2_enabled:
            return
        for req_id, drafts in zip(
            draft_token_ids.req_ids, draft_token_ids.draft_token_ids
        ):
            request = self.requests.get(req_id)
            if (
                request is None
                or request.is_finished()
                or not request.use_structured_output
                or request.is_prefill_chunk
                or request.num_output_placeholders > 0
                or not request.spec_token_ids
            ):
                # Not a structured decode, or another step of it is still in
                # flight (these are not its current drafts): keep placeholders.
                continue
            width = len(request.spec_token_ids)
            valid = self.structured_output_manager.trim_spec_tokens(request, drafts[:width])
            request.spec_token_ids = valid + [-1] * (width - len(valid))
            request.dsv41_drafts_known = True

    def _b2_init(self, vllm_config: VllmConfig) -> None:  # dsv41 B2
        # dsv41 v2: the boot refusals (was dsv41_b2.check_config) are profile.check_host in Scheduler.__init__; route
        # C replays no prefix, so the SWA bounded replay refusals (RPP, RPK) went with it.
        assert self.prefix_replay_tokens == 0, "dsv41 v2: route C replays no prefix (prefix_replay_tokens 0)"
        k = Knobs()
        # dsv41 D43 / D44 / D44b (decode spreading, output drafts, structured decodes spread) are on with
        # b2_enabled: schedule() and _apply_output_drafts read it.
        self.b2_enabled = True
        self._b2_knobs = k
        self._b2_n = k.n  # g148: per-request in-flight limit (structured output: 1; drafter: refused above 2)
        self._b2_seq = [0, 0]  # last chan_seq issued, per channel (P, D)
        self._b2_done = [0, 0]  # last chan_seq processed, per channel
        self._b2_unproc: dict[int, tuple[int, int]] = {}  # mb_id -> (chan, seq) not processed
        self._b2_relay: dict[int, dict[str, int]] = {}  # D mb_id -> {req_id: relay-source mb_id}
        self._b2_lc_last_d: dict[str, int] = {}  # finished / preempted, not yet drained into a P: last D seq
        self._b2_rows: list[tuple[str, int]] = []  # drained lifecycle entries with d_fence > 0 (worker rows held)
        self._b2_building = -1
        self.b2_stats = {"skip_preempt": 0, "carriers": 0, "so_strip": 0, "d_builds": 0, "fat": 0,
                         "fat_reqs": 0, "cohorts": 0, "presend": 0}
        self._b2_bigp: set[int] = set()  # g144: seqs of in-flight P's that arm nesting
        self._b2_cohort = None  # g149: request ids of the last FULL fat D (every decoding request)
        self.kv_cache_manager.b2_enable()  # K1
        if self.connector is not None:  # dsv41 KVO (the RAM tier, profile.check_host): K1 is the only block fence
            self.defer_block_free = False
            self.defer_async_loads = False
            # dsv41 KVOX / KVOX2: the RAM tier stores evicted blocks, pre-copies and loads at the P's entry
            self._ram = self.connector if getattr(self.connector, "is_dsv41_ram_tier", False) else None  # dsv41 v2
        logger.info(
            "[B2] scheduler: two channels (P, D); %s; first D only after P_last processed; no s+pp cadence; "
            "KV release fenced per channel (K1); D builds cache no blocks (K2)", k.describe(),
        )
        # dsv41 V1: while any request decodes, a prefill chunk whose request already holds >= DSV41_B2_P_DEC_CTX
        # computed tokens is capped at DSV41_B2_P_DEC_CHUNK.  A D that cannot nest at a stage waits for the rest of
        # that stage's P chunk, and long-context chunks are the slow ones.
        self._v1_chunk = B2_P_DEC_CHUNK
        self._v1_ctx = B2_P_DEC_CTX
        if self._v1_chunk >= self.max_num_scheduled_tokens:
            raise ValueError(
                "dsv41 1025 V1: the fixed prefill chunk cap (%d) must be below the scheduled token budget (%d)"
                % (self._v1_chunk, self.max_num_scheduled_tokens)
            )
        self.b2_stats.update(v1_capped=0, v1_held=0)
        logger.info(
            "[V1] DSV41_B2_P_DEC_CHUNK=%d DSV41_B2_P_DEC_CTX=%d: while a request decodes, a prefill chunk "
            "past %d computed tokens takes at most %d tokens (budget %d)",
            self._v1_chunk, self._v1_ctx, self._v1_ctx, self._v1_chunk, self.max_num_scheduled_tokens,
        )

    def _b2_decoding(self) -> list[Request]:  # dsv41 B2
        return [
            r for r in self.running
            if not r.is_prefill_chunk and r.num_computed_tokens >= r.num_prompt_tokens
        ]

    def _b2_d_policy(self):  # dsv41 B2 (g144 FAT, g149 cohort)
        """(fat, per-request limit override, decoding ids) of the D being built.  The g149 HOLD (in-flight cohort
        members land first) is gone: production's 0 ms hold never held."""
        fat = bool(self._b2_bigp)
        lim = None
        dec = self._b2_decoding()
        ids = frozenset(r.request_id for r in dec)
        gram = any(r.use_structured_output for r in dec)
        # PRESEND also with a drafter, as GLM production (dsv41 B2): the pre-sent D waits for its relay
        # source on PP0-PP3 (relay_src + C6) and runs after the previous D's sample / propose on the last rank
        if dec and not gram and (len(dec) == 1 or (fat and ids == self._b2_cohort)):
            lim = 2  # PRESEND: nobody outside this D can be blocked by it
        return fat, lim, ids

    def _b2_build_begin(self, b2_kind) -> bool:  # dsv41 B2
        """schedule()'s build begin: ``_b2_d`` (True while building a decode-channel
        micro-batch), the channel being built, and the RAM tier's build begin (the eviction listener and the
        allocation policy; the last unsent build's captures are dropped).  Was the head of ``Scheduler.schedule``."""
        _b2_d = False  # dsv41 B2: True while building a decode-channel micro-batch
        if self.b2_enabled:
            assert b2_kind in (0, 1), "B2: schedule() needs b2_kind (0 = P, 1 = D)"
            _b2_d = b2_kind == 1
            self._b2_building = b2_kind
            if self._ram is not None and not _b2_d:  # dsv41 KVOX: capture the cached blocks this P reallocates
                self._ram.ram_build_begin(0)
            elif self._ram is not None:  # dsv41 KVOX: a D's evictions are lost (counted, never stored)
                self._ram.ram_build_begin(1)
        return _b2_d

    def _b2_plan_build(self, _b2_d, token_budget, input_budget, draft_slots, defer_prefills):
        """schedule()'s plan of this build, after upstream's budgets: the D43 cap (a D that is
        not FAT), the worker rows still held (P), FAT / PRESEND (D), whether V1 applies, U1's plan (P).  Was the block
        of ``Scheduler.schedule`` between the budgets and the RUNNING loop; ``num_decodes_scheduled`` and
        ``_b2_skipped`` (the loop changes them) stay there."""
        # dsv41 D43: with PP + async scheduling a decode is eligible again only pp_size steps after it was
        # scheduled, and every request that becomes eligible in the same step joins this step's microbatch, so
        # requests that arrive together decode together forever and only one of the pp_size in-flight microbatches
        # carries work. Cap the decodes per step at ceil(running decodes / pp_size); the ones over the cap stay
        # eligible and go in the next step.  D43b / D44b: structured-output decodes are spread (capped, counted) too.
        max_decodes_this_step: int | None = None
        pp_size = self.parallel_config.pipeline_parallel_size
        if _b2_d:  # only a D build has decode rows to cap (a D build implies PP >= 2)
            dec_reqs = [
                r
                for r in self.running
                if not r.is_prefill_chunk and r.num_computed_tokens >= r.num_prompt_tokens
            ]
            num_decodes = len(dec_reqs)
            if num_decodes > 1:
                done_p = self._b2_done[0] if self.b2_enabled else 0
                inflight_d = (self._b2_seq[1] - self._b2_done[1]) if self.b2_enabled else 0
                elig = sum(
                    1
                    for r in dec_reqs
                    if getattr(r, "_b2_n_inflight", 0) == 0
                    and getattr(r, "_b2_last_seq", (0, 0))[0] <= done_p
                )
                free_slots = max(1, pp_size - inflight_d)
                cap_fair = -(-elig // free_slots) if elig > 0 else 1
                cap_ceil = -(-num_decodes // pp_size)
                max_decodes_this_step = max(1, min(cap_ceil, cap_fair))

        _b2_rows = 0  # dsv41 B2: worker rows held by pending lifecycle / resident sessions (P builds)
        _b2_fat = False  # dsv41 B2: g144 FAT of this D build
        _b2_lim = None  # dsv41 B2: g149 PRESEND per-request limit override
        _b2_ids = None  # dsv41 B2: g149 the decoding request ids
        _b2_alloc_kw = {"delay_cache_blocks": True} if _b2_d else {}  # dsv41 B2 (K2): a D caches nothing
        if self.b2_enabled:
            if _b2_d:
                _b2_fat, _b2_lim, _b2_ids = self._b2_d_policy()
                if _b2_fat:  # a nesting P is in flight: one D carries every decode
                    max_decodes_this_step = None
            else:  # a P carries no decode row (and computed no D43 cap)
                _b2_rows = self._b2_rows_pending()
        v1_on = bool(self._v1_chunk) and self.b2_enabled and not _b2_d and bool(self._b2_decoding())  # dsv41 V1
        u1_cap = u1_ctx = None  # dsv41 U1
        if self._u1 is not None and not _b2_d:  # dsv41 B2: U1 is the P-channel policy
            u1_plan = self._u1_plan(token_budget, input_budget, draft_slots, defer_prefills, b2_rows=_b2_rows)
            if u1_plan is not None:
                u1_cap, u1_ctx = u1_plan
        return max_decodes_this_step, _b2_rows, _b2_fat, _b2_lim, _b2_ids, v1_on, u1_cap, u1_ctx, _b2_alloc_kw

    def _b2_skip_running(self, request, _b2_d, _b2_lim) -> bool:  # dsv41 B2
        """The RUNNING loop's channel test; True = this build skips the request.  The channel
        decides the kind (P: prefill chunks, D: decodes); eligibility is data dependency: a decode has at most N
        micro-batches in flight (structured output 1, PRESEND's override), and a request's first D waits until its
        last P (P_last) is processed. Clear unknown structured-output drafts only after a D request passes the gate."""
        _b2_dec = (
            not request.is_prefill_chunk
            and request.num_computed_tokens >= request.num_prompt_tokens
        )
        if _b2_dec != _b2_d or (
            _b2_dec
            and getattr(request, "_b2_n_inflight", 0)
            >= (1 if request.use_structured_output else (_b2_lim or self._b2_n))
        ) or (  # first D only after the request's last P (P_last) is processed
            _b2_dec and getattr(request, "_b2_last_seq", (0, 0))[0] > self._b2_done[0]
        ):
            return True
        if (  # a D never defers its grammar: unknown drafts are not verified
            _b2_d
            and request.use_structured_output
            and request.spec_token_ids
            and not getattr(request, "dsv41_drafts_known", False)
        ):
            request.spec_token_ids = []
            self.b2_stats["so_strip"] += 1
        return False

    def _b2_cap_chunk(self, request, num_new_tokens, u1_cap, v1_on):  # dsv41 U1, 1025 V1
        """A RUNNING prefill chunk's caps: U1's plan for the request, then V1 (a long-context chunk while something
        decodes).  Was ``Scheduler.schedule``'s RUNNING loop after upstream's budget minimum; the caller calls it
        for prefill chunks only (a D build has none)."""
        if u1_cap is not None and request.is_prefill_chunk:  # dsv41 U1
            u1_c = u1_cap.get(request.request_id)
            if u1_c is not None:
                num_new_tokens = min(num_new_tokens, u1_c)
        if (
            v1_on and request.is_prefill_chunk and request.num_computed_tokens >= self._v1_ctx
            and num_new_tokens > self._v1_chunk
        ):  # dsv41 V1
            self.b2_stats["v1_capped"] += 1
            self.b2_stats["v1_held"] += num_new_tokens - self._v1_chunk
            num_new_tokens = self._v1_chunk
        return num_new_tokens

    def _v1_cap(self, num_computed_tokens, num_new_tokens, v1_on):  # dsv41 V1
        """V1 at admission: while something decodes, an admitted request with a long cached prefix takes at most
        DSV41_B2_P_DEC_CHUNK tokens.  Was ``Scheduler.schedule``'s WAITING loop after the long-prefill threshold."""
        if (
            v1_on and num_computed_tokens >= self._v1_ctx and num_new_tokens > self._v1_chunk
        ):  # dsv41 V1: an admitted request with a long cached prefix
            self.b2_stats["v1_capped"] += 1
            self.b2_stats["v1_held"] += num_new_tokens - self._v1_chunk
            num_new_tokens = self._v1_chunk
        return num_new_tokens

    def _b2_finalize(self, so: SchedulerOutput, kind: int, fat: bool, lim, ids) -> None:  # dsv41 B2
        """Channel / sequence / id; P: lifecycle fences, d_processed, decoding count; D: relay sources."""
        so.b2_chan = kind
        if kind == 1:
            # A D carries no lifecycle, admission, resumed request, block copy, mm free or encoder input.  Its
            # new_block_ids_to_zero lists only blocks THIS build allocated: allowed.
            assert not (
                so.scheduled_new_reqs
                or so.finished_req_ids
                or so.preempted_req_ids
                or getattr(so.scheduled_cached_reqs, "resumed_req_ids", None)
                or so.kv_cache_block_copies
                or so.free_encoder_mm_hashes
                or so.scheduled_encoder_inputs
            ), "B2: a decode micro-batch must not carry lifecycle / admission / copies"
            send = so.total_num_scheduled_tokens > 0
            st = self.b2_stats
            if send:
                st["d_builds"] += 1
                if fat:
                    st["fat"] += 1
                    st["fat_reqs"] += len(so.num_scheduled_tokens)
            if send:
                got = frozenset(so.num_scheduled_tokens)
                if fat and got == ids:
                    self._b2_cohort = got
                    st["cohorts"] += 1
                elif fat:
                    self._b2_cohort = None
                if lim == 2 and any(
                    getattr(self.requests[x], "_b2_n_inflight", 0) >= 1 for x in so.num_scheduled_tokens
                ):
                    st["presend"] += 1
            if send and st["d_builds"] % 2000 == 0:
                logger.info("[B2] scheduler stats %s", st)
        else:
            # A zero-token P is sent only as a lifecycle CARRIER: what it drained must reach the workers.
            self._kvo_pc_quiet = self._kvo_precopy_quiet(so)  # dsv41 KVOX2
            send = bool(
                so.total_num_scheduled_tokens > 0
                or so.finished_req_ids
                or so.preempted_req_ids
                or so.free_encoder_mm_hashes
                or self._kvo_carrier_due()  # dsv41 KVO
                or (self._kvo_pc_quiet and self._ram.ram_precopy_wanted())  # dsv41 KVOX2
            )
            if send:
                self._kvo_last_p = time.monotonic()
        if not send:
            return  # b2_chan_seq stays 0: the engine sends nothing
        self._b2_seq[kind] += 1
        seq = self._b2_seq[kind]
        mb = self.current_step
        so.b2_chan_seq = seq
        so.b2_mb_id = mb
        self._b2_unproc[mb] = (kind, seq)
        if kind == 0:
            if self._ram is not None and so.total_num_scheduled_tokens > 0:  # dsv41 KVOX2: a prefill in flight
                self._kvo_p_tok_seq = seq
            done_d = self._b2_done[1]
            fence: dict[str, int] = {}
            for rid in set(so.finished_req_ids) | set(so.preempted_req_ids):
                last_d = self._b2_lc_last_d.pop(rid, 0)
                fence[rid] = last_d if last_d > done_d else 0
                if fence[rid]:
                    self._b2_rows.append((rid, fence[rid]))
            so.b2_d_fence = fence
            so.b2_d_processed = done_d  # removals fenced at or below it are free rows for this P
            so.b2_decoding = len(self._b2_decoding())  # 0 = pure prefill, the worker does not arm
            if so.total_num_scheduled_tokens >= self._b2_knobs.pace_min and so.b2_decoding > 0:
                self._b2_bigp.add(seq)  # g144: this P arms nesting
            for nr in so.scheduled_new_reqs:  # now resident (holds a worker row)
                self.requests[nr.req_id]._b2_resident = True
            if so.total_num_scheduled_tokens == 0:
                self.b2_stats["carriers"] += 1
        else:
            relay: dict[str, int] = {}
            for rid in so.num_scheduled_tokens:
                src = getattr(self.requests[rid], "_b2_last_mb", 0)
                if src:
                    relay[rid] = src
            self._b2_relay[mb] = relay
            so.b2_relay_src = dict(relay)  # the worker verifies the incarnation it decodes

    def _b2_finish_build(self, scheduler_output, b2_kind, _b2_d, _b2_fat, _b2_lim, _b2_ids) -> None:
        """schedule()'s build end, after the SchedulerOutput and upstream's connector
        metadata: ``_b2_finalize`` (channel, sequence, id, fences, relay sources), then on a P that is sent the
        pre-copy arm and the connector metadata, then the RAM tier's build end.  Was the B2 block at the end of
        ``Scheduler.schedule``."""
        self._b2_finalize(scheduler_output, b2_kind, _b2_fat, _b2_lim, _b2_ids)
        # dsv41 KVO: connector work rides only on a P that is actually sent (a D never carries it,
        # and an unsent build must not consume transfers the workers would never see)
        if self.connector is not None and not _b2_d and scheduler_output.b2_chan_seq:
            if self._ram is not None:  # dsv41 KVOX2: a quiet P (no prefill in flight) may carry a pre-copy
                self._ram.ram_precopy_arm(  # nothing decodes: the workers may issue it at once
                    self._kvo_pc_quiet, flush=not getattr(scheduler_output, "b2_decoding", 1)
                )
            meta = self._build_kv_connector_meta(self.connector, scheduler_output)
            scheduler_output.kv_connector_metadata = meta
        if self._ram is not None:  # dsv41 KVOX: stop capturing / counting; an unsent P build's captures are dropped
            self._ram.ram_build_end()

    def _b2_mark_scheduled(self, scheduler_output: SchedulerOutput) -> None:
        """Record each scheduled request's in-flight micro-batch for B2 and K1."""
        _b2_c = scheduler_output.b2_chan  # dsv41 B2
        _b2_s = scheduler_output.b2_chan_seq if self.b2_enabled else 0  # dsv41 B2
        if _b2_s:  # dsv41 B2: data-dependency eligibility and K1 fences
            for req_id in scheduler_output.num_scheduled_tokens:
                request = self.requests[req_id]
                request._b2_n_inflight = getattr(request, "_b2_n_inflight", 0) + 1
                request._b2_last_mb = scheduler_output.b2_mb_id
                _b2_ls = getattr(request, "_b2_last_seq", None)
                if _b2_ls is None:
                    request._b2_last_seq = _b2_ls = [0, 0]
                _b2_ls[_b2_c] = _b2_s

    def _b2_check_grammar_step(
        self, scheduler_output: SchedulerOutput, structured_output_request_ids: list[str]
    ) -> None:
        for _b2_rid in structured_output_request_ids:
            _b2_spec = scheduler_output.scheduled_spec_decode_tokens.get(_b2_rid, ())
            assert self.requests[_b2_rid].num_output_placeholders == (
                self.num_sampled_tokens_per_step + len(_b2_spec)
            ), ("B2: grammar step with another step in flight", _b2_rid)

    @staticmethod
    def _defer_grammar_bitmask(request, scheduled_spec) -> bool:
        """Whether this step's grammar bitmask must wait for the real drafts."""
        if not request.use_structured_output:
            return False
        if request.num_output_placeholders > 0:
            # A previous step is still in flight: its drafts are not known yet.
            return True
        if getattr(request, "dsv41_drafts_known", False):
            # dsv41 D44: drafts came with the previous output (-1 here
            # marks a grammar-invalid draft, not a placeholder).
            return False
        return any(token < 0 for token in scheduled_spec)

    def _b2_refuse_reset(self, reset_running_requests: bool) -> bool:
        if self.b2_enabled and reset_running_requests and (  # dsv41 B2: no side effects if it cannot succeed
            self._b2_unproc or self.kv_cache_manager.block_pool.b2_num_fenced
        ):
            logger.warning(
                "[B2] reset_prefix_cache(reset_running_requests=True) refused: %d micro-batches in flight, %d "
                "fenced blocks; nothing was preempted.  Retry when the engine is idle.",
                len(self._b2_unproc), self.kv_cache_manager.block_pool.b2_num_fenced,
            )
            return True
        return False

    def _b2_on_processed(self, so: SchedulerOutput) -> None:  # dsv41 B2
        """A B2 micro-batch's output is processed: it completed on every rank."""
        c, seq, mb = so.b2_chan, so.b2_chan_seq, so.b2_mb_id
        assert seq == self._b2_done[c] + 1, ("B2: chan_seq not contiguous", c, seq, self._b2_done[c])
        for rid, src in self._b2_relay.pop(mb, {}).items():
            assert src not in self._b2_unproc, ("B2: relay source not processed", rid, src, mb)
        assert self._b2_unproc.pop(mb, None) == (c, seq), ("B2: unknown micro-batch", mb, c, seq)
        self._b2_done[c] = seq
        if c == 0:
            self._b2_bigp.discard(seq)
        self.kv_cache_manager.block_pool.b2_advance(tuple(self._b2_done))
        for rid in so.num_scheduled_tokens:
            req = self.requests.get(rid)
            if req is not None:
                req._b2_n_inflight -= 1
                assert req._b2_n_inflight >= 0, ("B2: in-flight count underflow", rid)
        if c == 1 and self._b2_rows:
            self._b2_rows = [e for e in self._b2_rows if e[1] > seq]

    def _b2_fence(self, request: Request) -> tuple[int, int]:  # dsv41 B2 (K1)
        """F(r) = (last P seq if unprocessed else 0, last D seq if unprocessed else 0)."""
        ls = getattr(request, "_b2_last_seq", None)
        if ls is None:
            return (0, 0)
        return (
            ls[0] if ls[0] > self._b2_done[0] else 0,
            ls[1] if ls[1] > self._b2_done[1] else 0,
        )

    def _b2_note_lifecycle(self, request: Request) -> None:  # dsv41 B2
        """Remember the last D of a finished / preempted request until a P drains its id (d_fence)."""
        ls = getattr(request, "_b2_last_seq", None)
        self._b2_lc_last_d[request.request_id] = ls[1] if ls is not None else 0
        request._b2_resident = False  # the workers remove it

    def _b2_rows_pending(self) -> int:  # dsv41 B2
        """Worker rows still held by finished / preempted requests whose d_fence is unprocessed."""
        dd = self._b2_done[1]
        n = sum(1 for _, f in self._b2_rows if f > dd)
        for rid in self.finished_req_ids | self.reset_preempted_req_ids:
            if self._b2_lc_last_d.get(rid, 0) > dd:
                n += 1
        # a streaming session whose next turn is queued (WAITING) still holds its row on the workers (only
        # WAITING_FOR_STREAMING_REQ is counted upstream); the incarnation gate can keep it there.
        for r in itertools.chain(self.waiting, self.kv_holding_waiting, self.async_kv_waiting):
            if r.status == RequestStatus.WAITING and getattr(r, "_b2_resident", False):
                n += 1
        return n

    def b2_has_decode_work(self) -> bool:  # dsv41 B2: the engine skips the D build when nothing decodes
        return any(
            not r.is_prefill_chunk and r.num_computed_tokens >= r.num_prompt_tokens for r in self.running
        )

    def _b2_should_wait_for_fenced(self) -> bool:  # dsv41 B2 (K1)
        """Do not preempt while fenced blocks (released when in-flight MBs complete, which needs nothing from
        the scheduler) plus free blocks cover the failed allocation."""
        bp = self.kv_cache_manager.block_pool
        if self._ram is not None:  # dsv41 KVOX2: pre-copy pins are released the same way (copies confirmed)
            return self._kvo_should_wait_for_pins(bp)
        return bp.b2_num_fenced > 0 and (
            bp.get_num_free_blocks() + bp.b2_num_fenced >= self.kv_cache_manager.b2_last_need
        )

