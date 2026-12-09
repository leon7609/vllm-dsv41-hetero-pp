# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 sched/admission: U1, the P channel's admission policy (dsv41 U1: GLM g145 SRPT prefill budget +
FCFS head floor, g140 M2 admission reserve), for the mixed DSV running loop.

Was ``v1/core/sched/dsv41_admit.py`` (``AdmitState``, ``plan``: pure planning, no vllm imports) plus the
scheduler's ``_u1_*`` methods and the U1 block of ``Scheduler.__init__``.  The switch ``DSV41_ADMIT`` (production:
on) is folded: U1 runs with the pipeline runtime (``profile.pipeline()``). KV-safe admission is always on.
The log cadence, floor divisor and reserve use the production constants below.
``AdmissionMixin`` holds the methods ``Scheduler`` used to
have, under the same names (``self`` is the scheduler).
"""
import os

from vllm.dsv41 import profile
from vllm.logger import init_logger
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import SchedulingPolicy

logger = init_logger(__name__)

ADMIT_FLOOR_DIV = 3  # original DSV41_ADMIT_FLOOR_DIV
ADMIT_RESERVE = 512  # original DSV41_ADMIT_RESERVE, in tokens
LOG_EVERY = 20  # was DSV41_ADMIT_LOG_EVERY (unset in production: 20)


class AdmitState:
    def __init__(self, floor_div, reserve, log_every):
        self.floor_div, self.reserve, self.log_every = floor_div, reserve, log_every
        # (head request_id, free blocks at failure, step, "kv" | "other")
        self.fail = None
        self.st = dict(plans=0, reorders=0, admits=0, lost_tokens=0, head_skips=0)


def plan(prefills, head, decode_cost, token_budget, input_budget, draft_slots, floor_div, reserve):
    """prefills: [(remaining, running_index, request_id)] of running prefill chunks, running order.
    head: (remaining, len(running), None) for an admissible waiting head, else None.
    decode_cost: sum over this step's decodes of (tokens + draft_slots).
    Returns ({request_id: cap} for the running prefills, (fcfs_first_id, its remaining, its cap)).
    The head's share is whatever the caps leave in the step budget."""
    entries = prefills + ([head] if head is not None else [])
    pool = min(token_budget, input_budget) - decode_cost - draft_slots * len(entries)
    first = min(prefills, key=lambda e: e[1])
    base = {}
    for e in entries:
        if e is first:
            base[e] = min(e[0], token_budget // floor_div)
        elif e is head:
            base[e] = min(e[0], reserve, token_budget // 2)
        else:
            base[e] = 0
    avail = pool - sum(base.values())
    cap = {}
    for e in sorted(entries, key=lambda e: (e[0], e[1])):  # shortest remaining first, then FCFS
        a = max(0, min(e[0] - base[e], avail))
        avail -= a
        cap[e] = base[e] + a
    return {e[2]: c for e, c in cap.items() if e[2] is not None}, (first[2], first[0], cap[first])


class AdmissionMixin:
    """U1 on the scheduler (``Scheduler`` inherits it; the methods kept their names)."""

    def _u1_init(self, vllm_config) -> None:
        """Was the U1 block of ``Scheduler.__init__`` (called from the same place)."""
        # dsv41 U1: SRPT prefill budget + FCFS floor + admission reserve, decode budget first (see
        # _u1_plan). Off (no pipeline runtime, or latched off by an internal error in this process): None.
        self._u1 = None
        if profile.pipeline() and not os.__dict__.get(  # dsv41 v2: U1 is the P channel's policy
            "_dsv41_u1_failure"
        ):
            self._u1 = AdmitState(ADMIT_FLOOR_DIV, ADMIT_RESERVE, LOG_EVERY)
            self._u1_plan_fn = plan
            if (
                self.policy != SchedulingPolicy.FCFS
                or self.scheduler_config.long_prefill_token_threshold > 0
                or not self.scheduler_config.enable_chunked_prefill
            ):
                raise ValueError(
                    "U1 admission needs policy fcfs, chunked prefill and "
                    "long_prefill_token_threshold 0"
                )
            _spec = vllm_config.speculative_config
            _ds = _spec.max_num_new_slots_for_drafting if _spec is not None else 0
            logger.info(
                "[U1] admission: SRPT prefill budget; FCFS floor budget//%d=%d; "
                "admission reserve %d; decode budget first; draft_slots %d/candidate; "
                "kv-safe admission %s; max_num_seqs %d",
                self._u1.floor_div,
                self.max_num_scheduled_tokens // self._u1.floor_div,
                min(self._u1.reserve, self.max_num_scheduled_tokens // 2),
                _ds,
                True,
                self.max_num_running_reqs,
            )

    def _u1_disable(self) -> None:
        # dsv41 U1: an internal error latches U1 off process-wide (D65 v2 pattern).
        os.__dict__["_dsv41_u1_failure"] = 1
        self._u1 = None
        logger.warning("[U1] disabled after an internal error; baseline scheduling from now on")

    def _u1_plan(self, token_budget, input_budget, draft_slots, defer_prefills, b2_rows):
        """dsv41 U1: this P build's prefill caps, or None (= baseline step).

        U1 runs only under the pipeline runtime, where a P build carries no decode row: no decode budget to
        reserve (decode cost 0); `b2_rows` are the worker rows still held by fenced removals.
        The waiting head (first non-blocked request of the admission queues) is reserved only if a seat is free and
        it is KV-safe."""
        try:
            u1 = self._u1
            if defer_prefills or self._pause_state != PauseState.UNPAUSED:
                return None
            step = self.current_step
            prefills = []
            for index, r in enumerate(self.running):
                if r.is_prefill_chunk:
                    rem = (
                        r.num_tokens_with_spec
                        + r.num_output_placeholders
                        - r.num_computed_tokens
                    )
                    if rem > 0:
                        prefills.append((rem, index, r.request_id))
            head = head_id = None
            if prefills and (
                len(self.running) + self.num_waiting_for_streaming_input
                + b2_rows  # dsv41 B2: worker rows still held by fenced removals
                < self.max_num_running_reqs
            ):
                h = next(
                    (
                        x
                        for q in (self.kv_holding_waiting, self.waiting)
                        for x in q
                        if not self._is_blocked_waiting_status(x.status)
                        and not (x.num_stale_output_tokens > 0 and not x.drop_stale_output)
                    ),
                    None,
                )
                if h is not None:
                    free = self.kv_cache_manager.block_pool.get_num_free_blocks()
                    f = u1.fail
                    memo = f is not None and f[0] == h.request_id and (
                        (f[3] == "kv" and free <= f[1])
                        or (f[3] == "other" and step - f[2] < self.parallel_config.pipeline_parallel_size)
                    )
                    if memo or (
                        self._request_remaining_blocks(h)
                        + self._inflight_prefill_reserved_blocks()
                        + self.kv_cache_manager.watermark_blocks
                        > free
                    ):
                        u1.st["head_skips"] += 1
                    else:
                        head = (h.num_tokens - h.num_computed_tokens, len(self.running), None)
                        head_id = h.request_id
            if not prefills or (head is None and len(prefills) < 2):
                return None
            caps, first = self._u1_plan_fn(
                prefills, head, 0, token_budget, input_budget, draft_slots,
                u1.floor_div, u1.reserve,
            )
            return caps, (first, head_id)
        except Exception:
            self._u1_disable()
            return None

    def _b2_admit_failed(self, request, stitched_plan) -> None:
        """The WAITING request's allocation failed: it gives its stitch plan back (dsv41
        neon-cross-tier), and U1 reserves nothing until KV frees.  Was ``Scheduler.schedule``'s WAITING loop."""
        if stitched_plan is not None and self.connector is not None:  # dsv41 neon-cross-tier
            self._ram.ram_drop_plan(request.request_id)
        if self._u1 is not None:  # dsv41 U1: no reserve until KV frees
            self._u1.fail = (
                request.request_id,
                self.kv_cache_manager.block_pool.get_num_free_blocks(),
                self.current_step,
                "kv",
            )

    def _u1_account(self, caps, u1_ctx, num_scheduled_tokens, admitted, token_budget,
                    input_budget, draft_slots) -> None:
        """dsv41 U1: counters, per-request attribution, reserve-failure memo."""
        if not (u1_ctx is not None and self._u1 is not None):
            return
        try:
            u1 = self._u1
            st = u1.st
            (first_id, first_rem, first_cap), head_id = u1_ctx
            st["plans"] += 1
            held = first_cap < min(first_rem, self.max_num_scheduled_tokens - draft_slots)
            boosted = [
                rid for rid, n in num_scheduled_tokens.items()
                if n > 0 and rid != first_id and rid in caps
            ]
            others = bool(boosted) or bool(admitted)
            if held:
                first = self.requests.get(first_id)
                if first is not None:
                    a = first.__dict__.setdefault("dsv41_u1", [0, 0, 0])
                    a[0] += 1
                if others:
                    st["reorders"] += 1
                    for rid in boosted:
                        self.requests[rid].__dict__.setdefault("dsv41_u1", [0, 0, 0])[1] += 1
                st["admits"] += len(admitted)
                for r in admitted:
                    r.__dict__.setdefault("dsv41_u1", [0, 0, 0])[2] = 1
                st["lost_tokens"] += max(0, min(token_budget, input_budget - draft_slots))
            admitted_ids = {r.request_id for r in admitted}
            if head_id is not None:
                if head_id in admitted_ids:
                    u1.fail = None
                elif not (u1.fail is not None and u1.fail[0] == head_id
                          and u1.fail[2] == self.current_step):
                    u1.fail = (head_id, self.kv_cache_manager.block_pool.get_num_free_blocks(),
                               self.current_step, "other")
            if st["plans"] == 1 or st["plans"] % u1.log_every == 0:
                logger.info(
                    "[U1] plans %d reorders %d admits %d protect %d lost_tokens %d "
                    "head_skips %d step %d",
                    st["plans"], st["reorders"], st["admits"], 0,  # protect: U1 has no decode half in v2, always 0
                    st["lost_tokens"], st["head_skips"], self.current_step,
                )
        except Exception:
            self._u1_disable()

