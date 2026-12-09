# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 sched/engine: the engine half of B2, as methods ``EngineCore``
inherits (``B2EngineMixin``; the names did not change, ``self`` is the engine core).

``step_b2`` processes every completed micro-batch in submission order, then builds and sends at most one D and one
P, each within its channel quota (``profile.quotas``: P = max_concurrent_batches, D = ``DSV41_B2_D_B``), and blocks in
the executor's ``wait_any`` only if nothing was sent or processed.  The control calls in ``_B2_QUIESCE`` first drain
both channels.  ``EngineCore.__init__`` arms it when ``profile.pipeline()`` (``Scheduler.__init__`` resolved the
shape before).  Was ``_B2Inflight`` / ``_B2State`` / ``_B2_QUIESCE`` and the ``_b2_*`` / ``step_b2`` methods of
``v1/engine/core.py``; ``DSV41_B2_WAIT_MS`` (unset in production: 10) is the constant ``B2_WAIT_MS``.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from vllm.dsv41 import profile
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.engine import EngineCoreOutputs

logger = init_logger(__name__)

B2_WAIT_MS = 10.0  # executor.wait_any timeout when a step neither sent nor processed, ms (was DSV41_B2_WAIT_MS)


class _B2Inflight:  # dsv41 B2: one submitted micro-batch
    __slots__ = ("chan", "so", "fut", "exec_fut", "t0")

    def __init__(self, chan, so, fut, exec_fut, t0):
        self.chan, self.so, self.fut, self.exec_fut, self.t0 = chan, so, fut, exec_fut, t0


class _B2State:  # dsv41 B2
    def __init__(self, d_a, d_b, wait_s):
        self.cap = (d_a, d_b)  # in-flight quotas per channel (P, D)
        self.n = [0, 0]  # in flight per channel
        self.inflight: list[_B2Inflight] = []  # submission order
        self.sent_seq = [0, 0]  # last chan_seq sent per channel
        self.wait_s = wait_s
        self.carry: dict = {}  # in-process engine only: outputs processed while quiescing


# dsv41 B2: executor-bound control calls.  A control RPC on the P MQ is ordered against P micro-batches only,
# so the engine first completes every in-flight micro-batch of both channels (no new scheduling): a D can then
# never straddle a weight update, a LoRA change, a profile toggle, a cache reset or a sleep.
_B2_QUIESCE = ("collective_rpc", "sleep", "wake_up", "add_lora", "remove_lora", "pin_lora",
               "save_sharded_state", "execute_dummy_batch", "profile", "reset_mm_cache",
               "reset_prefix_cache", "reset_encoder_cache", "_finish_pause")


class B2EngineMixin:
    """The two-channel engine step on ``EngineCore``."""

    def _b2_init(self, vllm_config: VllmConfig) -> None:
        bad = []
        if self.batch_queue is None:
            bad.append("the batch queue is required (max_concurrent_batches > 1)")
        if not getattr(self.scheduler, "b2_enabled", False):
            bad.append("the scheduler does not run the B2 channels (scheduler class %s)"
                       % type(self.scheduler).__name__)
        ex = self.model_executor
        for name in ("execute_decode", "wait_any", "pump_available"):
            if not callable(getattr(ex, name, None)):
                bad.append("the executor (%s) lacks %s" % (type(ex).__name__, name))
        if getattr(ex, "_b2_router", None) is None:
            bad.append("the id-matched response router is mandatory (a D completes before earlier P's)")
        if bad:
            raise RuntimeError("dsv41 v2 pipeline runtime refused: " + "; ".join(bad))
        d_a, d_b = profile.quotas(vllm_config)
        wait_s = max(0.0005, B2_WAIT_MS / 1000.0)
        self._b2 = _B2State(d_a, d_b, wait_s)
        self.step_fn = self.step_b2
        for name in _B2_QUIESCE:  # drain both channels before these reach the workers
            fn = getattr(self, name, None)
            if fn is not None:
                setattr(self, name, self._b2_quiesced(fn))
        logger.info("[B2] engine: step_b2 armed, quotas P %d, D %d, wait_any %.1f ms", d_a, d_b,
                    wait_s * 1000.0)

    def step_b2(self) -> tuple[dict[int, EngineCoreOutputs] | None, bool]:
        """B2 engine step: process EVERY completed micro-batch in submission order (per-channel contiguity is
        asserted by the scheduler); build and send at most one D, then at most one P, each within its channel
        quota; block in executor.wait_any only if nothing was sent or processed.  EngineCoreProc outputs go
        straight to its output queue, one dict per processed micro-batch; an in-process engine gets them
        merged."""
        st = self._b2
        sched = self.scheduler
        merged: dict[int, EngineCoreOutputs] = st.carry
        st.carry = {}
        sent = False
        progressed = self._b2_collect(merged)
        if sched.has_requests():
            if st.n[1] < st.cap[1] and sched.b2_has_decode_work():  # no empty D build
                sent = self._b2_build(1) or sent
            if st.n[0] < st.cap[0]:
                sent = self._b2_build(0) or sent
        woke = False
        if not sent and not progressed and st.inflight:
            woke = self.model_executor.wait_any(st.wait_s) > 0
        # a wake (even one that only routed a P exec reply) counts as executed, so _process_engine_step does not
        # add its 1 ms sleep before the next step processes it
        return merged, sent or progressed or woke

    def _b2_build(self, kind: int) -> bool:
        so = self.scheduler.schedule(self._should_throttle_prefills(), b2_kind=kind)
        if not so.b2_chan_seq:
            return False
        self._b2_send(so)
        return True

    def _b2_send(self, so: SchedulerOutput) -> None:
        st = self._b2
        c = so.b2_chan
        assert so.b2_chan_seq == st.sent_seq[c] + 1, ("B2: send order", c, so.b2_chan_seq)
        assert not so.pending_structured_output_tokens, "B2: a structured-output step must never defer"
        st.sent_seq[c] = so.b2_chan_seq
        ex = self.model_executor
        with self.log_error_detail(so):
            if c == 1:
                grammar_output = self.scheduler.get_grammar_bitmask(so)
                fut = ex.execute_decode(so, grammar_output, non_block=True)
                exec_fut = fut
            else:
                exec_fut = ex.execute_model(so, non_block=True)
                if so.total_num_scheduled_tokens > 0 and not self.is_pooling_model:
                    grammar_output = self.scheduler.get_grammar_bitmask(so)
                    fut = ex.sample_tokens(grammar_output, non_block=True)
                else:  # lifecycle carrier: execute_model only
                    fut = exec_fut
        st.inflight.append(_B2Inflight(c, so, fut, exec_fut, time.monotonic()))
        st.n[c] += 1

    def _b2_collect(self, merged) -> bool:
        """Route what arrived and process every completed micro-batch, in submission order."""
        st = self._b2
        self.model_executor.pump_available()
        if not st.inflight:
            return False
        progressed = False
        keep = []
        for e in st.inflight:
            if e.fut.done():
                st.n[e.chan] -= 1
                self._b2_process(e, merged)
                progressed = True
            else:
                keep.append(e)
        st.inflight = keep
        return progressed

    def _b2_process(self, e: _B2Inflight, merged) -> None:
        """One completed micro-batch.  D44c: its output carries the drafts of its structured-output rows, and
        update_from_output stores them (scheduler D44), so the next D of such a request (<= 1 in flight) is
        scheduled with its real drafts and an exact bitmask; a D never takes the deferred path."""
        so = e.so
        with (
            self.capture_iteration_details(so) as iteration_details,
            self.log_error_detail(so),
        ):
            model_output = e.fut.result()
            if model_output is None:
                e.exec_fut.result()
                raise RuntimeError("unexpected error")
        self._process_aborts_queue()
        outs = self.scheduler.update_from_output(so, model_output)
        self._attach_iteration_details(outs, iteration_details)
        self._attach_weight_version(outs)
        oq = getattr(self, "output_queue", None)
        if oq is not None:
            for item in outs.items():
                oq.put_nowait(item)
            return
        for ci, o in outs.items():
            cur = merged.get(ci)
            if cur is None:
                merged[ci] = o
                continue
            cur.outputs = list(cur.outputs) + list(o.outputs)
            if o.finished_requests:
                cur.finished_requests = set(cur.finished_requests or ()) | set(o.finished_requests)
            if o.scheduler_stats is not None:
                cur.scheduler_stats = o.scheduler_stats

    def _b2_quiesce(self) -> None:
        """Complete every in-flight micro-batch of both channels without scheduling new ones."""
        st = self._b2
        while st.inflight:
            if not self._b2_collect(st.carry) and st.inflight:
                self.model_executor.wait_any(st.wait_s)

    def _b2_quiesced(self, fn):
        import functools

        @functools.wraps(fn)
        def call(*args, **kwargs):
            self._b2_quiesce()
            return fn(*args, **kwargs)

        call.dsv41_b2_quiesced = True
        return call
