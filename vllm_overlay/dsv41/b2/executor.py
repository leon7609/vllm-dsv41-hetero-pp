# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 B2 executor: the two-channel side of
``vllm/v1/executor/multiproc_executor.py``, moved here (bodies unchanged).

  engine process   ``MessageQueue.has_data`` (a non-consuming probe of the response / decode MQs), the router that
                   resolves every future by RPC id (a D completes before earlier P's), ``B2ExecutorMixin``
                   (``execute_decode``, ``wait_any``, ``pump_available``: the engine loop calls them on the executor
                   object) and the boot handshake ``b2_handshake(executor)``, which also requires every worker's
                   ``config.digest()`` to equal the host's (C4);
  worker process   ``B2WorkerProcMixin``: the busy loop that hands the prefill-channel MQ over to the B2Nester once
                   serving starts, and the RPC runner that echoes the call id.

``MultiprocExecutor`` / ``WorkerProc`` inherit the mixins; the upstream file keeps only the hooks (the decode MQ's
wiring, the call id through the worker's output path, the routed ``collective_rpc``).  A routed RPC's future is
``B2Future``, never upstream's ``FutureWrapper`` (which stays upstream's, positional).  The runtime shape is
``profile.pipeline()`` (pipeline parallelism >= 2), resolved by the executor before it spawns the workers, and the
host's boot refusals (``profile.check_host``) run there too.
"""
import ctypes
import sys
import threading
import time
import traceback
from collections import OrderedDict, deque
from collections.abc import Sized
from concurrent.futures import Future, InvalidStateError
from contextlib import suppress
from functools import partial
from typing import TYPE_CHECKING

import cloudpickle

import vllm.envs as envs
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.dsv41 import config, profile
from vllm.logger import init_logger
from vllm.utils.watch_dog import get_watch_dog
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput

if TYPE_CHECKING:
    from vllm.v1.outputs import ModelRunnerOutput

logger = init_logger(__name__)

# dsv41 B2: under the pipeline shape the executor owns
# a second shm MessageQueue (the decode MQ: engine writes, every worker reads), every RPC carries a call id that the
# response echoes, and futures are resolved by that id (a D completes before earlier P's).  PP = 1: none of this is
# built.
_B2_DMQ_CHUNK_BYTES = 1 << 20  # one decode SchedulerOutput (<= max_num_seqs rows) per chunk


def _b2_mq_has_data(self) -> bool:  # dsv41 B2
    """Non-destructive "would dequeue() return without blocking?" (= MessageQueue.readable, False at shutdown:
    the nester's loop tells a shutdown apart by mq.shutting_down)."""
    if self.shutting_down:
        return False
    return self.readable()


def _b2_install_has_data() -> None:  # dsv41 B2: the nester and the router poll both MQs without consuming
    if not hasattr(MessageQueue, "has_data"):
        MessageQueue.has_data = _b2_mq_has_data


def _b2_mq_ready(mq) -> bool:  # dsv41 B2
    probe = getattr(mq, "has_data", None)
    if probe is None:
        return False
    try:
        return bool(probe())
    except Exception:  # noqa: BLE001 - a probe must never break serving
        return False


def _b2_mq_wait_data(mq, seconds) -> bool:  # dsv41 B2
    """Wait up to `seconds` until `mq` has a readable message, consuming nothing (MessageQueue's own wait)."""
    if _b2_mq_ready(mq):
        return True
    ms = max(1, int(seconds * 1000))
    cond = getattr(mq, "_spin_condition", None)
    if getattr(mq, "_is_local_reader", False) and cond is not None:
        cond.wait(timeout_ms=ms)
        if getattr(mq, "shutting_down", False):
            raise RuntimeError("cancelled")
    elif getattr(mq, "_is_remote_reader", False) and getattr(mq, "remote_socket", None) is not None:
        mq.remote_socket.poll(timeout=ms)
    else:
        time.sleep(max(0.0, seconds))
    return _b2_mq_ready(mq)


class _B2Call:  # dsv41 B2: one in-flight RPC and the per-response-queue answers it waits for
    __slots__ = ("call_id", "method", "mq_order", "waiting", "responses", "future", "deadline", "single",
                 "aggregate")

    def __init__(self, call_id, method, mq_order, aggregate, single, deadline, future):
        self.call_id = call_id
        self.method = method
        self.mq_order = list(mq_order)
        self.waiting = set(mq_order)
        self.responses = {}
        self.future = future
        self.deadline = deadline
        self.single = single
        self.aggregate = aggregate


class _B2Router:  # dsv41 B2 (= GLM lane_stage.LaneResponseRouter, trimmed)
    """Resolve executor futures by RPC id instead of FIFO position.

    One response MQ per worker; a worker answers in the order it RAN the RPCs, which under B2 is not the order
    the engine sent them (a D overtakes P's).  Draining still visits the oldest outstanding call's queue first
    (an unread response could otherwise sit in the bounded ring and block the worker's next enqueue), and routes
    whatever arrives by id.  `_lock` guards the bookkeeping, `_pump_lock` serialises the dequeues."""

    def __init__(self, mqs, success_status):
        self.mqs = mqs
        self.success_status = success_status
        self._pending: dict[int, _B2Call] = {}
        self._order: deque[int] = deque()
        self._abandoned: OrderedDict[int, set] = OrderedDict()  # call id -> queues that may still answer
        self._seq = 0
        self._lock = threading.RLock()
        self._pump_lock = threading.RLock()
        self.n_dispatched = 0
        self.n_out_of_order = 0
        self._timerslack_set = False

    def _ensure_low_timerslack(self) -> None:
        if self._timerslack_set:
            return
        self._timerslack_set = True
        if sys.platform != "linux":
            return
        try:
            ctypes.CDLL(None).prctl(29, ctypes.c_ulong(1000), 0, 0, 0)
        except Exception:  # noqa: BLE001
            pass

    def next_call_id(self) -> int:
        with self._lock:
            self._seq += 1
            return self._seq

    def register(self, call_id, method, mq_order, aggregate, single, deadline, future):
        if not list(mq_order):
            raise RuntimeError("B2 router: RPC %r (call %r) has no response queue to wait on" % (method, call_id))
        call = _B2Call(call_id, method, mq_order, aggregate, single, deadline, future)
        with self._lock:
            self._pending[call_id] = call
            self._order.append(call_id)
        return call

    def _remember_abandoned(self, call_id, idxs):
        remaining = self._abandoned.setdefault(call_id, set())
        remaining |= set(idxs)
        while len(self._abandoned) > 4096:
            self._abandoned.popitem(last=False)

    def abandon(self, call_id):
        """The RPC never reached the workers: no response will carry this id."""
        with self._lock:
            call = self._pending.pop(call_id, None)
            if call is not None:
                self._remember_abandoned(call_id, call.waiting)

    def pending(self) -> int:
        with self._lock:
            return len(self._pending)

    def _oldest(self):
        while self._order and self._order[0] not in self._pending:
            self._order.popleft()
        return self._pending[self._order[0]] if self._order else None

    def _complete(self, call):
        self._pending.pop(call.call_id, None)
        failures = [call.responses[i][1] for i in call.mq_order if call.responses[i][0] != self.success_status]
        future = call.future
        if failures:
            with suppress(InvalidStateError):
                future.set_exception(RuntimeError(
                    "Worker failed with error '%s', please check the stack trace above for the root cause"
                    % (failures[0],)))
            return
        values = [call.responses[i][1] for i in call.mq_order]
        payload = values[0] if call.single else values
        try:
            payload = call.aggregate(payload)
        except Exception as exc:  # noqa: BLE001 - mirrors FutureWrapper._wait_for_response
            with suppress(InvalidStateError):
                future.set_exception(exc)
            return
        with suppress(InvalidStateError):
            future.set_result(payload)

    def _dispatch(self, idx, msg):
        if not isinstance(msg, tuple) or len(msg) < 3:
            raise RuntimeError("B2 router: response on queue %d has no call id (%r): the worker does not run the "
                               "B2 executor" % (idx, type(msg)))
        status, result, call_id = msg[0], msg[1], msg[2]
        with self._lock:
            call = self._pending.get(call_id)
            if call is None:
                remaining = self._abandoned.get(call_id)
                if remaining is not None:
                    remaining.discard(idx)
                    if not remaining:
                        self._abandoned.pop(call_id, None)
                    return
                raise RuntimeError("B2 router: response on queue %d carries unknown call id %r" % (idx, call_id))
            if idx not in call.waiting:
                raise RuntimeError("B2 router: duplicate response for call %r on queue %d" % (call_id, idx))
            oldest = self._oldest()
            if oldest is not None and oldest.call_id != call_id:
                self.n_out_of_order += 1
            call.responses[idx] = (status, result)
            call.waiting.discard(idx)
            self.n_dispatched += 1
            if not call.waiting:
                self._complete(call)

    def _read_one(self, idx, deadline, method):
        mq = self.mqs[idx]
        dequeue_timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
        try:
            msg = mq.dequeue(timeout=dequeue_timeout)
        except TimeoutError as exc:
            self._abandon_oldest_on(idx, method, exc)
            return
        except BaseException as exc:  # noqa: BLE001 - never leave the victim pending (crash -> hang)
            self._abandon_oldest_on(idx, method, exc)
            raise
        self._dispatch(idx, msg)

    def _abandon_oldest_on(self, idx, method, exc):
        timed_out = isinstance(exc, TimeoutError)
        with self._lock:
            victim = None
            for cid in list(self._order):
                call = self._pending.get(cid)
                if call is not None and idx in call.waiting:
                    victim = call
                    break
            if victim is None:
                if timed_out:
                    raise TimeoutError("RPC call to %s timed out." % (method,))
                return
            self._pending.pop(victim.call_id, None)
            self._remember_abandoned(victim.call_id, victim.waiting)
        with suppress(InvalidStateError):
            victim.future.set_exception(
                TimeoutError("RPC call to %s timed out." % (victim.method,)) if timed_out else exc)

    def pump_until_done(self, call_id):
        """Block until `call_id` is resolved, draining oldest-first."""
        while True:
            with self._pump_lock:
                with self._lock:
                    if call_id not in self._pending:
                        return
                    target = self._oldest()
                    if target is None:
                        return
                    idx = min(target.waiting)
                    deadline = target.deadline
                    method = target.method
                self._read_one(idx, deadline, method)

    def pump_available(self) -> int:
        """Route every response already sitting in a queue (never blocks on an empty queue)."""
        routed = 0
        with self._pump_lock:
            while True:
                with self._lock:
                    idxs = set()
                    for cid in self._order:
                        call = self._pending.get(cid)
                        if call is not None:
                            idxs |= call.waiting
                if not idxs:
                    break
                progressed = False
                for idx in sorted(idxs):
                    if not _b2_mq_ready(self.mqs[idx]):
                        continue
                    self._read_one(idx, None, "poll")
                    routed += 1
                    progressed = True
                if not progressed:
                    break
        return routed

    def wait_any(self, timeout=None) -> int:
        """Block until AT LEAST ONE pending response is routed, or `timeout` seconds pass.  Returns how many were
        routed.  A call past its deadline is failed with today's TimeoutError text and counts as routed."""
        routed = self.pump_available()
        if routed:
            return routed
        self._ensure_low_timerslack()
        t_end = None if timeout is None else time.monotonic() + max(0.0, timeout)
        spins = 0
        while True:
            with self._lock:
                idxs = set()
                expiring = None
                for cid in self._order:
                    call = self._pending.get(cid)
                    if call is None:
                        continue
                    idxs |= call.waiting
                    if call.deadline is not None and (expiring is None or call.deadline < expiring[0]):
                        expiring = (call.deadline, cid)
            if not idxs:
                return 0
            now = time.monotonic()
            if expiring is not None and now >= expiring[0]:
                self._expire(expiring[1])
                return 1
            if t_end is not None and now >= t_end:
                return 0
            left = 0.05
            if t_end is not None:
                left = min(left, t_end - now)
            if expiring is not None:
                left = min(left, expiring[0] - now)
            if len(idxs) == 1:
                _b2_mq_wait_data(self.mqs[next(iter(idxs))], left)
            elif spins < 32:
                time.sleep(0.0)
                spins += 1
            else:
                time.sleep(min(left, 0.000025))
            routed = self.pump_available()
            if routed:
                return routed

    def _expire(self, call_id):
        with self._lock:
            call = self._pending.pop(call_id, None)
            if call is None:
                return
            self._remember_abandoned(call_id, call.waiting)
        with suppress(InvalidStateError):
            call.future.set_exception(TimeoutError("RPC call to %s timed out." % (call.method,)))


class B2Future(Future):  # dsv41 v2: a routed RPC's future (was FutureWrapper's b2_router branch)
    """Resolved by ``_B2Router`` by call id, never by position: it is not on the executor's positional deque, and
    ``result`` / ``poll`` / ``wait_briefly`` pump the router.  It inherits ``concurrent.futures.Future``, not upstream's
    ``FutureWrapper`` (that class is defined after this module is imported, and constructing one queues it)."""

    def __init__(self, b2_router: _B2Router, b2_call_id: int):
        self.b2_router = b2_router
        self.b2_call_id = b2_call_id
        super().__init__()

    def result(self, timeout=None):
        if timeout is not None:
            raise RuntimeError("timeout not implemented")

        if not self.done():
            self.b2_router.pump_until_done(self.b2_call_id)
        return super().result()

    def poll(self) -> bool:
        self.b2_router.pump_available()
        return self.done()

    def wait_briefly(self, pending: Sized, deadline: float) -> None:
        """Wait for the oldest uncollected response, until `pending` is non-empty
        or time.monotonic() reaches `deadline`. Call after poll() returns False."""
        self.b2_router.wait_any(max(0.0, deadline - time.monotonic()))

    def _wait_for_response(self):
        """What upstream's positional drain does to a future it pops (a routed one is never on that deque): the
        routed FutureWrapper's get_response raised this, and _wait_for_response set it as the future's exception."""
        with suppress(InvalidStateError):
            self.set_exception(RuntimeError("B2: futures are resolved by the id router only"))


def _b2_worker_caps(wrapper) -> dict:  # dsv41 B2: boot handshake, runs on every worker (callable RPC)
    import importlib.util

    w = getattr(wrapper, "worker", None)
    return {
        "execute_decode": callable(getattr(w, "execute_decode", None)),
        "b2_worker": bool(getattr(w, "_dsv41_b2", False)),
        "nester": importlib.util.find_spec("vllm.v1.worker.dsv41_b2_nester") is not None,
        "config_digest": config.digest(),  # dsv41 v2 (C4): the host compares it with its own
    }


def b2_handshake(executor) -> None:  # dsv41 B2 (was MultiprocExecutor._b2_handshake)
    """The pipeline runtime needs, on EVERY worker, Worker.execute_decode, the worker's own B2 switch and the nester
    module: a tree without them would hang at the first decode micro-batch, so boot is refused instead.  C4: every
    worker must also run with the host's parameters (``config.digest()``); a missing digest counts as different."""
    caps = executor.collective_rpc(_b2_worker_caps)
    bad = {}
    for rank, c in enumerate(caps):
        miss = [k for k in ("execute_decode", "b2_worker", "nester") if not (isinstance(c, dict) and c.get(k))]
        if miss:
            bad[rank] = miss
    if bad or len(caps) != executor.world_size:
        raise RuntimeError(
            "dsv41 v2 pipeline runtime refused: worker(s) without the B2 worker side %r (%d of %d answered)"
            % (bad, len(caps), executor.world_size)
        )
    host = config.digest()  # dsv41 v2 (C4)
    wrong = ["rank %d %s" % (rank, c.get("config_digest") or "missing")
             for rank, c in enumerate(caps) if c.get("config_digest") != host]
    if wrong:
        raise RuntimeError(
            "dsv41 v2: config digest mismatch: host %s, %s (the host and every worker must see the same DSV41_* "
            "parameters)" % (host, ", ".join(wrong))
        )
    logger.info("[B2] executor: decode MQ + id router armed; handshake OK on %d workers", len(caps))


class B2ExecutorMixin:  # dsv41 v2: MultiprocExecutor's B2 methods (the engine loop calls them on the executor)
    """``_init_executor`` calls ``_b2_boot`` first and ``_b2_prepare`` before it builds the MQs; ``_b2_router`` and
    ``rpc_decode_mq`` start as None there and stay None for PP = 1."""

    def _b2_boot(self) -> None:  # dsv41 v2: _init_executor's first statements (was inline) and the early host check
        config.boot_check()  # dsv41 v2: unknown DSV41_* names refuse the boot before any worker is spawned
        # dsv41 v2: the engine process's first profile.resolve (PP >= 2 = B2; check_host resolves the shape right after
        # its RAM-tier-at-PP-1 refusal), then the pipeline runtime's host refusals, before any worker is spawned, so a
        # wrong argv or environment is refused in seconds; Scheduler.__init__ checks again (its line is logged once)
        profile.check_host(self.vllm_config)

    def _b2_prepare(self, _b2_dchunks):  # dsv41 v2: _init_executor's B2 preparation, before the MQs (was inline)
        """(shape, P MQ kwargs, decode MQ depth): ``_b2_dchunks`` comes in as None and goes back as the decode MQ's
        depth under the pipeline shape (it was assigned on that path only)."""
        self._b2_router: _B2Router | None = None
        _b2 = profile.pipeline()  # dsv41 v2: was DSV41_B2=1
        _b2_mq_kw: dict[str, int] = {}  # dsv41 B2: P MQ depth max(10, 2 D_A + 4)
        if _b2:
            # profile.check_host (in _b2_boot) refuses this first; kept for the multiproc path's own guarantee
            if self.parallel_config.nnodes_within_dp != 1:
                raise RuntimeError("dsv41 v2 pipeline runtime refused: single node only (the decode MQ is shm)")
            _b2_install_has_data()
            _b2_pchunks, _b2_dchunks = profile.mq_chunks(self.vllm_config)
            _b2_mq_kw = {"max_chunks": _b2_pchunks}
        return _b2, _b2_mq_kw, _b2_dchunks

    def _b2_rpc(self, router, send_method, args, kwargs, output_rank, aggregate, deadline, non_block):  # dsv41 B2
        """collective_rpc under the router (lifted from MultiprocExecutor.collective_rpc, statements unchanged):
        register BEFORE the enqueue, echo the id on the response."""
        call_id = router.next_call_id()
        future = B2Future(router, call_id)
        router.register(
            call_id, send_method if isinstance(send_method, str) else "callable",
            [output_rank] if output_rank is not None else list(range(len(self.response_mqs))),
            aggregate, output_rank is not None, deadline, future,
        )
        try:
            self.rpc_broadcast_mq.enqueue((send_method, args, kwargs, output_rank, call_id))
        except BaseException:  # the RPC never reached the workers
            router.abandon(call_id)
            raise
        return future if non_block else future.result()

    def execute_decode(  # dsv41 B2
        self,
        scheduler_output: SchedulerOutput,
        grammar_output: GrammarOutput | None,
        non_block: bool = True,
    ) -> "ModelRunnerOutput | Future[ModelRunnerOutput]":
        """B2: ONE RPC for a decode micro-batch (lane-B take + execute + send + sample on the worker) on the decode
        MQ: ("execute_decode", (scheduler_output, grammar_output), {}, output_rank, call_id).  Only the output
        rank answers, once, with what sample_tokens returns, echoing call_id; the router resolves by that id."""
        router = self._b2_router
        assert router is not None and self.rpc_decode_mq is not None, (
            "execute_decode needs the pipeline runtime (PP >= 2)"
        )
        if self.is_failed:
            raise RuntimeError("Executor failed.")
        deadline = time.monotonic() + envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
        output_rank = self.output_rank
        call_id = router.next_call_id()
        future = B2Future(router, call_id)
        router.register(call_id, "execute_decode", [output_rank], lambda x: x, True, deadline, future)
        try:
            self.rpc_decode_mq.enqueue(
                ("execute_decode", (scheduler_output, grammar_output), {}, output_rank, call_id)
            )
        except BaseException:
            router.abandon(call_id)
            raise
        return future if non_block else future.result()

    def wait_any(self, timeout: float | None = None) -> int:  # dsv41 B2
        """Block until at least one outstanding response has been routed by id (or `timeout`)."""
        router = getattr(self, "_b2_router", None)
        return 0 if router is None else router.wait_any(timeout)

    def pump_available(self) -> int:  # dsv41 B2
        """Route every response that is already waiting.  Never blocks on an empty queue."""
        router = getattr(self, "_b2_router", None)
        return 0 if router is None else router.pump_available()


class B2WorkerProcMixin:  # dsv41 v2: WorkerProc's B2 busy loop (worker_busy_loop hands over when self._b2)
    """The decode MQ handle decides ``WorkerProc._b2``; the handshake checks that every worker runs this side.

    ``WorkerProc.handle_output(output, call_id, lane)``: the call id rides with the output through the hand-off thread
    and is echoed on the response.  ``lane`` (1 = a decode MB, from the nester) is informational: both lanes run on ONE
    stream, so the single FIFO hand-off thread never holds a D behind a P whose D2H completes later."""

    def _b2_worker_busy_loop(self):  # dsv41 B2
        """The pipeline runtime: every message carries the engine's call id (echoed on the response).  Once serving
        (the first execute_model, i.e. the first prefill-channel MB) the B2Nester replaces the blocking dequeue:
        it runs clean decode MBs from the decode MQ at top level (and nested, from the runner's hooks) and
        returns the next prefill-channel message, never blocking on either queue.  Before that (handshake, KV
        sizing, warm-up) the decode MQ is provably empty -- a D is built only after a P was processed -- and
        the nester is not built yet: it needs the post-KV worker state (lane hops, board)."""
        nester = None
        while True:
            with get_watch_dog().disable():
                if nester is None:
                    msg = self.rpc_broadcast_mq.dequeue(indefinite=True)
                    if msg[0] == "execute_model":
                        from vllm.v1.worker.dsv41_b2_nester import B2Nester

                        nester = B2Nester(self)
                else:
                    msg = nester.next_p_msg()
            self._b2_execute_worker_rpc(msg)
            del msg

    def _b2_execute_worker_rpc(self, msg) -> None:  # dsv41 B2
        method, args, kwargs, output_rank = msg[0], msg[1], msg[2], msg[3]
        call_id = msg[4] if len(msg) > 4 else None
        try:
            if isinstance(method, str):
                func = getattr(self.worker, method)
            elif isinstance(method, bytes):
                func = partial(cloudpickle.loads(method), self.worker)
            watchdog = get_watch_dog()
            watchdog.feed()
            output = func(*args, **kwargs)
            watchdog.feed()
            if output_rank is None or self.rank == output_rank:
                self.handle_output(output, call_id)
        except Exception as e:
            if hasattr(e, "add_note"):
                e.add_note(traceback.format_exc())
            logger.exception("WorkerProc hit an exception.")
            if output_rank is None or self.rank == output_rank:
                self.handle_output(e, call_id)

