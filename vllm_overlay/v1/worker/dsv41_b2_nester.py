# SPDX-License-Identifier: Apache-2.0
# dsv41 B2 -- port of GLM's g141 b2_nester.py (GLM N5 tree, B2 v1.0); DSV deltas are marked dsv41 B2
"""B2 worker loop and nesting.

One `B2Nester` per worker process, built by WorkerProc's B2 busy loop when the first execute_model arrives (dsv41
B2, H1: it needs the post-KV worker state -- lane hops, board -- and the decode MQ is empty until then):

  intake    the decode MQ (`rpc_decode_mq`, owned by g140) is read with the non-blocking `has_data()` into a local
            FIFO, at every top-level poll and at every nest point.  Messages are the 5-tuple
            ("execute_decode", (so, grammar_output), {}, output_rank, call_id); D-channel seqs must arrive 1, 2, 3 ...
            (GLM offered the head to the lane-B hop's early NCCL irecv here; DSV registers its copy-engine take at
            intake and the R-d gate posts it -- see the dsv41 B2 paragraph below.)
  top level `next_p_msg()` replaces the busy loop's blocking dequeue: it runs clean decode heads first (top-level
            clean predicate), applies ready lifecycle, and returns the next prefill-channel message as soon as one is
            available; it never blocks on either queue (bounded idle backoff).
  B0w       first statement of the runner's execute_model for a prefill-channel MB, before it touches ANY runner
            state: the host waits there until the MB's lane-A hop has landed (ranks > 0) and every relay its top
            applies or flushes has landed (B2Unit.p_ready); meanwhile it runs clean decode heads under TOP-LEVEL rules
            (no NEST_MAX / PROG / nestable limits: the P has not started).  This is the only place a host waits for
            another rank, and it can always run the decode MBs other ranks already ran: a context-wide sync on one
            rank (lazy module load, Triton / DeepGEMM JIT, cudaFree) then stalls, never hangs (REVIEW B1).
  B0        before a lane-A forward touches its hop landing (runner): records the prologue event (U1) and starts
            PROG; the landing was awaited by B0w (asserted here, R-b).
  B_L       after each decoder layer of an ARMED lane-A eager prefill forward (model.py layer loop): records a local
            layer event, pacing keeps the host at most N layers ahead using only query() on local events (R-c, no
            synchronize), and nests at most NEST_MAX clean decode heads per boundary, under a GPU time-share cap S
            (PROG).  Arming: lane A, eager, not a dummy / profile / capture run, has prefill, >= PACE_MIN tokens.
  nest      Worker.execute_decode -> `B2Unit.run_decode_mb` (g143) inside lane_scope(B), then
            handle_output(result, call_id, lane=1) on the output rank: exactly one response per decode MB; a failed
            one is answered with the exception and the worker then stops (fail-stop: the error propagates out of
            the outer MB / out of next_p_msg, and every later next_p_msg raises).  The
            hand-off only enqueues to the async output thread (async scheduling is required), so a full response
            ring never blocks a layer loop.

Fail-stop: any exception raised here (intake, B0, a layer boundary, a decode MB, the top-level loop) marks the worker
dead; every later next_p_msg raises, so the busy loop exits (a lane-A hop silently skipped by an abandoned P would
otherwise shift the prefill channel by one MB; REVIEW m3).

Clean predicate for the decode head:
  C4  nested only (B0 / layer boundaries; not top level, not B0w): so.b2_nestable
  C6  every row present on this rank, its final prefill chunk sampled here, its relay landed (host query)
  C5  lane-B hop landed (host query of the copy-engine landing event).  g150 (R-b'; was DSV41_B2_EARLY=1, the
      default, always on in v2): at TOP LEVEL (next_p_msg, no P waiting) it suffices that its take is posted --
      which R-d allows only after the upstream submit was posted -- so the compute stream's device wait on the
      landing needs GPU progress only.  Nested / B0w: landed, as before.
  C8  lane-B send FIFO not backed up (no deferred lane-B submit on this rank)

dsv41 B2: both lanes hop over T1's copy-engine rings (gpu/dsv41_b2_hop.py), so there is no NCCL
irecv to pre-post: every queued D's take is registered at intake and posted by the R-d gate.  DSV rules on top of
GLM's: a P arms only when the engine had decoding requests when it built it (`b2_decoding`), every rank nests (dsv41
v2: DSV41_B2_NEST_RANKS was removed), and an Engram rank (PP0 / PP1: the D's prologue host-syncs the stream) nests only
once the outer P's enqueued layers completed.

DSV41_B2_STATS_S sets the stats log interval when a nester is built.
"""
import atexit
import ctypes
import logging
import os
import sys
import threading
import time
import traceback
from collections import deque

from vllm.dsv41 import config, profile

logger = logging.getLogger("vllm.v1.worker.dsv41_b2_nester")


def _set_low_timerslack_ns(ns: int = 1000) -> None:
    """Lower Linux thread timer slack (default 50 us -> 1 us) for tight polling."""
    if sys.platform != "linux":
        return
    try:
        ctypes.CDLL(None).prctl(29, ctypes.c_ulong(ns), 0, 0, 0)
    except Exception:  # noqa: BLE001
        pass


B2_PROG_SHARE = 0.55  # dsv41 neon: post-RPP short PP2-PP4 chunks need higher share than 0.3
B2_NEST_EWMA_MS = 5.0  # dsv41 neon: lower initial per-nest GPU cost estimate (was 8.0)
PACE_N = 1  # host <= N layers ahead of its GPU
NEST_MAX = 1  # nested decode MBs per layer boundary
SPIN_YIELDS = 200  # polls with sleep(0) before sleeping BACKOFF_US
ACTIVE_BACKOFF_US = 15  # tight backoff when a decode MB is queued on the critical path
BACKOFF_US = 50
IDLE_US = 500  # idle sleep cap at top level (both channels empty, long idle)
IDLE_SPIN_US = 2000  # top level: sleep(0) polls for this long first
IDLE_RAMP_MS = 50  # ramp past BACKOFF_US only after this much idleness
STATS_EVERY = 2000
STALL_S = 30.0  # stall dump after this long without B2 progress
STASH_MAX_TOKENS = 72  # dsv41 B2: a nested D's scheduled tokens (padded <= the 72-token capture size <= W=128)
STASH_W_FLOOR = 128  # dsv41 B2: = dsv41_b2_lanes.STASH_ROWS (W without a runner stash: tests)


class B2ProtocolError(RuntimeError):
    pass


class Prog:
    """PROG: nested GPU time over the outer forward's elapsed time stays <= share.  GPU costs are harvested from
    (start, end) event pairs only after query() says the end completed -- never elapsed_time on a running event."""

    def __init__(self, be, share, ewma_ms):
        self.be = be
        self.share = float(share)
        self.ewma = float(ewma_ms)
        self.t0 = 0.0
        self.charged = 0.0
        self.pending = []

    def begin(self, now):
        self.harvest()
        self.t0 = now
        self.charged = 0.0
        self.pending = []

    def allows(self, now):
        est = self.charged + len(self.pending) * self.ewma
        return est <= self.share * (now - self.t0) * 1e3

    def charge(self, e0, e1):
        self.pending.append((e0, e1))

    def harvest(self):
        if not self.pending:
            return
        keep = []
        for e0, e1 in self.pending:
            if self.be.query(e1):
                ms = float(self.be.elapsed_ms(e0, e1))
                self.charged += ms
                self.ewma = 0.8 * self.ewma + 0.2 * ms
            else:
                keep.append((e0, e1))
        self.pending = keep


class _LaneApi:
    """lane accessors (resolved lazily so the class can be unit-tested without vLLM)."""

    def __init__(self):
        from vllm.v1.worker.gpu import dsv41_b2_lanes as _le  # dsv41 B2

        self.current_lane = _le.current_lane
        self.LANE_A = _le.LANE_A
        self.LANE_B = _le.LANE_B


def _model_hook(runner):
    """The layer-loop hook slot of the model's B2 adapter (dsv41_b2_lanes.B2NestAdapter), or None: B0 still works,
    no layer boundaries."""
    fn = getattr(runner, "_dsv41_b2_backbone", None)
    backbone = fn() if fn is not None else None
    return getattr(backbone, "b2_layer_hook", None)


def _board_key(mq):
    """Unique per serving instance and identical on every worker: the decode MQ's shared-memory name."""
    try:
        return mq.buffer.shared_memory.name
    except Exception:  # noqa: BLE001 - not an shm MQ (tests): the parent pid is shared by the 5 workers
        return "pp%d" % os.getppid()


class B2Nester:
    def __init__(self, proc, runner=None, be=None, lane_api=None, hook=None):
        self.proc = proc
        self.rank = proc.rank
        self.p_mq = proc.rpc_broadcast_mq
        self.d_mq = getattr(proc, "rpc_decode_mq", None)
        if self.d_mq is None:
            raise B2ProtocolError(
                "the pipeline runtime is on but the worker has no rpc_decode_mq (host side of B2 not applied?)")
        if getattr(proc, "use_async_scheduling", True) is False:
            # handle_output would enqueue on the response MQ synchronously -- from inside a prefill's layer loop,
            # where rank 4's 10-chunk response ring may be full until the engine pumps (g140 README).
            raise B2ProtocolError("the pipeline runtime needs async scheduling (the output hand-off thread)")
        self.runner = runner if runner is not None else proc.worker.worker.model_runner
        wk = getattr(proc, "worker", None)
        # Worker.execute_decode (g143): same unit, plus the worker's inference_mode + with_gpu_sync_check wrappers
        self.decode_fn = getattr(wk, "execute_decode", None) if wk is not None else None
        if self.decode_fn is None:
            self.decode_fn = lambda so, g: self.unit().run_decode_mb(so, g)
        if be is None:
            from vllm.v1.worker.gpu.dsv41_b2_hop import TorchBackend  # dsv41 B2

            be = TorchBackend(getattr(self.runner, "device", None))
        self.be = be
        self.lane = lane_api if lane_api is not None else _LaneApi()
        self.hook = hook if hook is not None else _model_hook(self.runner)
        self.dq = deque()  # (seq, so, grammar_output, output_rank, call_id)
        self.next_seq = 1
        self.nesting = False
        # dsv41 v2: the parameters, read once per nester
        self.prog_share = B2_PROG_SHARE  # nested GPU time / elapsed outer-forward time
        self.nest_ewma_ms = B2_NEST_EWMA_MS  # initial per-nest GPU cost estimate
        self.pace_min = profile.B2_PACE_MIN  # arm layer boundaries for prefill forwards >= this
        self.stats_s = float(config.get("DSV41_B2_STATS_S"))  # stats line at least this often while active (0 = off)
        self.armed = False
        self.q = deque()  # pacing: local events of the armed forward (layers, nests)
        self.pro_ev = None  # U1: prologue of the current lane-A MB
        self.pro_done = True
        self.p_decoding = 0  # dsv41 B2: so.b2_decoding of the P whose B0w ran last
        self.quiesce = False  # dsv41 B2 (B-2): set once the lane layer is active (below)
        self.prog = Prog(be, share=self.prog_share, ewma_ms=self.nest_ewma_ms)
        self.st = {"top": 0, "b0w": 0, "nest_layer": 0, "boundaries": 0, "armed": 0,
                   "pace_waits": 0, "b0w_waits": 0, "idle": 0, "why": {}}
        self.n_calls = 0
        self.dead = None  # first exception on a B2 path: this worker stops (fail-stop)
        self.top_pairs = []  # (e0, e1) timing events of top-level decode MBs, harvested by query()
        self._timing_ev_pool = []  # reusable timing events for top_pairs (avoids cudaEventCreate/Destroy per MB)
        self.st["top_gpu_ms"] = 0.0
        self.st["top_while_p"] = 0
        self.st["sync_probe"] = 0  # dsv41 v2: the probe is gone; the [g141] line keeps its field (always 0)
        self.st["bnd"] = {}  # per armed layer boundary without a nest: why (empty / cap / prologue / prog / hop ...)
        self.st["bnd_d"] = 0  # armed layer boundaries that saw a queued decode MB
        self._nest_why = ""
        self.diag = {"phase": "init", "p": None, "b0w": "", "dproc": None, "p_it": None, "head": ("", 0.0)}
        self.t_progress = time.monotonic()
        self.n_progress = 0
        self.t_stats = time.monotonic()
        self.n_stats_mark = -1
        self.final_logged = False
        self._dumped_at = None
        self.main_ident = threading.get_ident()
        _set_low_timerslack_ns(1000)
        self.runner.b2_nester = self
        # dsv41 KVOX2: the KV offload's chunk pump, run at every poll (None: KVO copies are not paced)
        _kvc = getattr(self.runner, "kv_connector", None)
        _fn = getattr(_kvc, "ram_pump_fn", None) if _kvc is not None else None
        self._kvo_pump = _fn() if _fn is not None else None
        self.gate = self._bind_gate()  # activates the unit + lane layer (dsv41 B2)
        self.quiesce = bool(getattr(self.runner, "b2_quiesce_rank", False))  # dsv41 B2 (B-2)
        self._g150_init()  # glm53 q-route g150: R-b' top-level early launch
        logger.info("[B2] rank %d nester: PACE=%d NEST_MAX=%d PROG_SHARE=%.2f NEST_EWMA_MS=%.1f PACE_MIN=%d "
                    "TOP_MAX=%d STATS_EVERY=%d STATS_S=%.0f STALL_S=%.0f board=%s nest=%s engram_quiesce=%s early=%s",
                    self.rank, PACE_N, NEST_MAX, self.prog.share, self.nest_ewma_ms, self.pace_min,
                    0,  # dsv41 v2: TOP_MAX (removed; production ran 0 = no limit)
                    STATS_EVERY, self.stats_s, STALL_S, "on" if self.gate is not None else "off",
                    "on",  # dsv41 v2: nest= (every rank nests; NEST_RANKS removed)
                    self.quiesce,
                    True)  # dsv41 v2: early= (g150's R-b' top-level early launch is always on)
        threading.Thread(target=self._stall_loop, name="b2-stall-%d" % self.rank, daemon=True).start()
        if self.stats_s > 0:
            atexit.register(self._final_stats)

    def _bind_gate(self):
        """R-d: this worker's board + gate (shared memory keyed by the decode MQ), bound to both lanes' copy-engine
        hops and to the SR-K relay (dsv41 B2: the unit owns them; runner.b2_gate is what they read).  A runner
        may bring its own gate (simulation); `False` runs without one (control run)."""
        r = self.runner
        gate = r.__dict__.get("b2_gate")
        if gate is False:  # explicitly off (simulation control run)
            return None
        if gate is None:
            from vllm.v1.worker.gpu import dsv41_b2_hop as _h

            world = int(getattr(r, "b2_pp_world"))
            board = _h.Board.attach(_board_key(self.d_mq), world)
            board.mark_attached(self.rank)
            atexit.register(board.close)  # unlinks at exit if the early unlink below never ran
            gate = _h.B2Gate(board, self.rank, world)
            gate.pollers.append(board.unlink_when_attached)  # creator: unlink once every rank mapped it (no unit)
            r.b2_gate = gate
        self.unit().bind_gate(gate)  # lanes + SR-K relay poller
        return gate

    def _progress(self):
        self.t_progress = time.monotonic()
        self.n_progress += 1

    # ---- helpers ----------------------------------------------------------------------------------------------
    def unit(self):
        return self.runner._dsv41_b2_unit()  # dsv41 B2

    def _backoff(self, spins):
        self.be.sleep(0.0 if spins < SPIN_YIELDS else BACKOFF_US * 1e-6)
        return spins + 1

    def _idle(self, spins, t_idle0):
        """Top-level wait.  Spins with sleep(0) for IDLE_SPIN_US, then ACTIVE_BACKOFF_US while a decode MB is
        queued waiting on its hop/relay (tightened by PR_SET_TIMERSLACK=1us), or BACKOFF_US when empty; ramps
        towards IDLE_US only when no decode MB is queued AND idle for IDLE_RAMP_MS."""
        idle_s = self.be.now() - t_idle0
        if idle_s < IDLE_SPIN_US * 1e-6:
            self.be.sleep(0.0)
        elif self.dq:
            self.be.sleep(ACTIVE_BACKOFF_US * 1e-6)
        elif idle_s < IDLE_RAMP_MS * 1e-3:
            self.be.sleep(BACKOFF_US * 1e-6)
        else:
            self.be.sleep(min(IDLE_US, BACKOFF_US * (1 + spins // 64)) * 1e-6)
        return spins + 1

    def _fatal(self, e):
        if self.dead is None:
            self.dead = e

    def _why(self, reason):
        w = self.st["why"]
        w[reason] = w.get(reason, 0) + 1

    # ---- intake ------------------------------------------------------------------------------------------------
    def pump(self):
        try:
            return self._pump()
        except BaseException as e:
            self._fatal(e)
            raise

    def _pump(self):
        n = 0
        while self.d_mq.has_data():
            msg = self.d_mq.dequeue()
            if msg[0] != "execute_decode":
                raise B2ProtocolError("decode MQ carried %r (only execute_decode is allowed)" % (msg[0],))
            args = msg[1]
            so = args[0]
            grammar = args[1] if len(args) > 1 else None
            seq = int(so.b2_chan_seq)
            if seq != self.next_seq:
                raise B2ProtocolError("decode MQ seq %d, expected %d" % (seq, self.next_seq))
            self.next_seq += 1
            self.dq.append((seq, so, grammar, msg[3], msg[4] if len(msg) > 4 else None))
            self.unit().register_decode(seq, so)  # dsv41 B2: its lane-B take, posted by the R-d gate
            n += 1
        if self.gate is not None:
            self.gate.poll()  # R-d: every deferred take / submit that became ready, then the SR-K harvest
        if self._kvo_pump is not None:  # dsv41 KVOX2: after the hops just posted, the next paced KV chunk
            self._kvo_pump()
        return n

    # ---- clean predicate ---------------------------------------------------------------------------------------
    def head_clean(self, nested):
        ok, why = self._head_clean(nested)
        if self.dq:
            self.diag["head"] = (why, time.monotonic())
        return ok, why

    def _head_clean(self, nested):
        if not self.dq:
            return False, "empty"
        seq, so, _g, _o, _c = self.dq[0]
        if nested and not getattr(so, "b2_nestable", True):
            return False, "grammar"
        ok, why = self.unit().decode_ready(so)
        if not ok:
            return False, why
        u = self.unit()  # dsv41 B2: lane-B hop state lives in the unit
        if not u.d_landed(seq):
            return False, "hop"
        if not u.d_send_free():
            return False, "ring"
        return True, ""

    def _can_nest(self):
        if not self.dq:
            self._nest_why = "empty"
            return False
        if not self.pro_done:
            if self.pro_ev is not None and not self.be.query(self.pro_ev):
                self._why("prologue")
                self._nest_why = "prologue"
                return False
            self.pro_done = True
        if not self.prog.allows(self.be.now()):
            self._why("prog")
            self._nest_why = "prog"
            return False
        ok, why = self.head_clean(nested=True)
        if not ok:
            self._why(why)
            self._nest_why = why
            return False
        # dsv41 B2 (B-2) / neon-engram-no-quiesce: Engram rank, the outer P's layers still run.
        # After head_clean: only drain when this decode MB cannot be proved
        # sync-free by NeonEngramHost (falls back to True on fallback decodes or mocks without the hook).
        if self.quiesce and self.q and self._needs_quiesce(self.dq[0][1]):
            self._nest_why = "quiesce"
            return False
        if not self._fits_stash(self.dq[0][1]):  # dsv41 B2: stash width W
            self._why("stash")
            self._nest_why = "stash"
            return False
        return ok

    def _needs_quiesce(self, so):  # dsv41 neon-engram-no-quiesce
        fn = getattr(self.runner, "b2_needs_quiesce", None)
        return True if fn is None else bool(fn(so))

    def _fits_stash(self, so):  # dsv41 B2
        """NEST' 4.1: the rows a nested D can write into the shared token-row buffers stay inside the stashed W.
        Bound 1: its scheduled tokens (padded <= the FULL-graph capture size <= W).  Bound 2: the indexer's
        requires_padding decode path writes top-k in a (num_reqs, max_decode_len) layout before unpacking
        (sparse_attn_indexer.py: topk_indices_buffer[:batch_size * next_n]), so num_reqs * max tokens per row
        can exceed the token count when the rows' widths differ (review B2-2)."""
        stash = getattr(self.runner, "b2_stash", None)
        w = int(getattr(stash, "rows", STASH_W_FLOOR))
        nst = so.num_scheduled_tokens or {}
        if int(so.total_num_scheduled_tokens) > STASH_MAX_TOKENS:
            return False
        return len(nst) * max(nst.values(), default=0) <= w

    # glm53 q-route g150 ------------------------------------------------------------
    def _g150_init(self):
        """R-b' state (always built in v2; was DSV41_B2_EARLY=1)."""
        self._g150_cand = 0  # seq of the head _g150_top_clean admitted early (0 = none)
        self.st["early"] = 0  # top-level decode MBs launched before their hop landed
        self.st["early_p_first"] = 0  # an early launch skipped because a P message was waiting
        self.st["early_sync_probe"] = 0
        logger.info("[B2] rank %d R-b' armed: top-level decode MBs launch once their lane-B take is posted (after "
                    "the upstream submit, R-d); nested ones, B0w and lane A keep host-confirmed landing (board %s)",
                    self.rank, "on" if self.gate is not None else "OFF -- early launch never fires")

    def _g150_top_clean(self, ok, why):
        """R-b' for the TOP-LEVEL loop only (next_p_msg).  The head failed the clean predicate on "hop" alone (every
        other condition -- decode_ready: rows present, final prefill chunk sampled, relay_src, relay landed -- passed
        first): it may run now if this rank's irecv for it and the upstream isend are both posted (R-d board) and its
        send-ring slot is free (C8).  Not while a P message waits: that P goes first instead of queueing behind a
        device wait (B0w / layer boundaries / nests never come here)."""
        self._g150_cand = 0
        if ok or why != "hop" or not self.dq:
            return ok, why
        if self.p_mq.has_data():
            self.st["early_p_first"] += 1
            return ok, why
        seq = self.dq[0][0]
        u = self.unit()  # dsv41 B2: a posted copy-engine take is the R-b' condition
        if not u.d_posted(seq):
            return ok, why
        if not u.d_send_free():
            return False, "ring"
        self._g150_cand = seq
        return True, ""

    def _g150_after_head(self):
        cand, self._g150_cand = self._g150_cand, 0
        if cand:
            self.st["early"] += 1

    def _g150_state(self):
        return ("cand=%d early=%d p_first=%d sync_probe=%d"
                % (self._g150_cand, self.st["early"], self.st["early_p_first"], self.st["early_sync_probe"]))

    # ---- one decode MB -----------------------------------------------------------------------------------------
    def _run_head(self):
        seq, so, grammar, orank, cid = self.dq.popleft()
        here = orank is None or self.rank == orank
        try:
            res = self.decode_fn(so, grammar)
        except Exception as e:
            if here:
                self.proc.handle_output(e, cid, 1)  # exactly one reply per D, also on failure
            self.dead = e
            raise
        if here:
            self.proc.handle_output(res, cid, 1)
        self._progress()
        return seq

    def _nest(self, where):
        be = self.be
        e0 = be.record(be.event(timing=True))
        stash = getattr(self.runner, "b2_stash", None)  # dsv41 B2 (NEST' 4.1): before the D's prologue
        if stash is not None:
            stash.stash()
        self.nesting = True
        try:
            self._run_head()
        except BaseException:
            self.nesting = False
            if stash is not None and getattr(stash, "before_stash", None) is not None:
                # dsv41 RPP: a stash that carries host state (the replay batch) is closed on a failed
                # decode too; the decode's own error is the one to report.
                try:
                    stash.restore()
                except Exception:  # noqa: BLE001
                    pass
            raise
        self.nesting = False
        if stash is not None:
            stash.restore()  # after the whole unit, incl. its send clone (pp_topk / pp_cand are views)
        e1 = be.record(be.event(timing=True))
        self.prog.charge(e0, e1)
        if self.armed:
            self.q.append(e1)
        self.st[where] += 1
        self._maybe_stats()

    def _maybe_stats(self):
        n = self.st["top"] + self.st["b0w"] + self.st["nest_layer"]
        if n % STATS_EVERY == 0:
            self._log_stats("every %d" % STATS_EVERY)

    def _tick(self):
        """Time-based stats: at least every STATS_S while there was B2 activity since the last line (gate)."""
        if (self.stats_s > 0 and self.n_progress != self.n_stats_mark
                and time.monotonic() - self.t_stats >= self.stats_s):
            self._log_stats("%.0fs" % self.stats_s)

    def _final_stats(self):
        if not self.final_logged and self.runner.__dict__.get("b2") is not None:
            self.final_logged = True
            try:
                self._log_stats("final", harvest=threading.get_ident() == self.main_ident)
            except Exception:  # noqa: BLE001 - interpreter shutdown
                pass

    def _stats_line(self):
        u = self.unit()
        bnd = sorted(self.st["bnd"].items(), key=lambda kv: -kv[1])
        g = self.gate
        return ("[g141] rank %d decode MBs top=%d (while a P waited %d, GPU %.0f ms) b0w=%d (P waits %d) "
                "nest_layer=%d armed=%d boundaries=%d (with a D queued %d) nonnest=%s pace_waits=%d deferred=%s "
                "lifecycle pending=%d deferred=%d relay unlanded=%d flushed=%d gc=%d sync_probe=%d gate=%s "
                "quiesce_waits=%d"
                % (self.rank, self.st["top"], self.st["top_while_p"], self.st["top_gpu_ms"], self.st["b0w"],
                   self.st["b0w_waits"], self.st["nest_layer"], self.st["armed"], self.st["boundaries"],
                   self.st["bnd_d"], bnd, self.st["pace_waits"],
                   sorted(self.st["why"].items(), key=lambda kv: -kv[1])[:8], len(u.lifecycle.pending),
                   u.lifecycle.n_deferred, u.relay.n_unlanded, getattr(u.relay, "n_flushed", 0), u.relay.n_gc,
                   self.st["sync_probe"],
                   "off" if g is None else "deferred %d posted %d" % (g.n_deferred, g.n_posted),
                   self.st.get("quiesce_waits", 0)))

    def _log_stats(self, why, harvest=True):
        if harvest:
            self._harvest_top()  # CUDA event queries: main thread only
        self.t_stats = time.monotonic()
        self.n_stats_mark = self.n_progress
        logger.info("%s [%s]", self._stats_line(), why)
        if self.st["early"] or self.st["early_p_first"]:  # glm53 q-route g150: only once it did something
            logger.info("[g150] rank %d %s [%s]", self.rank, self._g150_state(), why)

    # ---- stall dump (daemon thread: host-side reads only, no CUDA, no lock the main thread holds) -----------------
    def _stall_loop(self):
        period = max(1.0, min(5.0, STALL_S / 4.0))
        while True:
            time.sleep(period)
            try:
                text = self._stall_check(time.monotonic())
                if text is not None:
                    logger.warning(text)
            except Exception as e:  # noqa: BLE001 - diagnostics must never take the worker down
                try:
                    logger.warning("[g141] rank %d stall dump failed: %r", self.rank, e)
                except Exception:  # noqa: BLE001
                    pass

    def _stall_check(self, now, stall_s=None):
        """The dump text when B2 work is pending and nothing progressed for STALL_S -- once per stall -- else None."""
        stall_s = STALL_S if stall_s is None else stall_s
        g = self.gate
        last = max(self.t_progress, g.t_post if g is not None else 0.0)
        quiet = now - last
        if quiet < stall_s or (self.diag.get("phase") == "idle" and not self.dq):
            return None
        if self._dumped_at == last:
            return None
        self._dumped_at = last
        return self._dump(quiet)

    def _dump(self, quiet):
        """One multi-line state dump of this rank (pure Python reads of B2 state; may race benignly)."""
        out = ["[g141] STALL rank %d: no B2 progress for %.1f s" % (self.rank, quiet)]

        def add(label, fn):
            try:
                out.append("  %s: %s" % (label, fn()))
            except Exception as e:  # noqa: BLE001
                out.append("  %s: <%r>" % (label, e))

        d = self.diag
        add("phase", lambda: "%s p(mb,chan_seq)=%s b0w_wait=%s b2_d_processed=%s nesting=%s armed=%s dead=%r"
            % (d.get("phase"), d.get("p"), d.get("b0w"), d.get("dproc"), self.nesting, self.armed, self.dead))
        add("lane-A landing", lambda: "posted=%s" % (
            None if d.get("p_it") is None else getattr(d["p_it"], "b2_posted", lambda: "?")()))
        add("dq", lambda: "%d queued, next seq %d, heads %s; last head check %r %.1fs ago" % (
            len(self.dq), self.next_seq,
            [(x[0], getattr(x[1], "b2_mb_id", None), len(getattr(x[1], "num_scheduled_tokens", {}) or {}),
              getattr(x[1], "b2_nestable", None)) for x in list(self.dq)[:3]],
            d["head"][0], time.monotonic() - d["head"][1] if d["head"][1] else -1.0))
        u = self.runner.__dict__.get("b2")
        if u is not None:
            add("lifecycle", lambda: "d_seq_done=%d pending=%s" % (u.lifecycle.d_seq_done, list(u.lifecycle.pending)[:12]))
            add("relay owners", lambda: sorted(list(u.relay.owner.items()))[:24])
            add("relay", lambda: u.relay.state())  # dsv41 B2: SR-K
        add("lanes", lambda: self.unit().lanes_state())  # dsv41 B2
        add("g150 R-b' early", self._g150_state)  # glm53 q-route g150
        g = self.gate
        if g is not None:
            add("gate pending", lambda: g.pending())
            add("board (rank: b_sent a_sent a_taken relay_a relay_b)", lambda: g.board.rows())
        if u is not None:
            add("stats", self._stats_line)
        frame = sys._current_frames().get(self.main_ident)
        if frame is not None:
            out.append("  main thread stack:\n" + "".join(traceback.format_stack(frame)[-25:]))
        return "\n".join(out)

    def _acquire_timing_ev(self):
        if self._timing_ev_pool:
            return self._timing_ev_pool.pop()
        return self.be.event(timing=True)

    def _release_timing_ev(self, ev):
        if hasattr(ev, "record") and len(self._timing_ev_pool) < 256:
            self._timing_ev_pool.append(ev)

    def _harvest_top(self):
        keep = []
        for p in self.top_pairs:
            e0, e1 = p[0], p[1]
            if self.be.query(e1):
                self.st["top_gpu_ms"] += float(self.be.elapsed_ms(e0, e1))
                self._release_timing_ev(e0)
                self._release_timing_ev(e1)
            else:
                keep.append(p)
        self.top_pairs = keep

    # ---- top level ---------------------------------------------------------------------------------------------
    def next_p_msg(self):
        """Run clean decode heads at top level; return the next prefill-channel message (never blocks)."""
        if self.dead is not None:
            raise RuntimeError("[g141] worker stopped after a failure on a B2 path") from self.dead
        # The busy loop runs outside torch.inference_mode, unlike the runner's decorated entry
        # points, so top-level lifecycle / relay work here hit "Inplace update to inference tensor outside
        # InferenceMode" (b2_unit.apply_ready). Every B2 path reached from the busy loop starts here.
        import torch

        try:
            with torch.inference_mode():
                return self._next_p_msg()
        except BaseException as e:
            self._fatal(e)
            raise

    def _next_p_msg(self):
        spins = 0
        t_idle0 = self.be.now()
        self.n_calls += 1
        if self.n_calls % 64 == 0:
            self.unit().relay.gc()  # dead relay entries are dropped even when the loop is never idle
        self.diag["phase"] = "top"
        self.diag["p"] = None
        while True:
            self.pump()
            self._tick()
            u = self.unit()
            if u.lifecycle.apply_ready():
                u.relay.gc()  # freed slots: their relay entries are dead (dropped once landed)
            ok, why = self.head_clean(nested=False)
            # glm53 q-route g150: R-b' -- the head may launch before its hop landed
            ok, why = self._g150_top_clean(ok, why)
            if ok:
                p_waiting = self.p_mq.has_data()
                be = self.be
                e0 = be.record(self._acquire_timing_ev())
                try:
                    self._run_head()
                except Exception:
                    logger.exception("[g141] top-level decode MB failed (answered; this worker stops)")
                    raise
                self._g150_after_head()  # glm53 q-route g150
                e1 = be.record(self._acquire_timing_ev())
                self.top_pairs.append((e0, e1))
                if len(self.top_pairs) >= 16:
                    self._harvest_top()
                self.st["top"] += 1
                if p_waiting:
                    self.st["top_while_p"] += 1
                self._maybe_stats()
                spins = 0
                t_idle0 = be.now()
                continue
            if self.p_mq.has_data():
                self._progress()
                self.diag["phase"] = "p"
                return self.p_mq.dequeue(indefinite=True)
            if getattr(self.p_mq, "shutting_down", False):
                self._final_stats()
                raise RuntimeError("cancelled")
            if spins % 256 == 0:
                u.relay.gc()
            self.st["idle"] += 1
            if not self.dq:
                self.diag["phase"] = "idle"  # nothing queued: not a stall
                self.t_progress = time.monotonic()
            else:
                self.diag["phase"] = "top-wait"
            spins = self._idle(spins, t_idle0)

    # ---- B0w: the top of a prefill-channel MB (before any runner state is touched) ----------------------------------
    def b0w(self, so, it):
        if self.nesting or int(getattr(so, "b2_chan", 0)) != 0 or self.lane.current_lane() != self.lane.LANE_A:
            return
        try:
            self._b0w(so, it)
        except BaseException as e:
            self._fatal(e)
            raise

    def _b0w(self, so, it):
        self.p_decoding = int(getattr(so, "b2_decoding", 0) or 0)  # dsv41 B2: arming rule (B-5)
        q = getattr(it, "b2_landed_query", None) if it is not None else None
        u = self.unit()
        spins = 0
        d = self.diag
        d["phase"], d["p"], d["p_it"] = "b0w", (getattr(so, "b2_mb_id", None), getattr(so, "b2_chan_seq", None)), it
        d["dproc"] = getattr(so, "b2_d_processed", None)
        while True:
            if q is None or q():
                ok, why = u.p_ready(so)
                if ok:
                    d["phase"], d["b0w"] = "p-fwd", ""
                    self._progress()
                    return
            else:
                why = "hop"
            d["b0w"] = why
            if spins == 0:
                self.st["b0w_waits"] += 1
                self._why("b0w_" + why)
            self.pump()
            ok, _why = self.head_clean(nested=False)
            if ok:
                # top-level rules: the P has not touched runner state yet (its hop recv is posted into fresh
                # buffers), so any clean head -- nestable or not -- runs here, and PROG does not charge it
                self._run_head()
                self.st["b0w"] += 1
                self._maybe_stats()
                spins = 0
                continue
            spins = self._backoff(spins)

    # ---- B0: before the lane-A hop-landing touch ---------------------------------------------------------------
    def b0(self, it):
        if self.nesting or self.lane.current_lane() != self.lane.LANE_A:
            return
        try:
            self._b0(it)
        except BaseException as e:
            self._fatal(e)
            raise

    def _b0(self, it):
        be = self.be
        q = getattr(it, "b2_landed_query", None) if it is not None else None
        if q is not None and not q():
            raise B2ProtocolError("lane-A hop touched before it landed (B0w must have waited; R-b)")
        self.pro_ev = be.record(be.event())
        self.pro_done = False
        self.prog.begin(be.now())

    # ---- B_L: layer boundaries of an armed lane-A eager prefill forward -----------------------------------------
    def arm(self, input_batch):
        if self.nesting or self.armed or self.hook is None:
            return False
        if self.lane.current_lane() != self.lane.LANE_A:
            return False
        if not getattr(input_batch, "has_prefill", False) or int(input_batch.num_tokens) < self.pace_min:
            return False
        if self.p_decoding <= 0:  # dsv41 B2: pure prefill keeps T2's look-ahead
            return False
        if self.be.capturing():
            return False
        self.armed = True
        self.q.clear()
        self.hook[0] = self.on_boundary
        self.st["armed"] += 1
        return True

    def disarm(self):
        if self.hook is not None:
            self.hook[0] = None
        self.armed = False
        self.q.clear()

    def on_boundary(self, layer):
        if not self.armed or self.nesting:
            return
        try:
            self._on_boundary(layer)
        except BaseException as e:
            self._fatal(e)
            raise

    def _on_boundary(self, layer):
        be = self.be
        self.q.append(be.record(be.event()))
        self.st["boundaries"] += 1
        self._progress()
        self.diag["phase"] = "boundary %d" % layer
        here = 0
        spins = 0
        saw_d = False
        self._nest_why = ""
        while True:
            while self.q and be.query(self.q[0]):
                self.q.popleft()
            self.prog.harvest()
            self.pump()
            saw_d = saw_d or bool(self.dq)
            if here < NEST_MAX and self._can_nest():
                self._nest("nest_layer")
                here += 1
                spins = 0
                continue
            if (self._nest_why == "quiesce" and here < NEST_MAX and self.head_clean(nested=True)[0]
                    and self.prog.allows(self.be.now())):
                # dsv41 B2 (B-2): a clean D waits for this Engram rank's outer layers to drain; the drain
                # needs local GPU progress only (a stall bounded by <= PACE_N + 1 layers, never a hang)
                if spins == 0:
                    self.st["quiesce_waits"] = self.st.get("quiesce_waits", 0) + 1
                spins = self._backoff(spins)
                continue
            if len(self.q) <= PACE_N:
                break
            if spins == 0:
                self.st["pace_waits"] += 1
            spins = self._backoff(spins)
        # one outcome per boundary (stats `nonnest=`): why this boundary nested nothing
        if saw_d:
            self.st["bnd_d"] += 1
        if not here:
            why = self._nest_why or "empty"
            b = self.st["bnd"]
            b[why] = b.get(why, 0) + 1
