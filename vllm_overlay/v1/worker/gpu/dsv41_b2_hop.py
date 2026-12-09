# SPDX-License-Identifier: Apache-2.0
# dsv41 B2
"""dsv41 B2: the PP hops of both B2 lanes on the copy engine, with no host-blocking cross-rank operation.

Port of the rules of GLM g142 (`b2_hop.py` in the GLM N5 tree) to DSV, where BOTH lanes move over T1's ce_hop
rings (lane A = prefill channel, lane B = decode channel, one CeHopTransport per lane and adjacent pair), so GLM's
NCCL machinery (LaneBHop, the shared-NCCL-stream rule, g151 pair communicators) has no counterpart here.

  R-a  No gloo metadata at run time.  The receiver derives what the sender ships from the broadcast SchedulerOutput:
       rows = hop_rows(so) = so.total_num_scheduled_tokens, keys / dtypes / trailing dims from its own landing ring
       (shaped like its persistent PP buffers, key order fixed at boot).  The sender ships exactly the real rows;
       padding rows of the receiver's persistent buffer stay local (stale, finite): the runner copies only the real
       rows under B2.  The slot header the sender's host writes at submit (n_tokens, key bytes, S_POSTED = seq) is
       checked by the receiver when it posts its take, so a disagreement raises instead of landing garbage.
  R-b  Every receive is pollable: take() records `landed` on the receive copy stream; the host query()s it (B0w,
       the nester's clean predicate) before the compute stream touches the data, so the compute stream's wait on it
       is a no-op.
  R-d  Declare, then post (shared-memory Board, one int64 row per rank, monotone, single writer):
         receiver  take(seq) is posted only once the sender announced its submit (board X_SENT[src] >= chan seq);
         sender    submit(seq) -- whose copy stream waits until the receiver's GPU freed the host slot -- only once
                   the receiver announced take(seq - nslots) (board X_TAKEN[dst] >= seq - nslots).
       Posts that are not ready wait in per-lane FIFOs of B2Gate and are retried at every poll (the nester polls at
       every top-level iteration, B0w spin and layer boundary).  So every device wait is on work its partner has
       already enqueued, and any set of context-wide syncs (lazy module load, Triton / DeepGEMM JIT, cudaFree,
       synchronize) on any ranks stalls, never deadlocks.  T1's M2 host wait is therefore not used under B2.
  Lane B carries FULL-graph static outputs: the payload is cloned on the compute stream at send time (as CD does)
  and its ready event is recorded right after the clone, so a submit deferred to a later poll still orders after
  exactly that clone and not after whatever the compute stream ran since.

Everything that touches torch.cuda goes through a backend object (TorchBackend in serving), so the CPU protocol
simulation can run this exact code against a simulated backend.
"""
import time
from collections import deque

from vllm.v1.worker.gpu import ce_hop as _ce
from vllm.v1.worker.gpu.dsv41_ce import S_POSTED, S_TAKEN, ConsumedSink

LANE_A, LANE_B = 0, 1
# dsv41 RPP (DSV41_REPLAY_B2): spare int64 words of a copy-engine slot header (ce_hop uses 0-5 and 8-23,
# dsv41_ce 6-7) for the decoder replay batch's agreement tag of a lane-A hop -- (rows of the step, kept rows,
# crc32 of the kept lengths), zeros for "no replay batch".  The lane has no metadata channel to carry it.
RPP_WORDS = (24, 25, 26)
RPP_KEEP = object()  # CeLane.send: leave the words alone
SCHEMA_VERSION = 1  # bind_lane_contracts' boot message


class B2ProtocolError(RuntimeError):
    """A B2 channel invariant was violated (fail-stop: continuing would desynchronise a hop)."""


def hop_rows(so):
    """Rows a PP hop carries for this micro-batch: a pure function of the broadcast SchedulerOutput."""
    return int(so.total_num_scheduled_tokens)


def _storage_ptr(t):
    """Base address of `t`'s storage (a host read, no device work); 0 for a storage without memory."""
    return int(t.untyped_storage().data_ptr())


def landing_schema(rx):
    """(key, dtype, trailing shape) of every key of a receive ring's landing, in landing order (R4a F02).  A landing
    tensor is [nlanding, max_tokens, *trailing] (ce_hop.make_landing, shaped like the receiver's persistent PP
    buffers)."""
    return [(k, str(t.dtype), tuple(int(d) for d in t.shape[2:])) for k, t in zip(rx.keys, rx.landing)]


def bind_lane_contracts(lanes, rank, world, send_obj, recv_obj, protected=()):
    """The lanes' wire contract, at boot on every rank once both lanes exist (worker_mixin._dsv41_b2_setup, post-KV;
    gloo, one message per adjacent pair, in the ring handshake's order: announce to rank - 1, then hear rank + 1).

      R4a F02  R-a has no per-step metadata, and the slot header only carries rows and bytes per key, so a same-key,
               same-byte payload of another dtype or trailing shape would land and be reinterpreted.  Each receiving
               rank announces its lanes' landing schemas (key, dtype, trailing shape); each sending lane keeps the next
               rank's and checks its first payload against it (CeLane._check_schema), before any copy is queued.
      R4a F04  a lane sends the outputs it does not clone (lane A: every key but pp_*) as they are, so they must not
               share storage with a buffer that is rewritten before the copy engine has read them: `protected` (this
               rank's receive landings and the runner's persistent PP buffers) is remembered by storage address and
               every such output is looked up there (CeLane.send; no copy, no device call)."""
    if rank > 0:
        send_obj({"b2_schema": SCHEMA_VERSION,
                  "lanes": {int(l.lane): landing_schema(l.rx) for l in lanes if l.rx is not None}}, rank - 1)
    if rank < world - 1:
        msg = recv_obj(rank + 1)
        if not isinstance(msg, dict) or msg.get("b2_schema") != SCHEMA_VERSION:
            raise B2ProtocolError("rank %d: unexpected lane schema announcement from rank %d: %r"
                                  % (rank, rank + 1, msg))
        for l in lanes:
            if l.tx is not None:
                l.set_peer_schema(msg["lanes"][int(l.lane)])
    for l in lanes:
        l.protect(protected)


class TorchBackend:
    """The only place the B2 worker code touches torch.cuda; every call is non-blocking for the host."""

    def __init__(self, device=None):
        import torch

        self.torch = torch
        self.device = device

    def event(self, timing=False):
        return self.torch.cuda.Event(enable_timing=timing)

    def record(self, ev, stream=None):
        if stream is None:
            ev.record()
        else:
            ev.record(stream)
        return ev

    def query(self, ev):
        return ev.query()

    def elapsed_ms(self, e0, e1):
        # callers query() e1 first: cudaEventElapsedTime on two completed events does not synchronise
        return e0.elapsed_time(e1)

    def current_stream(self):
        return self.torch.cuda.current_stream()

    def wait_event(self, ev, stream=None):
        (self.current_stream() if stream is None else stream).wait_event(ev)

    def now(self):
        return time.monotonic()

    def sleep(self, s):
        time.sleep(s)

    def capturing(self):
        return bool(self.torch.cuda.is_current_stream_capturing())


# --------------------------------------------------------------------------------------------------------------
# R-d: board + gate
# --------------------------------------------------------------------------------------------------------------

# board columns: what this rank has POSTED (per lane: sends by channel seq, takes by CE seq) + relay columns (SR-K)
A_SENT, A_TAKEN, B_SENT, B_TAKEN, RELAY_0, RELAY_1, RELAY_2 = range(7)
ATTACHED = 7  # a rank's own "mapped the board" flag: the creator unlinks the name once every rank set it
FIELD_NAMES = ("a_sent", "a_taken", "b_sent", "b_taken", "relay_0", "relay_1", "relay_2")
BOARD_FIELDS = 8
SENT = {LANE_A: A_SENT, LANE_B: B_SENT}
TAKEN = {LANE_A: A_TAKEN, LANE_B: B_TAKEN}


class Board:
    """One int64 row per rank in shared host memory; a row is written only by its own rank, every value is monotone,
    readers poll without locks (aligned 8-byte stores)."""

    def __init__(self, arr, shm=None, created=False):
        self.a = arr
        self.shm = shm
        self.created = created
        self.unlinked = False

    @classmethod
    def local(cls, world):
        import numpy as np

        return cls(np.zeros((int(world), BOARD_FIELDS), dtype=np.int64))

    @classmethod
    def attach(cls, key, world):
        """Create-or-attach the board named after `key` (unique per serving instance and identical on every worker,
        e.g. the decode MQ's shared-memory name).  The creator gets a zero-filled segment."""
        import numpy as np
        from multiprocessing import shared_memory

        name = "dsv41b2b_" + "".join(c for c in str(key) if c.isalnum())[-24:]
        size = int(world) * BOARD_FIELDS * 8
        created = False
        try:
            shm = shared_memory.SharedMemory(name=name, create=True, size=size)
            created = True
        except FileExistsError:
            shm = shared_memory.SharedMemory(name=name, create=False)
        arr = np.ndarray((int(world), BOARD_FIELDS), dtype=np.int64, buffer=shm.buf)
        return cls(arr, shm, created)

    def mark_attached(self, rank):
        self.a[rank, ATTACHED] = 1

    def unlink_when_attached(self):
        """Gate poller (no unit, never waits): the creator removes the segment's name as soon as every rank has
        mapped it, so a killed worker leaves nothing in /dev/shm (review B2-7; T1's rings do the same).  True once."""
        if not self.created or self.unlinked or self.shm is None or not bool((self.a[:, ATTACHED] == 1).all()):
            return False
        try:
            self.shm.unlink()
        except FileNotFoundError:
            pass
        self.unlinked = True
        return True

    def get(self, rank, field):
        return int(self.a[rank, field])

    def set(self, rank, field, value):
        self.a[rank, field] = int(value)

    def rows(self):
        return [[int(v) for v in row[:len(FIELD_NAMES)]] for row in self.a]

    def close(self):
        if self.shm is not None:
            try:
                self.shm.close()
                if self.created and not self.unlinked:
                    self.shm.unlink()
            except Exception:  # noqa: BLE001 - shutdown path
                pass
            self.shm = None


class B2Gate:
    """Deferred posting (R-d).  `defer(key, conds, need, fn)` queues `fn` (one post) until board[r][f] >= need for
    every (r, f) in conds; queues are FIFO per key (one key per lane and direction, so posts keep their order).
    `poll()` posts every ready head; every post site calls it first and every host wait loop calls it, so whenever
    this host posts anything it has already posted everything that was ready.  `pollers` are extra post rules run by
    poll() (the SR-K relay harvest)."""

    def __init__(self, board, rank, world):
        self.board, self.rank, self.world = board, int(rank), int(world)
        self.queues = {}
        self.pollers = []
        self.polling = False
        self.n_deferred = 0
        self.n_posted = 0
        self.t_post = time.monotonic()

    def sent(self, field, value):
        """This rank posted (field, value): announce it."""
        self.board.set(self.rank, field, value)

    def ready(self, conds, need):
        b = self.board
        return all(b.get(r, f) >= need for r, f in conds)

    def defer(self, key, conds, need, fn, tag="", pred=None):
        """Queue `fn` until every board condition holds and `pred()` (a local, host-only test) is true."""
        self.queues.setdefault(key, deque()).append(
            (tuple((int(r), int(f)) for r, f in conds), int(need), fn, tag, pred))
        self.n_deferred += 1
        self.poll()

    def poll(self):
        if self.polling:  # a post never polls (no re-entrance)
            return 0
        self.polling = True
        n = 0
        try:
            for q in list(self.queues.values()):
                while q and self.ready(q[0][0], q[0][1]) and (q[0][4] is None or q[0][4]()):
                    item = q.popleft()
                    item[2]()
                    n += 1
            for p in self.pollers:
                if p():
                    n += 1
        finally:
            self.polling = False
        if n:
            self.n_posted += n
            self.t_post = time.monotonic()
        return n

    def pending(self):
        """[(key, tag, need, [(rank, field, have)], queued)] of every queue head (diagnostics; host reads only)."""
        out = []
        for key, q in list(self.queues.items()):
            if q:
                conds, need, _fn, tag, _pred = q[0]
                out.append((key, tag, need, [(r, FIELD_NAMES[f], self.board.get(r, f)) for r, f in conds], len(q)))
        return out


# --------------------------------------------------------------------------------------------------------------
# one lane's copy-engine hop on one rank
# --------------------------------------------------------------------------------------------------------------

def submit_at(tx, seq, tensors, ready):
    """ce_hop.CeSenderGpu.submit with the payload-ready event given by the caller (recorded at send time on the
    compute stream) instead of one recorded now: a deferred submit then waits for exactly its own payload.  Body as
    ce_hop.py (kept verbatim there; T1's test pins that file)."""
    import torch

    tensors = [t.contiguous() for t in tensors]
    s = _ce.slot_of(seq, tx.nslots)
    n_tokens = int(tensors[0].shape[0]) if tensors else 0
    key_nbytes = [t.numel() * t.element_size() for t in tensors]
    offs, total, pieces = _ce.piece_plan(n_tokens, key_nbytes, tx.npieces)
    if total > tx.slot_bytes:
        raise _ce.HopError("seq %d payload %d B exceeds host slot %d B" % (seq, total, tx.slot_bytes))
    base = _ce.HEADER_BYTES + s * tx.slot_bytes
    u8 = tx.ring.u8
    tx.ring.hdr.tx_publish(s, seq, n_tokens, key_nbytes, time.time_ns())
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(tx.stream):
        tx.stream.wait_event(ready)
        tx.ops.wait_geq(tx.stream, tx.base_ptr + _ce.consumed_off(s), seq - tx.nslots)
        t0.record(tx.stream)
        for i, (k, b0, b1) in enumerate(pieces):
            src = tensors[k].view(torch.uint8).reshape(-1)[b0:b1]
            dst = u8[base + offs[k] + b0: base + offs[k] + b1]
            dst.copy_(src, non_blocking=True)
            tx.ops.write(tx.stream, tx.base_ptr + _ce.ready_off(s), seq * _ce.READY_STRIDE + i + 1)
        t1.record(tx.stream)
    tx.stats.add(seq, total, t0, t1, keep=tensors)
    tx.stats.harvest()


class CeLane:
    """Lane `lane`'s hop on one PP rank: `tx` to rank + 1 unless last, `rx` from rank - 1 unless first.

    send(so, tensors) / recv(so) are called in channel order (lane A: every P with tokens, lane B: every D), on every
    rank identically, so both ends count the same CE seqs.  Both only enqueue or defer; neither waits."""

    # dsv41 RPP: True on lane A under DSV41_REPLAY_B2 (set by the worker): the take reads the tag words.
    rpp_tag = False

    def __init__(self, lane, transport, rank, gate, be, clone="pp", log=None):
        """clone: "all" (lane B: FULL-graph static outputs), "pp" (lane A: only the pp_* extras, views of
        persistent buffers -- eager hidden_states / pre_mix are fresh allocations, as under T1 / D46)."""
        self.lane, self.t, self.rank, self.gate, self.be = int(lane), transport, int(rank), gate, be
        self.tx, self.rx = transport.tx, transport.rx
        self.peer_keys = getattr(transport, "peer_keys", None)
        if clone not in ("all", "pp"):
            raise ValueError("clone=%r" % (clone,))
        self.clone = clone
        self.log = log or (lambda *a: None)
        self.f_sent, self.f_taken = SENT[self.lane], TAKEN[self.lane]
        self.n_tx = self.n_rx = 0
        self.n_tx_deferred = self.n_rx_deferred = 0
        self.peer_schema = None  # R4a F02: [(dtype, trailing shape)] of the next rank's landing (bind_lane_contracts)
        self._schema_ok = False  # the first payload matched it (checked once per lane)
        self.protected = frozenset()  # R4a F04: storage addresses an uncloned output must not share

    def set_peer_schema(self, schema):
        """R4a F02: the next rank's landing schema [(key, dtype, trailing shape)], in its announced key order."""
        keys = [k for k, _, _ in schema]
        if self.peer_keys is not None and keys != list(self.peer_keys):
            raise B2ProtocolError("lane %d: the receiver's schema keys %r differ from its landing order %r"
                                  % (self.lane, keys, self.peer_keys))
        self.peer_schema = [(dtype, tuple(shape)) for _, dtype, shape in schema]
        self._schema_ok = False

    def protect(self, tensors):
        """R4a F04: remember the storages of `tensors` (landings, persistent buffers)."""
        self.protected = frozenset(self.protected | {p for p in map(_storage_ptr, tensors) if p})

    def _check_schema(self, tensors):
        """R4a F02: the payload against the receiver's landing schema, key by key (the key order is checked by send
        first).  Once per lane: a hop key's dtype and trailing shape are fixed by the model code."""
        bad = []
        for (k, v), (dtype, shape) in zip(tensors.items(), self.peer_schema):
            if not hasattr(v, "dtype"):
                continue  # a non-tensor entry: send refuses it
            if str(v.dtype) != dtype:
                bad.append("%s: dtype %s, the landing's %s" % (k, v.dtype, dtype))
            if tuple(int(d) for d in v.shape[1:]) != shape:
                bad.append("%s: trailing shape %s, the landing's %s" % (k, tuple(v.shape[1:]), shape))
        if len(tensors) != len(self.peer_schema):
            bad.append("%d keys, the landing's %d" % (len(tensors), len(self.peer_schema)))
        if bad:
            raise B2ProtocolError("lane %d: the payload does not fit the receiver's landing (R4a F02): %s"
                                  % (self.lane, "; ".join(bad)))
        self._schema_ok = True

    # ---- sender -------------------------------------------------------------------------------------------
    def send(self, so, tensors, rpp_tag=RPP_KEEP):
        """Ship the real rows of `tensors` (dict, the runner's output order) for micro-batch `so`.

        dsv41 RPP: `rpp_tag` (None or the replay batch's agreement tag) goes into the slot header's spare
        words, published like the header itself: after tx_publish, before the slot is declared posted."""
        import torch

        if self.tx is None:
            raise B2ProtocolError("lane %d: send on the last PP rank" % self.lane)
        # Tensors travel by position and the receiver can only compare byte sizes.
        if self.peer_keys is not None and list(tensors) != self.peer_keys:
            raise B2ProtocolError("lane %d: hop keys %r differ from the receiver's landing order %r"
                                  % (self.lane, list(tensors), self.peer_keys))
        if self.peer_schema is not None and not self._schema_ok:  # R4a F02: once per lane, before any copy
            self._check_schema(tensors)
        if self.protected and self.clone != "all":  # R4a F04: the outputs this lane sends without a copy
            for k, v in tensors.items():
                if not k.startswith("pp_") and isinstance(v, torch.Tensor) and _storage_ptr(v) in self.protected:
                    raise B2ProtocolError(
                        "lane %d: output %r shares storage with a receive landing or a persistent PP buffer, which "
                        "is rewritten before the copy engine reads it (R4a F04): the model must return fresh "
                        "storage for it (or name it pp_* to have it cloned)" % (self.lane, k))
        rows = hop_rows(so)
        cs = int(so.b2_chan_seq)
        payload = []
        for k, v in tensors.items():
            if not isinstance(v, torch.Tensor):
                raise B2ProtocolError("lane %d: non-tensor PP entry %r under B2 (R-a has no metadata channel)"
                                      % (self.lane, k))
            x = v[:rows]
            # contiguous here, before `ready` is recorded: submit_at's own .contiguous() runs later, possibly deferred,
            # and its copy would not be covered by `ready` (a no-op for DSV4.1's row slices)
            payload.append(x.clone().contiguous() if (self.clone == "all" or k.startswith("pp_")) else x.contiguous())
        ready = self.be.record(self.be.event())  # compute stream, after the forward and the clones
        seq = self.t.next_tx_seq()
        tx, gate = self.tx, self.gate

        def _post():
            submit_at(tx, seq, payload, ready)
            if rpp_tag is not RPP_KEEP:  # dsv41 RPP
                for word, value in zip(RPP_WORDS, rpp_tag or (0, 0, 0)):
                    tx.ring.hdr.slot_set(_ce.slot_of(seq, tx.nslots), word, int(value))
            tx.ring.hdr.slot_set(_ce.slot_of(seq, tx.nslots), S_POSTED, seq)  # M1: posted ...
            if gate is not None:
                gate.sent(self.f_sent, cs)  # ... then announced (the receiver's take waits for it)

        self.n_tx += 1
        if gate is None:
            _post()
            return
        need = seq - int(tx.nslots)
        if not gate.ready([(self.rank + 1, self.f_taken)], need):
            self.n_tx_deferred += 1
        gate.defer((self.lane, "tx"), [(self.rank + 1, self.f_taken)], need, _post,
                   "lane %d send ch%d ce%d" % (self.lane, cs, seq))

    def seed_taken(self):
        """At gate bind: announce the CE seqs this rank already took on the plain T1 path (pre-serving warmup hops
        share the transport's counters), so the upstream sender's R-d check (taken >= seq - nslots) starts there."""
        if self.rx is not None and self.gate is not None and int(self.t.rx_seq) > 0:
            self.gate.sent(self.f_taken, int(self.t.rx_seq))

    def step_begin(self):
        """Event queries only: drop payload refs whose D2H passed."""
        if self.tx is not None:
            self.tx.stats.harvest()
        if self.rx is not None:
            self.rx.stats.harvest()

    # ---- receiver -----------------------------------------------------------------------------------------
    def metas(self, so):
        """(key, TensorMetadata) in landing order for the real rows of `so` (R-a)."""
        from vllm.distributed.parallel_state import TensorMetadata

        rows = hop_rows(so)
        rx = self.rx
        return [(k, TensorMetadata(land.device, land.dtype, (rows,) + tuple(land.shape[2:])))
                for k, land in zip(rx.keys, rx.landing)]

    def recv(self, so):
        """Post (or defer) the take of `so`'s hop.  Returns a RecvBox: `tensors` (filled at post time), `query()`
        (landed, host only), `handle()` (the CeRecvHandleGpu once posted) and `sink` (landing release)."""
        if self.rx is None:
            raise B2ProtocolError("lane %d: recv on the first PP rank" % self.lane)
        cs = int(so.b2_chan_seq)
        seq = self.t.next_rx_seq()
        metas = self.metas(so)
        rx, gate = self.rx, self.gate
        box = RecvBox(rx, seq, metas)

        def _post():
            s = _ce.slot_of(seq, rx.nslots)
            hdr = rx.ring.hdr
            n_tokens, key_nbytes, _ = hdr.rx_read_meta(s)
            want = [int(_nbytes(m.size, land)) for (_, m), land in zip(metas, rx.landing)]
            if (hdr.slot_get(s, S_POSTED) != seq or hdr.slot_get(s, _ce.S_HEAD_SEQ) != seq
                    or n_tokens != (int(metas[0][1].size[0]) if metas else 0) or list(key_nbytes) != want):
                raise B2ProtocolError(
                    "lane %d: slot %d header (posted %d, head %d, %d tokens, %r B) does not describe CE seq %d "
                    "(%d rows, %r B): sender and receiver disagree on this hop" % (
                        self.lane, s, hdr.slot_get(s, S_POSTED), hdr.slot_get(s, _ce.S_HEAD_SEQ), n_tokens,
                        list(key_nbytes), seq, hop_rows(so), want))
            if self.rpp_tag:  # dsv41 RPP: before S_TAKEN lets the sender reuse the slot
                tag = tuple(int(hdr.slot_get(s, word)) for word in RPP_WORDS)
                box.rpp_tag = tag if tag[0] else None  # word 0 = rows of the step, never 0 with a replay batch
            views, handle = rx.take(seq, metas)
            hdr.slot_set(s, S_TAKEN, seq)
            box.post(views, handle)
            if gate is not None:
                gate.sent(self.f_taken, seq)

        # the take reuses landing slot (seq - 1) % nlanding: post it only once the runner released that slot's
        # previous occupant (its D46 consumed event exists), else take() would have nothing to order after
        prev = seq - int(rx.nlanding)

        def _landing_free():
            return prev <= 0 or prev in rx._consumed

        self.n_rx += 1
        if gate is None:
            if not _landing_free():
                raise B2ProtocolError("lane %d: take of CE seq %d before seq %d released its landing slot"
                                      % (self.lane, seq, prev))
            _post()
            return box
        if not (gate.ready([(self.rank - 1, self.f_sent)], cs) and _landing_free()):
            self.n_rx_deferred += 1
        gate.defer((self.lane, "rx"), [(self.rank - 1, self.f_sent)], cs, _post,
                   "lane %d take ch%d ce%d" % (self.lane, cs, seq), pred=_landing_free)
        return box

    def state(self):
        return ("lane %d tx=%d (deferred %d, seq %d) rx=%d (deferred %d, seq %d)"
                % (self.lane, self.n_tx, self.n_tx_deferred, self.t.tx_seq, self.n_rx, self.n_rx_deferred,
                   self.t.rx_seq))


def _nbytes(size, like):
    n = like.element_size()
    for d in size:
        n *= int(d)
    return n


class RecvBox:
    """A lane receive whose take may still be deferred (R-d).  `tensors` is filled in place when it is posted."""

    __slots__ = ("rx", "seq", "metas", "tensors", "_handle", "sink", "rpp_tag")

    def __init__(self, rx, seq, metas):
        self.rx, self.seq, self.metas = rx, seq, metas
        self.tensors = {}
        self._handle = None
        self.rpp_tag = None  # dsv41 RPP: the sender's replay-batch tag of a lane-A hop (DSV41_REPLAY_B2)
        self.sink = ConsumedSink(rx, seq)

    def post(self, views, handle):
        self.tensors.update({k: v for (k, _), v in zip(self.metas, views)})
        self._handle = handle

    def posted(self):
        return self._handle is not None

    def query(self):
        """Landed (host poll of the landing event); False while the take is still deferred."""
        return self._handle is not None and self._handle.landed.query()

    def handle(self):
        if self._handle is None:
            raise B2ProtocolError("CE seq %d touched before its take was posted (R-d)" % self.seq)
        return self._handle

