# SPDX-License-Identifier: Apache-2.0
# dsv41 T1
"""dsv41 T1: prefill-sized PP hops through the copy engines (GLM g90q v2, ce_hop.py verbatim).

ce_hop moves one hop as D2H pieces into a pinned /dev/shm ring slot and H2D pieces into a device landing slot,
ordered on the GPUs by int32 flags (cuStreamWaitValue32 / cuStreamWriteValue32) and CUDA events; no host thread
is in the data path.  This module is everything DSV adds around it:

* Rule R-d for the copy engine, "every device wait is on work both sides have already posted", as ONE mechanism:
    sender    [M2] host-wait until the receiver has posted take(seq - nslots) (slot word S_TAKEN),
              submit(seq), [M1] S_POSTED = seq, then the gloo metadata carrying the wire seq (post, then declare);
    receiver  blocking gloo metadata, wire seq == own CE count, slot header == this step, take(seq), S_TAKEN = seq.
  M1's header check is only sound together with M2 (without M2 the sender may republish the slot header while the
  receiver reads it), so neither half has a switch.  The receiver is never host-gated.
* The landing-slot release is the runner's existing D46 consumed-event hook, fed through ConsumedSink.
* Payload refs are released once per step (ce_hop alone releases them only at the next submit).
* close(): error word (the peer's M2 poll aborts), a poison relative to this side's own seqs (ce_hop's absolute
  POISON stops releasing READY waiters once seq * 64 passes 2^30), a bounded drain of the two copy streams, then
  ce_hop's own close (POISON, cudaHostUnregister, munmap).

dsv41 v2: PP hops always use copy engines with fixed GPU-driven CeConfig defaults
as constants, including two landing slots per receiving rank.
"""
import collections
import struct

from vllm.v1.worker.gpu import ce_hop as _ce

S_TAKEN, S_POSTED = 6, 7  # spare per-slot int64 header words (ce_hop uses S_* = 0..5 and the keys from 8)
WIRE_KEY = "dsv41_ce_seq"  # non-tensor entry appended to a CE step's gloo metadata
CE_HOP_LANDING = 2  # original DSV41_CE_HOP_LANDING
LOG_EVERY = 500  # CE steps between the per-rank counter lines
DRAIN_S = 10.0  # close(): bound on the copy-stream drain after poisoning
_TM_FIELDS = ("device", "dtype", "size")  # parallel_state.TensorMetadata


class _NullSpans:
    """Stands in for D45's span recorder; the timing diagnostics (X03) are not ported."""

    __slots__ = ()

    def cpu_begin(self):
        return None

    def cpu_end(self, label, t0):
        pass

    def count(self, label, value):
        pass


NULL_SPANS = _NullSpans()


def make_config(min_tokens):
    """The CeConfig of the v2 GPU-driven mode (ce_hop's from_env reads GLM's names): production's values; the
    landing slots per receiving rank are fixed at two."""
    return _ce.CeConfig(
        nslots=3,  # <= _ce.MAX_SLOTS
        landing=CE_HOP_LANDING,
        # key 0 is cut into `pieces`, every other key is one piece: all of a step's READY values must stay
        # below the next step's (seq * READY_STRIDE + i + 1, i < READY_STRIDE)
        npieces=4,  # <= _ce.READY_STRIDE - _ce.MAX_KEYS + 1
        min_tokens=int(min_tokens),
        timeout_s=600.0,
        poll_s=50 * 1e-6,  # the old DSV41_CE_HOP_POLL_US default, the same double as before (50e-6 differs by 1 ulp)
        directory="/dev/shm",
        log_first=5,
        log_every=1000,
        mode="gpu",
    )


def _is_tensor_meta(v):
    return isinstance(v, tuple) and getattr(v, "_fields", None) == _TM_FIELDS


def _nbytes(size, like):
    n = like.element_size()
    for d in size:
        n *= int(d)
    return n


class ConsumedSink:
    """Stands in for D46's deque in the runner's consumed-event hook (model_runner.py: the event recorded on the
    compute stream right after the received tensors were copied out): it becomes the landing release of `seq`."""

    __slots__ = ("rx", "seq", "done")

    def __init__(self, rx, seq):
        self.rx, self.seq, self.done = rx, seq, False

    def append(self, ev):
        if self.done:
            raise _ce.HopError("dsv41 T1: landing slot of CE seq %d released twice" % self.seq)
        self.rx._consumed[self.seq] = ev
        self.done = True


class Dsv41Ce:
    """One PP rank's CE hop: `tx` to rank + 1 unless last, `rx` from rank - 1 unless first (transport =
    ce_hop.CeHopTransport, built post-KV by Worker._dsv41_ce_setup). Main thread only."""

    def __init__(self, transport, pp_rank, cfg, log, split):
        self.t, self.rank, self.cfg, self.log, self.split = transport, pp_rank, cfg, log, split
        self.tx, self.rx = transport.tx, transport.rx
        # (seq, slot, gloo handle) of sent metadata, waited once the receiver took seq; <= nslots + 1 by M2
        self.meta_q = collections.deque()
        self.tx_steps = self.rx_steps = self.tx_waits = self.probe_hits = 0
        self.tx_wait_s = 0.0
        self._seen = {"tx": (0, 0.0), "rx": (0, 0.0)}
        self._next_log = 1
        self.closed = False

    def describe(self):
        tx = "-> %d (%d slots x %.1f MiB)" % (self.rank + 1, self.tx.nslots, self.tx.slot_bytes / 2**20) \
            if self.tx is not None else "none"
        rx = "<- %d (landing %d x %.1f MiB)" % (self.rank - 1, self.rx.nlanding, self.rx.slot_bytes / 2**20) \
            if self.rx is not None else "none"
        return "tx %s, rx %s; %s; M1+M2 on" % (tx, rx, self.cfg.describe())

    def line(self, why):
        return ("dsv41 T1 rank=%d %s ce tx=%d rx=%d tx_waits=%d tx_wait_ms=%.1f meta_q=%d probe_hits=%d d2h[%s] "
                "h2d[%s]" % (self.rank, why, self.tx_steps, self.rx_steps, self.tx_waits, self.tx_wait_s * 1e3,
                             len(self.meta_q), self.probe_hits,
                             self.tx.stats.line() if self.tx is not None else "-",
                             self.rx.stats.line() if self.rx is not None else "-"))

    # ---- per step -----------------------------------------------------------------------------------------
    def send(self, pp, send_tensors, spans=NULL_SPANS):
        """At the old isend site (main thread, compute stream current): M2 wait, submit, S_POSTED, metadata."""
        tx = self.tx
        if tx is None:
            raise _ce.HopError("dsv41 T1: CE send on the last PP rank")
        meta, tensors = self.split(send_tensors)
        seq = self.t.next_tx_seq()
        s = _ce.slot_of(seq, tx.nslots)
        hdr = tx.ring.hdr
        need = seq - tx.nslots
        if hdr.slot_get(s, S_TAKEN) < need:  # M2: the receiver has not posted take(seq - nslots) yet
            t0 = spans.cpu_begin()
            self.tx_wait_s += _ce.wait_until(lambda: hdr.slot_get(s, S_TAKEN) >= need, self.cfg.timeout_s,
                                             self.cfg.poll_s, "rank %d take of CE seq %d" % (self.rank + 1, need),
                                             hdr)
            spans.cpu_end("ce_tx_wait", t0)
            self.tx_waits += 1
        tx.submit(seq, tensors)  # tx_publish + copy-stream enqueue; holds the payload refs until its D2H passed
        hdr.slot_set(s, S_POSTED, seq)  # M1: posted ...
        h = pp.isend_object(meta + [(WIRE_KEY, seq)], dst=pp.rank_in_group + 1)  # ... then declared
        self.meta_q.append((seq, s, h))
        self.tx_steps += 1

    def recv(self, meta):
        """After the blocking gloo metadata recv: checks, take(), S_TAKEN. Returns (tensors, handle, sink)."""
        rx = self.rx
        if rx is None:
            raise _ce.HopError("dsv41 T1: CE recv on the first PP rank")
        wire = [v for k, v in meta if k == WIRE_KEY]
        seq = self.t.next_rx_seq()
        if wire != [seq]:
            raise _ce.HopError("dsv41 T1: CE step desync on rank %d: wire seq %r, own count %d (both sides must "
                               "take the copy-engine path on the same steps)" % (self.rank, wire, seq))
        entries = [(k, v) for k, v in meta if k != WIRE_KEY]
        tmeta = [(k, v) for k, v in entries if _is_tensor_meta(v)]
        if [k for k, _ in tmeta] != rx.keys:
            raise _ce.HopError("dsv41 T1: CE keys %r != landing keys %r" % ([k for k, _ in tmeta], rx.keys))
        s = _ce.slot_of(seq, rx.nslots)
        hdr = rx.ring.hdr
        n_tokens, key_nbytes, _ = hdr.rx_read_meta(s)
        want_tokens = int(tmeta[0][1].size[0]) if tmeta else 0
        want_bytes = [_nbytes(m.size, land) for (_, m), land in zip(tmeta, rx.landing)]
        posted, head = hdr.slot_get(s, S_POSTED), hdr.slot_get(s, _ce.S_HEAD_SEQ)
        if posted != seq or head != seq or n_tokens != want_tokens or key_nbytes != want_bytes:
            raise _ce.HopError("dsv41 T1: slot %d header (posted %d, head %d, %d tokens, %r B) does not describe "
                               "CE seq %d (%d tokens, %r B)" % (s, posted, head, n_tokens, key_nbytes, seq,
                                                                want_tokens, want_bytes))
        views, handle = rx.take(seq, tmeta)  # rx-stream enqueue, no host wait
        hdr.slot_set(s, S_TAKEN, seq)  # M2 partner: take(seq) is posted
        self.rx_steps += 1
        it = iter(views)
        tensors = {k: (next(it) if _is_tensor_meta(v) else v) for k, v in entries}  # keeps non-tensor entries
        return tensors, handle, ConsumedSink(rx, seq)

    def step_begin(self, spans=NULL_SPANS):
        """Top of every execute_model; event queries only, never a host wait on the GPU."""
        if self.tx is not None:
            self.tx.stats.harvest()  # drops the payload refs whose D2H passed
            q, hdr = self.meta_q, self.tx.ring.hdr
            while q and hdr.slot_get(q[0][1], S_TAKEN) >= q[0][0]:
                q.popleft()[2].wait()  # the receiver already has this metadata: instant
            self._gauge(spans, "ce_d2h_ms", "tx", self.tx.stats)
        if self.rx is not None:
            self.rx.stats.harvest()
            self._gauge(spans, "ce_h2d_ms", "rx", self.rx.stats)
        n = self.tx_steps + self.rx_steps
        if n >= self._next_log:
            self.log(self.line("step"))
            self._next_log = n + LOG_EVERY

    def _gauge(self, spans, label, side, stats):
        n0, ms0 = self._seen[side]
        if stats.n > n0:
            spans.count(label, (stats.copy_ms - ms0) / (stats.n - n0))
            self._seen[side] = (stats.n, stats.copy_ms)

    # ---- shutdown -----------------------------------------------------------------------------------------
    def _poison(self, ring):
        """Release this side's own parked copy stream, relative to its own seqs (host stores, never a kernel)."""
        if self.tx is not None and self.tx.ring is ring:  # tx waits CONSUMED[s] >= seq - nslots, seq <= tx_seq
            for s in range(self.tx.nslots):
                struct.pack_into("<I", ring.mm, _ce.consumed_off(s), self.t.tx_seq & 0xFFFFFFFF)
        if self.rx is not None and self.rx.ring is ring:  # rx waits READY[s] >= seq * 64 + i + 1, seq <= rx_seq
            v = ((self.t.rx_seq + 1) * _ce.READY_STRIDE) & 0xFFFFFFFF
            for s in range(self.rx.nslots):
                struct.pack_into("<I", ring.mm, _ce.ready_off(s), v)

    def _drain(self):
        import torch

        for half in (self.tx, self.rx):
            if half is None:
                continue
            ev = torch.cuda.Event()
            ev.record(half.stream)
            try:
                _ce.wait_until(ev.query, DRAIN_S, 1e-3, "copy stream drain at close")
            except _ce.HopTimeout:
                self.log("dsv41 T1 rank=%d: a copy stream did not drain in %.0f s at close" % (self.rank, DRAIN_S))

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.log(self.line("close"))
        for ring in list(getattr(self.t, "_rings", ())):
            try:
                ring.hdr.set(_ce.G_ERROR, 1)  # the peer's M2 poll raises HopAborted instead of timing out
                self._poison(ring)
            except Exception as exc:  # pragma: no cover - best effort at shutdown
                self.log("dsv41 T1 rank=%d: poison failed: %r" % (self.rank, exc))
        self._drain()  # no DMA into pages that are about to be unregistered
        self.t.close()
