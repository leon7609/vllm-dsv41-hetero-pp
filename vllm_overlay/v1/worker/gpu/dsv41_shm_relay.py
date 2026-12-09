# SPDX-License-Identifier: Apache-2.0
# dsv41 SR
"""dsv41 SR: the PP sampled-token relay through a host shared-memory ring, ordered on the GPUs by CUDA stream
memory operations.  Design, deadlock argument, sizing and window gates: docs/ARCHITECTURE.md

dsv41 v2: no switch.  The relay is SR-K (the keyed ring, section "dsv41 SRK" below), which PPHandler builds
whenever PP >= 2; the positional ring of the sections up to it (entries by sequence number, consumed at step T + pp)
had no caller under B2 and is deleted (RelayProducer keeps its constructor and state for KeyedProducer).  Its
description is kept below because SR-K reuses its layout, flags, rule R-d and failure policy.

WHY
  PPHandler.receive posts three NCCL broadcasts (root = last rank) on every non-last rank right after each forward
  that produces a sample.  The NCCL kernels stay resident, spinning, until the last rank samples that micro-batch, and
  every forward that runs beside one is +42-50 % slower under mixed load (decode forwards +21-23 % at C4).  RL
  (post d steps later) helped at d=2 (c6 aggregate +13 %, mix TTFT -11 %) but leaves the kernels resident half the
  time and has NCCL init / credit hazards (rl4 deadlocked on the relay group's lazy init; RL2).  This transport has
  no NCCL kernel and no NCCL communicator at all.

PORTED FROM GLM g147 (b2_relay.py), WITH TWO DEPARTURES
  Kept: one ring filled by the last rank in production order, one acknowledgement word per consumer, a consumer acks
  an entry once its copy out of the ring is done (never at apply), slot reuse only after every consumer acked.
  (1) Keys: DSV has no B2, so entries are positional (sequence numbers in receive / broadcast order, the same rule
      that matched NCCL ops) instead of keyed by micro-batch id; step T's entry is consumed at step T + pp as before.
  (2) No host thread and no host wait.  g147 publishes from a Python daemon thread and consumers harvest on the host.
      Both are wrong for DSV: (a) a Python publisher needs the GIL to make progress, the hazard that hung T1 v1
      (ce_hop.py v2 header: a main thread blocked in a device-wide sync while holding the GIL waits for a relay that
      waits for the GIL); (b) a host wait at the consume point on PP0 undoes D49 (moving PP0's
      host block from update_pp_decode_requests to the Engram sync cut g_tok2fwd 2.59 -> 1.53 ms at C1).  So this
      is T1 v2's mechanism (cuStreamWaitValue32 / cuStreamWriteValue32 on a cudaHostRegister'ed /dev/shm mapping,
      ce_hop.StreamMemOps / ce_hop._SharedRing reused as they are) applied to the relay:

  producer, last rank (`sampled` from PPHandler.broadcast, `draft` from broadcast_draft), on the MAIN stream:
        entry s, slot k = s % RING:  [s >= RING] wait ACK[c] >= s - RING + 1 for every consumer c (the slot's
        previous occupant was copied out) -> D2H sampled [n, L] int64, num_sampled [n] int32, num_rejected [n] int32
        -> (after propose) D2H draft [n, L - 1] int64 -> write META[k] -> write SEQ[k] = s + 1 (the publication;
        WriteValue32's default system-wide fence orders it after the copies).  Main-stream order also guarantees
        every source is read before any later main-stream write: propose() returns a view of the drafter's
        persistent draft_tokens buffer, which the next step's propose overwrites.
  consumer, ranks 0 .. pp-2 (`take` from get_prev_sampled_outputs), on the main stream exactly where the NCCL path
        waited on its event:  wait SEQ[k] >= s + 1 -> ONE H2D of the slot's n-row prefix into a fresh device buffer
        -> write ACK[c] = s + 1.  `receive` (end of step T) issues nothing at all.  A slot whose rows were all freed
        is released unread (`skip`: the ACK write only).

  The GPU front end parks on a wait; no SM is occupied, no kernel is resident beside the forwards.

RULE R-d (T1's): every device wait is on work its peer has already posted.  Consumer gates wait for the last rank's
  publication of an older step, which the last rank posts without this rank's host doing anything more (same
  structure as the NCCL receive).  Producer ring-space waits are on acks the consumers posted: checked on the host
  against POSTED[c] (consumer host stores at ack enqueue) before the waits are enqueued; at RING >= the bound in
  the v2 design the check never waits (counted, warned once, SRError after a timeout).  This host check
  belonged to the positional producer and went with it in v2; SR-K's producer never waits for ring space.

FAILURE POLICY: setup is collective over the PP gloo group and raises on every rank if any rank failed; a consumer
  checks the producer's fingerprint of each entry it can see published (num_reqs + request ids, crc32) and raises on
  a mismatch (positional desync); any SRError sets the shared error word, which every rank checks at its next relay
  call; close() poisons every flag relative to this side's own sequence numbers (releases any parked GPU waiter),
  drains the main stream (bounded) and unmaps.

Configuration (dsv41 v2):
  SHM_RELAY_RING = 128              ring slots; >= 2 * pp_size is checked when the ring is built
  DIR = /dev/shm                    where the ring file is created (unlinked once every rank mapped it)
  LOG_EVERY = 20000                 entries between counter lines
Always on (no names): the fingerprint check of every entry at its take (the ``verify=True`` of the boot line), and a
host copy of every harvested entry for the Engram decode mirror (``_k_host``, taken before the ack).
"""
import atexit
import collections
import logging
import os
import secrets
import time
import zlib

import numpy as np  # dsv41 DEC: host copies of the harvested entries


logger = logging.getLogger("vllm.v1.worker.gpu.dsv41_shm_relay")

SHM_RELAY_RING = 128  # original DSV41_SHM_RELAY_RING
DIR = "/dev/shm"
LOG_EVERY = 20000
DRAIN_S = 10.0  # close(): bound on the main-stream drain

MAGIC = 0x3152534431345644  # "DV41DSR1"
VERSION = 1
G_MAGIC, G_VERSION, G_RING, G_ROWS, G_L, G_NCONS, G_NONCE, G_ERROR, G_READY = range(9)
FLAGS_OFF = 128  # byte offset of the int32 flag arrays (int64 globals before it)
ALIGN = 256  # payload part offsets: device views keep the 256-B alignment of separate allocations
M32 = 0xFFFFFFFF
POISON_GAP = 1 << 29  # close(): flags this far ahead of the side's own sequence release every waiter


class SRError(RuntimeError):
    """A relay invariant failed (fail-stop)."""


def _align(n, a):
    return (int(n) + a - 1) // a * a


def geq(a, b):
    """Cyclic int32 compare, as CU_STREAM_WAIT_VALUE_GEQ: (int32)(a - b) >= 0."""
    return ((int(a) - int(b)) & M32) < 0x80000000


def fingerprint(input_batch):
    """Entry identity both ends derive from their own InputBatch of the same step: num_reqs and the request ids in
    batch order (both come from the broadcast SchedulerOutput)."""
    ids = getattr(input_batch, "req_ids", None) or ()
    return zlib.crc32(("%d\x1e%s" % (int(input_batch.num_reqs), "\x1f".join(ids))).encode()) & M32


class Geometry:
    """Layout of the ring, identical on every rank.  Header page(s): int64 globals, then int32 SEQ[ring], META[ring],
    ACK[ncons], POSTED[ncons], TEST[ncons + 1], and MBLO, MBHI, INFO (lane << 16 | rows) per slot.
    Slot k: one entry, with n-dependent offsets so the consumer lands all parts with one copy: sampled at 0,
    combined (num_sampled then num_rejected) at off_c(n), draft at off_d(n), end(n) bytes in all."""

    def __init__(self, rows, L, ncons, ring=None):
        self.rows, self.L, self.ncons = int(rows), int(L), int(ncons)
        self.ring = int(SHM_RELAY_RING if ring is None else ring)
        if not 1 <= self.rows <= 0xFFFF or self.L < 1 or self.ncons < 1 or self.ring < 2:
            raise SRError("[SR] bad relay geometry %r" % (self.key(),))
        self.seq_off = FLAGS_OFF
        self.meta_off = self.seq_off + 4 * self.ring
        self.ack_off = _align(self.meta_off + 4 * self.ring, 64)
        self.posted_off = _align(self.ack_off + 4 * self.ncons, 64)
        self.test_off = _align(self.posted_off + 4 * self.ncons, 64)
        hdr_end = self.test_off + 4 * (self.ncons + 1)
        self.mblo_off = _align(hdr_end, 64)  # dsv41 SRK
        self.mbhi_off = self.mblo_off + 4 * self.ring
        self.info_off = self.mbhi_off + 4 * self.ring
        self.hdr_bytes = _align(self.info_off + 4 * self.ring, 4096)
        self.slot_bytes = _align(self.end(self.rows), ALIGN)
        self.total_bytes = self.hdr_bytes + self.ring * self.slot_bytes

    def key(self):
        return (self.ring, self.rows, self.L, self.ncons, "keyed")

    def off_c(self, n):
        return _align(n * self.L * 8, ALIGN)

    def off_d(self, n):
        return self.off_c(n) + _align(8 * n, ALIGN)

    def end(self, n):
        return self.off_d(n) + n * (self.L - 1) * 8 if self.L > 1 else self.off_c(n) + 8 * n

    def slot(self, k):
        return self.hdr_bytes + k * self.slot_bytes


class Flags:
    """Host view of the header (plain aligned 4- / 8-byte loads and stores)."""

    def __init__(self, mm, g):
        self.g = g
        self.q = memoryview(mm)[:FLAGS_OFF].cast("q")
        self.i = memoryview(mm)[:g.hdr_bytes].cast("i")

    def get32(self, off):
        return self.i[off // 4] & M32

    def set32(self, off, v):
        v &= M32
        self.i[off // 4] = v - (1 << 32) if v >= 0x80000000 else v

    def init_creator(self, nonce):
        g = self.g
        for j in range(g.hdr_bytes // 4):
            self.i[j] = 0
        self.q[G_VERSION], self.q[G_RING], self.q[G_ROWS], self.q[G_L] = VERSION, g.ring, g.rows, g.L
        self.q[G_NCONS], self.q[G_NONCE] = g.ncons, nonce
        self.q[G_MAGIC] = MAGIC
        self.q[G_READY] = 1  # last: an opener checks it after magic / nonce

    def validate(self, nonce):
        g = self.g
        if self.q[G_MAGIC] != MAGIC or self.q[G_VERSION] != VERSION:
            raise SRError("[SR] ring magic / version mismatch")
        if self.q[G_NONCE] != nonce:
            raise SRError("[SR] ring nonce mismatch (stale segment?)")
        got = (self.q[G_RING], self.q[G_ROWS], self.q[G_L], self.q[G_NCONS])
        if got != (g.ring, g.rows, g.L, g.ncons):
            raise SRError("[SR] ring geometry %r != this rank's %r" % (got, (g.ring, g.rows, g.L, g.ncons)))
        if self.q[G_READY] != 1:
            raise SRError("[SR] ring header not ready")

    def release(self):
        self.q.release()
        self.i.release()


class CudaBackend:
    """The only CUDA-facing part: T1's ce_hop._SharedRing (shm file, mmap, cudaHostRegister, is_pinned check) and
    StreamMemOps (cuStreamWaitValue32 / cuStreamWriteValue32 through ctypes; probed on CMP 170HX and PRO 6000)."""

    def __init__(self, device):
        import torch

        from vllm.v1.worker.gpu import ce_hop as _ce

        self.torch, self._ce, self.device = torch, _ce, device
        self.ops = _ce.StreamMemOps.get()

    def map(self, path, nbytes, create):
        return self._ce._SharedRing(path, nbytes, create)

    def selftest(self, ring, off, stream):
        """T1's probe on a side stream, then the same round trip on the stream the relay will use (the main stream,
        usually the legacy default stream) against this rank's TEST word of the ring."""
        t = self.torch
        word = ring.u8[off:off + 4].view(t.int32)
        self.ops.selftest(self.device, word)
        ptr = ring.u8.data_ptr() + off
        self.ops.write(stream, ptr, 9)
        self.ops.wait_geq(stream, ptr, 9)
        ev = t.cuda.Event()
        ev.record(stream)
        t0 = time.monotonic()
        while not ev.query():
            if time.monotonic() - t0 > 10.0:
                raise SRError("[SR] main-stream memop round trip did not complete in 10 s")
            time.sleep(1e-3)
        if int(word[0]) != 9:
            raise SRError("[SR] main-stream memop round trip read back %d" % int(word[0]))
        word[0] = 0

    def wait_geq(self, stream, ring, off, value):
        self.ops.wait_geq(stream, ring.u8.data_ptr() + off, value)

    def write(self, stream, ring, off, value):
        self.ops.write(stream, ring.u8.data_ptr() + off, value)

    def d2h(self, stream, ring, off, src):
        t = self.torch
        with t.cuda.stream(stream):
            flat = src.contiguous().view(-1).view(t.uint8)
            ring.u8[off:off + flat.numel()].copy_(flat, non_blocking=True)

    def h2d(self, stream, ring, off, nbytes):
        t = self.torch
        with t.cuda.stream(stream):
            buf = t.empty(nbytes, dtype=t.uint8, device=self.device)
            buf.copy_(ring.u8[off:off + nbytes], non_blocking=True)
        return buf

    def event(self, stream):
        ev = self.torch.cuda.Event()
        ev.record(stream)
        return ev

    def query(self, ev):
        return ev.query()

    def host_bytes(self, ring, off, nbytes):  # dsv41 DEC: a host read of the mapped ring (bytes copy)
        return ring.u8[off:off + nbytes].numpy().tobytes()

    # dsv41 SRK: the keyed relay's harvest / backlog streams
    def new_stream(self):
        return self.torch.cuda.Stream(device=self.device)

    def snapshot(self, stream, src):
        with self.torch.cuda.stream(stream):
            return src.clone()

    def wait_event(self, stream, ev):
        stream.wait_event(ev)

    def keep(self, t, stream):
        t.record_stream(stream)

    def capturing(self):
        return self.torch.cuda.is_current_stream_capturing()


class GlooExchange:
    """Setup messages over the PP gloo group (every PP rank builds its relay in PPHandler.__init__, same order)."""

    def __init__(self, pp):
        self.pp = pp

    def from_last(self, obj):
        import torch.distributed as dist

        box = [obj]
        dist.broadcast_object_list(box, src=self.pp.ranks[-1], group=self.pp.cpu_group)
        return box[0]

    def gather(self, obj):
        import torch.distributed as dist

        out = [None] * self.pp.world_size
        dist.all_gather_object(out, obj, group=self.pp.cpu_group)
        return out


BACKEND_FACTORY = None  # tests: device -> backend
EXCHANGE_FACTORY = None  # tests: pp group -> exchange


class _Relay:
    def __init__(self, ring, flags, be, g, rank, path):
        self.ring, self.flags, self.be, self.g, self.rank, self.path = ring, flags, be, g, rank, path
        self.seq = 0  # next sequence number (producer: next entry; consumer: next receive)
        self.closed = False
        self._stream = None
        self._next_log = LOG_EVERY

    def _check(self, stream):
        if self.closed:
            raise SRError("[SR] relay used after close")
        if self.flags.q[G_ERROR] != 0:
            raise SRError("[SR] a peer rank reported a relay failure (shared error word set)")
        self._stream = stream

    def _fail(self, msg):
        try:
            self.flags.q[G_ERROR] = 1
        except Exception:  # noqa: BLE001 - already unmapped
            pass
        raise SRError(msg)

    def close(self, stream=None):
        """Poison every flag (SEQ / ACK / POSTED far ahead of this side's sequence: releases any parked waiter on any
        rank), drain the stream that issued this side's ops (bounded), unregister and unmap.  Idempotent."""
        if self.closed:
            return
        self.closed = True
        f, g = self.flags, self.g
        stream = stream if stream is not None else self._stream
        try:
            f.q[G_ERROR] = 1
            p = self.seq + POISON_GAP
            for k in range(g.ring):
                f.set32(g.seq_off + 4 * k, p)
            for c in range(g.ncons):
                f.set32(g.ack_off + 4 * c, p)
                f.set32(g.posted_off + 4 * c, p)
            if stream is not None:
                ev = self.be.event(stream)
                t0 = time.monotonic()
                while not self.be.query(ev) and time.monotonic() - t0 < DRAIN_S:
                    time.sleep(1e-3)
        except Exception as exc:  # noqa: BLE001 - shutdown path
            logger.warning("[SR] rank %d close: %r", self.rank, exc)
        finally:
            try:
                f.release()
            except Exception:  # noqa: BLE001
                pass
            try:
                self.ring.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[SR] rank %d ring close: %r", self.rank, exc)

    def _maybe_log(self, n):
        if n >= self._next_log:
            self._next_log = n + LOG_EVERY
            logger.info("[SR] rank %d: %s", self.rank, self.state())


class RelayProducer(_Relay):
    """Last rank.  Main thread; every device op on the stream it is given (PPHandler.main_stream)."""

    role = "producer"

    def __init__(self, *a):
        super().__init__(*a)
        self.open = None  # (seq, slot, rows, fingerprint) of the entry whose draft part is still due
        self.n_pub = self.n_rd_waits = 0
        self.rd_wait_max_s = 0.0

    def state(self):
        return dict(role=self.role, published=self.n_pub, rd_waits=self.n_rd_waits,
                    rd_wait_max_ms=round(self.rd_wait_max_s * 1e3, 3), open=self.open is not None)


def build(pp, rows, L, device, stream):
    """The relay of this rank: SR-K's keyed ring (dsv41 SRK; dsv41 v2: the only one)."""
    return build_keyed(pp, rows, L, device, stream)


def _build(pp, rows, L, device, stream):  # dsv41 SRK: was build(); dsv41 v2: keyed only
    """Collective over the PP group (every rank, PPHandler.__init__): the last rank creates the ring, every other rank
    maps it, every rank self-tests the stream memory operations on its own TEST word (also on `stream`, the main
    stream every relay op will use), and every rank raises if any rank failed.  The ring file is unlinked once mapped
    everywhere (no /dev/shm leftover, even after SIGKILL)."""
    world, rank = int(pp.world_size), int(pp.rank_in_group)
    last = rank == world - 1
    if world < 2:
        raise SRError("[SR] needs pipeline parallelism")
    ring_slots = SHM_RELAY_RING
    if ring_slots < 2 * world:
        raise SRError("[SR] ring slots %d < 2 * pp_size = %d"
                      % (ring_slots, 2 * world))
    g = Geometry(rows, L, world - 1, ring=ring_slots)  # dsv41 SRK
    be = (BACKEND_FACTORY or CudaBackend)(device)
    ex = (EXCHANGE_FACTORY or GlooExchange)(pp)
    ring = flags = None
    err = None
    info = None
    if last:
        try:
            path = os.path.join(DIR, "dsv41_sr.%d.%s" % (os.getppid(), secrets.token_hex(4)))
            nonce = secrets.randbits(62)
            ring = be.map(path, g.total_bytes, True)
            flags = Flags(ring.mm, g)
            flags.init_creator(nonce)
            info = {"sr": VERSION, "path": path, "nbytes": g.total_bytes, "nonce": nonce, "geometry": g.key()}
        except BaseException as exc:  # noqa: BLE001 - reported to every rank below
            err = "rank %d (creator): %r" % (rank, exc)
            info = {"sr": VERSION, "error": err}
    info = ex.from_last(info)
    if not last:
        try:
            if "error" in info:
                raise SRError("the last rank could not create the ring")
            if tuple(info["geometry"]) != g.key():
                raise SRError("geometry %r != this rank's %r" % (tuple(info["geometry"]), g.key()))
            ring = be.map(info["path"], int(info["nbytes"]), False)
            flags = Flags(ring.mm, g)
            flags.validate(int(info["nonce"]))
        except BaseException as exc:  # noqa: BLE001
            err = "rank %d: %r" % (rank, exc)
    if err is None:
        try:
            be.selftest(ring, g.test_off + 4 * rank, stream)
        except BaseException as exc:  # noqa: BLE001
            err = "rank %d memops self-test: %r" % (rank, exc)
    errs = [e for e in ex.gather(err) if e]
    if errs:
        try:
            if flags is not None:
                flags.release()
            if ring is not None:
                ring.close()  # the creator unlinks the file
        except Exception:  # noqa: BLE001
            pass
        raise SRError("[SR] shared-memory relay setup failed: " + "; ".join(errs))
    if last:
        try:
            os.unlink(info["path"])
        except FileNotFoundError:
            pass
        ring.creator = False
    cls = KeyedProducer if last else KeyedConsumer  # dsv41 SRK
    relay = cls(ring, flags, be, g, rank, info["path"])
    atexit.register(relay.close)
    logger.info("[SR] rank %d (%s): ring %s mapped, %d slots x %d B (rows %d, L %d), %d consumers, header %d B, "
                "memops self-test ok, verify=%s", rank, relay.role, info["path"], g.ring, g.slot_bytes, g.rows, g.L,
                g.ncons, g.hdr_bytes, True)
    return relay


# ------------------------------------------------------------------------------------------------ dsv41 SRK
# SR-K:
# the same ring, keyed by micro-batch id for B2's two channels.  The last rank publishes entries in its OWN sample
# order (P and D mixed; the order differs from every other rank's because nesting is decided per rank), each header
# carrying (mb id, lane, rows, fingerprint).  A consumer harvests at every poll(), in ring order, whatever was
# published: one H2D on its harvest stream into a fresh device buffer keyed by mb id, an event, then the ACK written
# by that stream after the copy.  It applies later, at the entry of whichever MB needs the entry (b2_take, any order).
# The ACK therefore depends only on this host polling, never on this rank's compute stream or apply order (GLM g147
# "ack at harvest, not at apply": the ack-at-apply ring cycles).  Rule R-d without exceptions: no relay call waits on
# the host, and every relay device wait is on work already executed: the harvest stream waits on a SEQ the host has
# already seen published, the compute stream on a harvest event of this rank; the last rank never waits for ring
# space -- it reads the ACKs on the host and, when the slot's previous occupant is not harvested everywhere yet,
# snapshots the entry's parts on the producing stream and posts them from a backlog, in order, at a later poll().

class _KEntry:
    __slots__ = ("s", "k", "n", "fp", "mb", "lane", "direct", "parts", "ready")

    def __init__(self, s, k, n, fp, mb, lane):
        self.s, self.k, self.n, self.fp, self.mb, self.lane = s, k, n, fp, mb, lane
        self.direct, self.parts, self.ready = True, None, None


class _KHarvest:
    __slots__ = ("seq", "mb", "lane", "n", "fp", "buf", "ev", "host")  # dsv41 DEC: + host

    def __init__(self, seq, mb, lane, n, fp, buf, ev, host=None):  # dsv41 DEC: host=
        self.seq, self.mb, self.lane, self.n, self.fp, self.buf, self.ev = seq, mb, lane, n, fp, buf, ev
        self.host = host  # dsv41 DEC: (sampled, num_sampled, num_rejected, draft) numpy copies, or None


def _k_host(be, g, ring, k, n):
    """dsv41 DEC: the host's copy of entry slot k (n rows): (sampled [n, L] int64, num_sampled [n] int32,
    num_rejected [n] int32, draft [n, L-1] int64 | None), the same offsets as _k_views.  Read after SEQ became
    visible (the producer wrote the parts before META before SEQ on one stream) and before this consumer's ack is
    even enqueued (the producer reuses the slot only after every consumer acked), so the bytes are this entry's."""
    raw = np.frombuffer(be.host_bytes(ring, g.slot(k), g.end(n)), dtype=np.uint8)
    sampled = raw[0:n * g.L * 8].view(np.int64).reshape(n, g.L).copy()
    comb = raw[g.off_c(n):g.off_c(n) + 8 * n].view(np.int32).reshape(2, n)
    draft = raw[g.off_d(n):g.off_d(n) + n * (g.L - 1) * 8].view(np.int64).reshape(n, g.L - 1).copy() if g.L > 1 else None
    return sampled, comb[0].copy(), comb[1].copy(), draft


def _k_views(be, g, buf, n):
    """(sampled [n, L] int64, combined [2, n] int32, draft [n, L-1] int64 | None) views of one landed entry."""
    t = be.torch
    sampled = buf[0:n * g.L * 8].view(t.int64).view(n, g.L)
    combined = buf[g.off_c(n):g.off_c(n) + 8 * n].view(t.int32).view(2, n)
    draft = None
    if g.L > 1:
        draft = buf[g.off_d(n):g.off_d(n) + n * (g.L - 1) * 8].view(t.int64).view(n, g.L - 1)
    return sampled, combined, draft


def _k_drain(be, stream):
    ev = be.event(stream)
    t0 = time.monotonic()
    while not be.query(ev) and time.monotonic() - t0 < DRAIN_S:
        time.sleep(1e-3)


class KeyedProducer(RelayProducer):
    """Last rank under B2.  Main thread; the parts are copied on the stream they were produced on (the caller's
    main stream), the backlog is posted on a side stream after the snapshot's event."""

    role = "producer-keyed"
    keyed = True

    def __init__(self, *a):
        super().__init__(*a)
        self.backlog = collections.deque()  # complete entries waiting for ring space, production order
        self.tx = self.be.new_stream()
        self.n_direct = self.n_deferred = self.backlog_max = 0

    def sampled_k(self, stream, sampled, num_sampled, num_rejected, input_batch, mb, lane):
        self._check(stream)
        g, be, ring = self.g, self.be, self.ring
        if self.open is not None:  # broadcast without broadcast_draft
            self._fail("[SRK] entry %d (mb %d) still waits for its draft part" % (self.open.s, self.open.mb))
        n = int(input_batch.num_reqs)
        if not 0 < n <= g.rows or tuple(sampled.shape) != (n, g.L) or tuple(num_sampled.shape) != (n,) \
                or tuple(num_rejected.shape) != (n,) or sampled.element_size() != 8 \
                or num_sampled.element_size() != 4 or num_rejected.element_size() != 4:
            self._fail("[SRK] sampled part with shapes %r %r %r for %d rows (geometry %r; int64 / int32 / int32)"
                       % (tuple(sampled.shape), tuple(num_sampled.shape), tuple(num_rejected.shape), n, g.key()))
        if mb is None or not 0 <= int(mb) < 1 << 63 or not 0 <= int(lane) < 256:
            self._fail("[SRK] relay part of MB %r lane %r (want a b2_mb_id >= 0 and a lane < 256)" % (mb, lane))
        self.poll()  # the backlog first: production order
        s = self.seq
        e = _KEntry(s, s % g.ring, n, fingerprint(input_batch), int(mb), int(lane))
        e.direct = not self.backlog and self._space(s)
        if e.direct:
            base = g.slot(e.k)
            be.d2h(stream, ring, base, sampled)
            be.d2h(stream, ring, base + g.off_c(n), num_sampled)
            be.d2h(stream, ring, base + g.off_c(n) + n * 4, num_rejected)
        else:
            e.parts = [be.snapshot(stream, x) for x in (sampled, num_sampled, num_rejected)]
        self.open = e
        if g.L == 1:
            self._finish_k(stream)

    def draft_k(self, stream, draft, input_batch):
        self._check(stream)
        g, e = self.g, self.open
        if e is None:
            self._fail("[SRK] draft part without a sampled part")
        if tuple(draft.shape) != (e.n, g.L - 1) or draft.element_size() != 8:
            self._fail("[SRK] draft part %r for entry %d of %d rows (int64)" % (tuple(draft.shape), e.s, e.n))
        if e.direct:
            self.be.d2h(stream, self.ring, g.slot(e.k) + g.off_d(e.n), draft)
        else:
            e.parts.append(self.be.snapshot(stream, draft))
        self._finish_k(stream)

    def no_draft_k(self, stream):
        """v2: finish the open entry with no draft part (the step proposed no drafts)."""
        self._check(stream)
        if self.open is None:
            self._fail("[SRK] no_draft without a sampled part")
        self._finish_k(stream)

    def _finish_k(self, stream):
        e, self.open = self.open, None
        self.seq += 1
        if e.direct:
            self._publish_k(stream, e)
            self.n_direct += 1
            return
        e.ready = self.be.event(stream)
        self.backlog.append(e)
        self.n_deferred += 1
        self.backlog_max = max(self.backlog_max, len(self.backlog))
        if self.n_deferred == 1:
            logger.warning("[SRK] ring full at entry %d (mb %d): a consumer has not harvested entry %d yet; the "
                           "parts are snapshotted and posted by a later poll", e.s, e.mb, e.s - self.g.ring)
        self.poll()

    def _space(self, s):
        """Slot s % ring is free: every consumer's harvest stream has copied out (and acked) entry s - ring."""
        g, f = self.g, self.flags
        return s < g.ring or all(geq(f.get32(g.ack_off + 4 * c), s - g.ring + 1) for c in range(g.ncons))

    def poll(self):
        """Post the backlog in order while ring space allows (host loads, enqueues; never waits).  Entries posted."""
        if self.closed or not self.backlog:
            return 0
        if self.flags.q[G_ERROR] != 0:
            raise SRError("[SRK] a peer rank reported a relay failure (shared error word set)")
        g, be, ring = self.g, self.be, self.ring
        n = 0
        while self.backlog and self._space(self.backlog[0].s):
            e = self.backlog.popleft()
            be.wait_event(self.tx, e.ready)  # this rank's own snapshot copies
            base = g.slot(e.k)
            for part, off in zip(e.parts, (0, g.off_c(e.n), g.off_c(e.n) + 4 * e.n, g.off_d(e.n))):
                be.d2h(self.tx, ring, base + off, part)
                be.keep(part, self.tx)
            self._publish_k(self.tx, e)
            n += 1
        return n

    def _publish_k(self, stream, e):
        g, be, ring, k = self.g, self.be, self.ring, e.k
        be.write(stream, ring, g.meta_off + 4 * k, e.fp)
        be.write(stream, ring, g.mblo_off + 4 * k, e.mb & M32)
        be.write(stream, ring, g.mbhi_off + 4 * k, (e.mb >> 32) & M32)
        be.write(stream, ring, g.info_off + 4 * k, (e.lane << 16) | e.n)
        be.write(stream, ring, g.seq_off + 4 * k, (e.s + 1) & M32)  # the publication (fenced after the above)
        self.n_pub += 1
        self._maybe_log(self.n_pub)

    def close(self, stream=None):
        if not self.closed:
            try:
                _k_drain(self.be, self.tx)
            except Exception as exc:  # noqa: BLE001 - shutdown path
                logger.warning("[SRK] rank %d close (tx): %r", self.rank, exc)
        super().close(stream)

    def state(self):
        st = super().state()
        st.update(role=self.role, direct=self.n_direct, deferred=self.n_deferred, backlog=len(self.backlog),
                  backlog_max=self.backlog_max)
        return st


class KeyedConsumer(_Relay):
    """Non-last rank under B2.  Main thread; harvest on its own side stream, apply on the caller's stream."""

    role = "consumer-keyed"
    keyed = True
    fp = staticmethod(fingerprint)

    def __init__(self, ring, flags, be, g, rank, path):
        super().__init__(ring, flags, be, g, rank, path)
        self.c = int(rank)
        self.cursor = 0  # next ring sequence number to harvest
        self.acked = 0
        self.inbox = {}  # mb -> _KHarvest (harvested, not yet taken or dropped)
        self.discard = set()  # mbs dropped before their harvest: acked unread when harvested
        self.hs = be.new_stream()
        self.n_harvested = self.n_taken = self.n_dropped = self.n_unread = self.n_take_unlanded = 0
        self.n_verified = 0
        self.want_host = True  # False on non-Engram ranks (PP2-PP3) to skip unused numpy host copies
        self.last_host = None  # dsv41 DEC: the host copy of the entry the last take() returned (None before one)

    def poll(self):
        """Harvest every newly published entry, in ring order: SEQ / header read on the host; on the harvest stream
        a wait on that (already published) SEQ, one H2D into a fresh device buffer, the ACK, an event.  Entries
        harvested; never waits."""
        if self.closed:
            return 0
        f, g, be, ring = self.flags, self.g, self.be, self.ring
        if f.q[G_ERROR] != 0:
            raise SRError("[SRK] a peer rank reported a relay failure (shared error word set)")
        if be.capturing():
            return 0
        n = 0
        while True:
            k = self.cursor % g.ring
            want = (self.cursor + 1) & M32
            v = f.get32(g.seq_off + 4 * k)
            if v != want:
                if geq(v, want):
                    self._fail("[SRK] rank %d: slot %d holds seq %d before entry %d was harvested (ring reused "
                               "before the ack)" % (self.c, k, v - 1, self.cursor))
                break
            mb = f.get32(g.mblo_off + 4 * k) | (f.get32(g.mbhi_off + 4 * k) << 32)
            info = f.get32(g.info_off + 4 * k)
            lane, rows, fp = info >> 16, info & 0xFFFF, f.get32(g.meta_off + 4 * k)
            if not 0 < rows <= g.rows:
                self._fail("[SRK] entry %d (mb %d) with %d rows (geometry %r)" % (self.cursor, mb, rows, g.key()))
            if mb in self.inbox:
                self._fail("[SRK] mb %d published twice (entries %d and %d)" % (mb, self.inbox[mb].seq, self.cursor))
            be.wait_geq(self.hs, ring, g.seq_off + 4 * k, want)  # seen published: orders the copy after it
            if mb in self.discard:
                self.discard.discard(mb)
                self._ack_k(self.cursor + 1)
                self.n_unread += 1
            else:
                host = _k_host(be, g, ring, k, rows) if self.want_host else None  # dsv41 DEC: skip on non-Engram ranks
                buf = be.h2d(self.hs, ring, g.slot(k), g.end(rows))
                self._ack_k(self.cursor + 1)  # after the copy, on the same stream
                self.inbox[mb] = _KHarvest(self.cursor, mb, lane, rows, fp, buf, be.event(self.hs), host)  # dsv41 DEC
            self.cursor += 1
            n += 1
        self.n_harvested += n
        return n

    def _ack_k(self, v):
        g = self.g
        self.be.write(self.hs, self.ring, g.ack_off + 4 * self.c, v & M32)
        self.flags.set32(g.posted_off + 4 * self.c, v)  # harvest cursor (diagnostics)
        self.acked = v

    def landed(self, mb):
        """Harvested and its copy complete: host query only (polls on a miss, never waits)."""
        h = self.inbox.get(mb)
        if h is None:
            self.poll()
            h = self.inbox.get(mb)
        return h is not None and bool(self.be.query(h.ev))

    def peek_host(self, mb):
        """Read-only peek at the harvested host copy of entry `mb`, or None (dsv41 neon-engram-no-quiesce)."""
        h = self.inbox.get(mb)
        return None if h is None else h.host

    def take(self, stream, mb, n, fp):
        """Apply entry `mb` (n rows) on `stream` once: views of its landed buffer; the stream waits on the harvest
        event (complete when landed() said so; if not, a device wait on work already enqueued, counted)."""
        self._check(stream)
        h = self.inbox.pop(mb, None)
        if h is None:
            self._fail("[SRK] rank %d: mb %d taken before it was harvested (call landed() first)" % (self.c, mb))
        if h.n != int(n) or h.fp != fp:
            self._fail("[SRK] relay desync at mb %d (entry %d): producer %d rows / fingerprint %08x, rank %d's %d / "
                       "%08x" % (mb, h.seq, h.n, h.fp, self.c, n, fp))
        self.n_verified += 1
        if not self.be.query(h.ev):
            self.n_take_unlanded += 1
        self.be.wait_event(stream, h.ev)
        self.be.keep(h.buf, stream)
        self.n_taken += 1
        self.last_host = h.host  # dsv41 DEC
        return _k_views(self.be, self.g, h.buf, h.n)

    def drop(self, mb):
        """Entry `mb` is not needed (rows freed / excluded, or GC): release it unread, now or at its harvest."""
        if self.inbox.pop(mb, None) is None:
            self.discard.add(mb)
        self.n_dropped += 1

    def close(self, stream=None):
        if not self.closed:
            try:
                _k_drain(self.be, self.hs)
            except Exception as exc:  # noqa: BLE001 - shutdown path
                logger.warning("[SRK] rank %d close (harvest stream): %r", self.rank, exc)
        super().close(stream)

    def state(self):
        return dict(role=self.role, c=self.c, harvested=self.n_harvested, cursor=self.cursor, inbox=len(self.inbox),
                    discard=len(self.discard), taken=self.n_taken, dropped=self.n_dropped, unread=self.n_unread,
                    take_unlanded=self.n_take_unlanded, verified=self.n_verified)


_KEYED = {}  # (id(pp group), rank) -> the keyed relay of this process: one ring for every handler (lane)


def build_keyed(pp, rows, L, device, stream):
    """SR-K's relay of this rank: built once (collective, as build()), shared by every PPHandler of the process."""
    key = (id(pp), int(pp.rank_in_group))
    relay = _KEYED.get(key)
    if relay is None or relay.closed:
        relay = _KEYED[key] = _build(pp, rows, L, device, stream)
    elif (relay.g.rows, relay.g.L) != (int(rows), int(L)):
        raise SRError("[SRK] a second handler with rows %d L %d, the ring has %d / %d" % (rows, L, relay.g.rows,
                                                                                         relay.g.L))
    return relay
