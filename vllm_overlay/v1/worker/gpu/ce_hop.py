# dsv41 T1: copy-engine PP hop transport over pinned host shared memory; receiver key-order verification for B2 lane hops; integration in dsv41_ce.py
# glm53 q-route g90
"""glm53 q-route g90: PP hop payload over CUDA copy engines through pinned shared host memory.

Installed by apply_g90q.py as vllm/v1/worker/gpu/ce_hop.py. Imports ONLY the standard
library and torch (no vllm imports), so the same file is exercised by
gpu_microbench_cehop.py in a bare container and by test_g90q.py without torch (the
block between the two `protocol` markers below is lifted verbatim and exec'd).

WHAT IT REPLACES
----------------
For a prefill-sized step the hidden-state hop between adjacent PP ranks is today a
NCCL isend/irecv over NCCL's SHM transport (`SHM/direct/direct`: the copy is done by
NCCL *kernels* that read/write host memory over PCIe, which is what contends with the
SM80 forward). With `VLLM_GLM53_CE_HOP=1` the payload instead goes

    sender compute stream --event--> sender copy stream: cudaMemcpyAsync D2H (pieces)
        into a slot of a pinned /dev/shm ring shared with the receiver process
    receiver helper thread: polls the slot header, enqueues cudaMemcpyAsync H2D
        (piece by piece, so H2D of piece i overlaps D2H of piece i+1) into a device
        landing ring, records an event
    receiver compute stream --wait_event--> the runner's copy_ into its persistent
        PP buffers, exactly where the NCCL recv used to be waited on.

Copy engines move the bytes; no SM is used on either side. Decode-sized steps (FULL
cudagraph) keep the NCCL path untouched. The per-step gloo metadata message of the
existing protocol is kept (one send/recv pair per hop per step, as today); NCCL p2p
ops are skipped symmetrically on both ranks (the eligibility rule is derived from the
broadcast SchedulerOutput + identical config/env only), so NCCL op counts stay matched.

SIGNALLING (option b of the WS1 brief: host flags in shm, CPU helper threads)
----------------------------------------------------------------------------
Every slot has a small int64 header: head_seq (which step occupies it), pieces_ready
(how many pieces the sender has finished D2H for), consumed_seq (last step whose H2D
out of this slot completed). The sender's helper thread waits for the D2H event of a
piece (cudaEventSynchronize on a blocking event, GIL released) and bumps pieces_ready;
the receiver's helper polls it and enqueues the H2D. IPC events are NOT required: the
receiver never needs cudaStreamWaitEvent on a foreign event, and the sender never needs
to know the receiver's streams. (A cudaStreamWaitEvent can only be enqueued AFTER the
matching cudaEventRecord was issued, so a cross-process handshake would be needed even
with IPC events; the flag protocol already provides that ordering.)

WHY A HELPER THREAD ON THE RECEIVER
-----------------------------------
The worker's main thread is pinned to its GPU for most of the forward (host syncs in the
prefill path), so anything the main thread
enqueues for step k is enqueued only when forward(k-1) is nearly done. The H2D of step k
must be enqueued while forward(k-1) still runs, i.e. by a thread that is not the main
thread. The helper needs the GIL only for a few microseconds per piece.

RING / BACKPRESSURE
-------------------
Host ring: NSLOTS slots per hop (default 3) of slot_bytes = sum over PP keys of
align4k(max_num_tokens * row_bytes). The sender may write slot s = (seq-1) % NSLOTS
once consumed_seq[s] >= seq - NSLOTS. Device landing ring: LANDING slots (default 2) on
the receiver; landing slot (seq-1) % LANDING is rewritten only after the compute stream
recorded "consumed" for seq - LANDING (a GPU-side wait_event, no CPU block). Source
tensors on the sender stay referenced until their D2H completed (no record_stream
games: the free happens after the copy is physically done).

FAILURE POLICY
--------------
Every wait has a timeout (VLLM_GLM53_CE_HOP_TIMEOUT_S, default 900 s) and every helper
error sets the shared error word so the peer aborts instead of hanging; setup failures
raise on every rank (a rank that silently fell back to NCCL while its peer did not would
desynchronise the NCCL op count).

Env (all read once at setup; defaults chosen for PP5 / chunk 1536):
  VLLM_GLM53_CE_HOP=1              master gate (read by gpu_worker.py)
  VLLM_GLM53_CE_HOP_SLOTS=3        host slots per hop (2..14)
  VLLM_GLM53_CE_HOP_LANDING=2      device landing slots on each receiver (1..8)
  VLLM_GLM53_CE_HOP_PIECES=4       D2H/H2D pieces per hidden_states payload (1..64)
  VLLM_GLM53_CE_HOP_MIN_TOKENS     eligibility: total_num_scheduled_tokens > this
                                   (default = max_cudagraph_capture_size, i.e. D46's rule)
  VLLM_GLM53_CE_HOP_TIMEOUT_S=900  wait timeout
  VLLM_GLM53_CE_HOP_POLL_US=50     helper poll interval
  VLLM_GLM53_CE_HOP_DIR=/dev/shm   where the rings live
  VLLM_GLM53_CE_HOP_LOG=5,1000     log the first N hops, then every M-th
"""
from __future__ import annotations

import collections
import gc
import logging
import mmap
import os
import secrets
import shutil
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_log = logging.getLogger("glm53.g90")

# --- protocol (pure python) begin ---  # glm53 q-route g90
# Everything between these two markers is stdlib-only and is what test_g90q.py exercises.
MAGIC = 0x47393051  # 'G90Q'
VERSION = 1
HEADER_BYTES = 4096
ALIGN = 4096
MAX_KEYS = 16
SLOT_BASE = 64  # int64 index of slot 0's header (byte 512)
SLOT_STRIDE = 32  # int64s per slot header (256 B)
MAX_SLOTS = (HEADER_BYTES // 8 - SLOT_BASE) // SLOT_STRIDE  # 14

# global header fields (int64 index)
G_MAGIC, G_VERSION, G_NSLOTS, G_SLOT_BYTES, G_NPIECES, G_READY, G_ERROR, G_NONCE = range(8)
# per-slot header fields (relative int64 index)
S_HEAD_SEQ, S_PIECES_READY, S_CONSUMED_SEQ, S_NTOKENS, S_NKEYS, S_TS_NS = range(6)
S_KEY0 = 8  # S_KEY0 .. S_KEY0 + MAX_KEYS - 1: payload bytes of each key


class HopError(RuntimeError):
    pass


class HopTimeout(HopError):
    pass


class HopAborted(HopError):
    pass


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def slot_of(seq: int, nslots: int) -> int:
    """Host slot used by step `seq` (seq starts at 1)."""
    assert seq >= 1 and nslots >= 1
    return (seq - 1) % nslots


def tx_slot_free(consumed_seq: int, seq: int, nslots: int) -> bool:
    """May the sender write step `seq` into its slot? Only once the receiver's H2D of the
    slot's previous occupant (seq - nslots) completed. consumed_seq starts at 0."""
    return consumed_seq >= seq - nslots


def piece_plan(
    n_tokens: int, key_nbytes: Sequence[int], npieces: int
) -> Tuple[List[int], int, List[Tuple[int, int, int]]]:
    """Byte layout of one step's payload inside a slot, identical on both sides.

    Returns (key_offsets, total_bytes, pieces). Keys are laid out in order at
    ALIGN-aligned offsets. Key 0 (the hidden-state stream tensor, rows = tokens) is
    split into up to `npieces` row ranges so the receiver's H2D of piece i overlaps
    the sender's D2H of piece i+1; every other key is one piece. Each piece is
    (key_index, byte_start, byte_end) relative to that key's offset.
    """
    assert npieces >= 1
    offsets: List[int] = []
    off = 0
    for nb in key_nbytes:
        assert nb >= 0
        offsets.append(off)
        off += align_up(nb)
    pieces: List[Tuple[int, int, int]] = []
    if key_nbytes and n_tokens > 0 and key_nbytes[0] > 0:
        nb0 = key_nbytes[0]
        assert nb0 % n_tokens == 0, (nb0, n_tokens)
        row = nb0 // n_tokens
        rows_per_piece = -(-n_tokens // npieces)
        for i in range(npieces):
            r0 = i * rows_per_piece
            r1 = min(n_tokens, r0 + rows_per_piece)
            if r1 > r0:
                pieces.append((0, r0 * row, r1 * row))
    for k in range(1, len(key_nbytes)):
        if key_nbytes[k] > 0:
            pieces.append((k, 0, key_nbytes[k]))
    return offsets, off, pieces


class RingHeader:
    """int64 view of the ring header (first HEADER_BYTES of the shared mapping)."""

    def __init__(self, buf: Any) -> None:
        self._mv = memoryview(buf)[:HEADER_BYTES].cast("q")

    def release(self) -> None:
        self._mv.release()

    def get(self, i: int) -> int:
        return self._mv[i]

    def set(self, i: int, v: int) -> None:
        self._mv[i] = v

    def slot_get(self, s: int, f: int) -> int:
        return self._mv[SLOT_BASE + s * SLOT_STRIDE + f]

    def slot_set(self, s: int, f: int, v: int) -> None:
        self._mv[SLOT_BASE + s * SLOT_STRIDE + f] = v

    def init_creator(self, nslots: int, slot_bytes: int, npieces: int, nonce: int) -> None:
        assert 1 <= nslots <= MAX_SLOTS, nslots
        for i in range(HEADER_BYTES // 8):
            self._mv[i] = 0
        self.set(G_MAGIC, MAGIC)
        self.set(G_VERSION, VERSION)
        self.set(G_NSLOTS, nslots)
        self.set(G_SLOT_BYTES, slot_bytes)
        self.set(G_NPIECES, npieces)
        self.set(G_NONCE, nonce)
        self.set(G_READY, 1)  # last: the opener checks it after magic/nonce

    def validate(self, nonce: int) -> Tuple[int, int, int]:
        if self.get(G_MAGIC) != MAGIC or self.get(G_VERSION) != VERSION:
            raise HopError("ring header magic/version mismatch")
        if self.get(G_NONCE) != nonce:
            raise HopError("ring header nonce mismatch (stale segment?)")
        if self.get(G_READY) != 1:
            raise HopError("ring header not ready")
        nslots, slot_bytes, npieces = self.get(G_NSLOTS), self.get(G_SLOT_BYTES), self.get(G_NPIECES)
        if not (1 <= nslots <= MAX_SLOTS) or slot_bytes <= 0 or npieces < 1:
            raise HopError("ring header fields out of range")
        return nslots, slot_bytes, npieces

    # --- per-step publication (sender side) ---
    def tx_publish(self, s: int, seq: int, n_tokens: int, key_nbytes: Sequence[int], ts_ns: int) -> None:
        assert len(key_nbytes) <= MAX_KEYS
        self.slot_set(s, S_PIECES_READY, 0)
        self.slot_set(s, S_NTOKENS, n_tokens)
        self.slot_set(s, S_NKEYS, len(key_nbytes))
        for k, nb in enumerate(key_nbytes):
            self.slot_set(s, S_KEY0 + k, nb)
        self.slot_set(s, S_TS_NS, ts_ns)
        self.slot_set(s, S_HEAD_SEQ, seq)  # last: the receiver keys off it

    def rx_read_meta(self, s: int) -> Tuple[int, List[int], int]:
        n_tokens = self.slot_get(s, S_NTOKENS)
        nk = self.slot_get(s, S_NKEYS)
        return n_tokens, [self.slot_get(s, S_KEY0 + k) for k in range(nk)], self.slot_get(s, S_TS_NS)


def wait_until(
    pred: Callable[[], bool],
    timeout_s: float,
    poll_s: float,
    what: str,
    hdr: Optional[RingHeader] = None,
    stop: Optional[Any] = None,
) -> float:
    """Poll `pred` (sleeping poll_s between polls, so the GIL is released) until true.
    Raises HopAborted if the peer set the shared error word or `stop` is set, HopTimeout
    after timeout_s. Returns the seconds spent waiting."""
    t0 = time.monotonic()
    while True:
        if pred():
            return time.monotonic() - t0
        if hdr is not None and hdr.get(G_ERROR) != 0:
            raise HopAborted("peer reported error while waiting for %s" % what)
        if stop is not None and stop.is_set():
            raise HopAborted("shutdown while waiting for %s" % what)
        if time.monotonic() - t0 > timeout_s:
            raise HopTimeout("timed out after %.0fs waiting for %s" % (timeout_s, what))
        time.sleep(poll_s)


def idle_poll_s(idle_s: float, fast_s: float) -> float:
    """Poll interval while waiting for the NEXT step's head: fast right after the previous step,
    1 ms after 2 ms of idleness, 5 ms after 1 s (decode-only or idle serving: <= 200 wakeups/s)."""
    return fast_s if idle_s < 0.002 else (1e-3 if idle_s < 1.0 else 5e-3)


def wait_next_head(
    pred: Callable[[], bool],
    what: str,
    hdr: Optional[RingHeader],
    stop: Optional[Any],
    fast_s: float,
    sleep: Optional[Callable[[float], None]] = None,
) -> float:
    """UNTIMED wait for the next step's head_seq. The next copy-engine step may be minutes or hours
    away (decode-only phases, idle serving, a cold boot), so only the peer's error word or shutdown
    end this wait; timeouts apply to in-flight waits only (pieces, slots, consumption).
    `sleep(dt)` may return early (the receiver wakes it when the main thread announces the step).
    Returns the seconds spent waiting."""
    t0 = time.monotonic()
    sleep = sleep or time.sleep
    while True:
        if pred():
            return time.monotonic() - t0
        if hdr is not None and hdr.get(G_ERROR) != 0:
            raise HopAborted("peer reported error while waiting for %s" % what)
        if stop is not None and stop.is_set():
            raise HopAborted("shutdown while waiting for %s" % what)
        sleep(idle_poll_s(time.monotonic() - t0, fast_s))


def ring_bytes(nslots: int, slot_bytes: int) -> int:
    return HEADER_BYTES + nslots * slot_bytes


def slot_bytes_for(max_tokens: int, row_bytes: Sequence[int]) -> int:
    """Host bytes per slot for the persistent PP buffer layout (rows = max_tokens)."""
    return sum(align_up(max_tokens * rb) for rb in row_bytes)


class RingSim:
    """Reference sender/receiver state machine over any buffer (used by test_g90q.py with
    fake copies; the torch classes below follow exactly this sequence of header ops)."""

    def __init__(self, buf: Any, nslots: int, slot_bytes: int, npieces: int, nonce: int, creator: bool,
                 timeout_s: float = 5.0, poll_s: float = 1e-4) -> None:
        self.hdr = RingHeader(buf)
        if creator:
            self.hdr.init_creator(nslots, slot_bytes, npieces, nonce)
        self.nslots, self.slot_bytes, self.npieces = self.hdr.validate(nonce)
        self.timeout_s, self.poll_s = timeout_s, poll_s
        self.buf = buf

    def slot_off(self, s: int) -> int:
        return HEADER_BYTES + s * self.slot_bytes

    def tx_step(self, seq: int, n_tokens: int, key_payloads: Sequence[bytes], copy: Callable[[int, bytes], None],
                stop: Optional[Any] = None) -> None:
        s = slot_of(seq, self.nslots)
        wait_until(lambda: tx_slot_free(self.hdr.slot_get(s, S_CONSUMED_SEQ), seq, self.nslots),
                   self.timeout_s, self.poll_s, "free slot %d for seq %d" % (s, seq), self.hdr, stop)
        key_nbytes = [len(p) for p in key_payloads]
        offs, total, pieces = piece_plan(n_tokens, key_nbytes, self.npieces)
        if total > self.slot_bytes:
            raise HopError("payload %d B exceeds slot %d B" % (total, self.slot_bytes))
        self.hdr.tx_publish(s, seq, n_tokens, key_nbytes, time.time_ns())
        base = self.slot_off(s)
        for i, (k, b0, b1) in enumerate(pieces):
            copy(base + offs[k] + b0, key_payloads[k][b0:b1])  # "D2H" of piece i
            self.hdr.slot_set(s, S_PIECES_READY, i + 1)

    def rx_step(self, seq: int, copy: Callable[[int, int], bytes], stop: Optional[Any] = None) -> Tuple[int, List[bytes]]:
        s = slot_of(seq, self.nslots)
        wait_next_head(lambda: self.hdr.slot_get(s, S_HEAD_SEQ) == seq, "head_seq %d in slot %d" % (seq, s),
                       self.hdr, stop, self.poll_s)
        n_tokens, key_nbytes, _ts = self.hdr.rx_read_meta(s)
        offs, total, pieces = piece_plan(n_tokens, key_nbytes, self.npieces)
        out = [bytearray(nb) for nb in key_nbytes]
        base = self.slot_off(s)
        for i, (k, b0, b1) in enumerate(pieces):
            wait_until(lambda: self.hdr.slot_get(s, S_PIECES_READY) >= i + 1, self.timeout_s, self.poll_s,
                       "piece %d of seq %d" % (i, seq), self.hdr, stop)
            out[k][b0:b1] = copy(base + offs[k] + b0, b1 - b0)  # "H2D" of piece i
        self.hdr.slot_set(s, S_CONSUMED_SEQ, seq)  # host slot free for seq + nslots
        return n_tokens, [bytes(o) for o in out]
# --- protocol end ---  # glm53 q-route g90

# --- v2: GPU-driven hop -----------------------------------------------------------------------------------------
# Why GPU-driven signaling is required: the v1 data path needs Python helper threads (the
# sender publishes "piece ready" after its D2H, the receiver polls and issues the H2D). A worker main thread that blocks
# inside a C++ call while holding the GIL (first-use kernel JIT / module load = device-wide sync, e.g. DeepGEMM's
# tf32_hc_prenorm_gemm on a new batch shape) waits for its own sampled-token broadcast kernel, which waits for the last
# rank, which waits for this rank's hop, which waits for the GIL: deadlock. NCCL never needs Python to progress.
# v2 removes Python from the data path: at submit()/take() the MAIN thread enqueues everything on the copy streams, and
# the two GPUs signal each other through int32 flags in the shared (cudaHostRegister'ed) ring header with CUDA stream
# memory operations: the sender's copy stream writes READY after each D2H piece, the receiver's copy stream waits for
# it before the matching H2D and writes CONSUMED afterwards (host-slot reuse). The compute streams only wait on normal
# CUDA events. Verified on SM80/SM120 device pairs.
FLAGS_BYTE_OFF = 256      # int64 header indices 8..63 are unused by v1; the int32 flag array lives in bytes 256..383
READY_STRIDE = 64         # READY[s] = seq * 64 + pieces_done (npieces <= 64); cyclic int32 compare (GEQ)
POISON = 0x3FFFFFFF       # close(): releases every GPU waiter (READY/CONSUMED far ahead)


def ready_off(s: int) -> int:
    return FLAGS_BYTE_OFF + 4 * s


def consumed_off(s: int) -> int:
    return FLAGS_BYTE_OFF + 64 + 4 * s


class StreamMemOps:
    """cuStreamWaitValue32 / cuStreamWriteValue32 (CUDA driver stream memory operations) through ctypes.
    Verified on SM80 (GA100) and SM120 (Blackwell) device pairs."""

    WAIT_GEQ = 0x0       # (int32)(*addr - value) >= 0
    WRITE_DEFAULT = 0x0  # the write is preceded by a system-wide memory fence (payload visible before the flag)
    _inst: Optional["StreamMemOps"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        import ctypes

        self._ct = ctypes
        lib = ctypes.CDLL("libcuda.so.1")

        def sym(name: str) -> Any:
            for n in (name + "_v2", name):
                try:
                    f = getattr(lib, n)
                except AttributeError:
                    continue
                f.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
                f.restype = ctypes.c_int
                return f
            raise HopError("libcuda.so.1 exports no %s" % name)

        self._wait = sym("cuStreamWaitValue32")
        self._write = sym("cuStreamWriteValue32")

    @classmethod
    def get(cls) -> "StreamMemOps":
        with cls._lock:
            if cls._inst is None:
                cls._inst = cls()
            return cls._inst

    def wait_geq(self, stream: Any, ptr: int, value: int) -> None:
        r = self._wait(self._ct.c_void_p(stream.cuda_stream), ptr, value & 0xFFFFFFFF, self.WAIT_GEQ)
        if r != 0:
            raise HopError("cuStreamWaitValue32 failed: CUresult %d" % r)

    def write(self, stream: Any, ptr: int, value: int) -> None:
        r = self._write(self._ct.c_void_p(stream.cuda_stream), ptr, value & 0xFFFFFFFF, self.WRITE_DEFAULT)
        if r != 0:
            raise HopError("cuStreamWriteValue32 failed: CUresult %d" % r)

    def selftest(self, device: Any, host_i32: Any) -> None:
        """On this device: write-then-wait on one stream against a host-mapped int32 (a spare header word)."""
        import torch

        s = torch.cuda.Stream(device=device)
        ptr = host_i32.data_ptr()
        self.write(s, ptr, 7)
        self.wait_geq(s, ptr, 7)
        ev = torch.cuda.Event()
        ev.record(s)
        t0 = time.monotonic()
        while not ev.query():
            if time.monotonic() - t0 > 10.0:
                raise HopError("stream memory operation self-test did not complete in 10 s")
            time.sleep(0.001)
        if int(host_i32[0]) != 7:
            raise HopError("stream memory operation self-test read back %d" % int(host_i32[0]))
        host_i32[0] = 0


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    v = int(raw)
    if not (lo <= v <= hi):
        raise HopError("%s=%d out of range [%d, %d]" % (name, v, lo, hi))
    return v


class CeConfig:
    def __init__(self, nslots: int, landing: int, npieces: int, min_tokens: int, timeout_s: float,
                 poll_s: float, directory: str, log_first: int, log_every: int, mode: str = "gpu") -> None:
        self.nslots, self.landing, self.npieces, self.min_tokens = nslots, landing, npieces, min_tokens
        self.timeout_s, self.poll_s, self.directory = timeout_s, poll_s, directory
        self.log_first, self.log_every = log_first, log_every
        if mode not in ("gpu", "host"):
            raise HopError("VLLM_GLM53_CE_HOP_MODE must be gpu or host, got %r" % mode)
        self.mode = mode  # "gpu" = v2 GPU-driven (default), "host" = v1 helper threads

    @classmethod
    def from_env(cls, default_min_tokens: int) -> "CeConfig":
        log_raw = (os.environ.get("VLLM_GLM53_CE_HOP_LOG") or "5,1000").split(",")
        return cls(
            nslots=_env_int("VLLM_GLM53_CE_HOP_SLOTS", 3, 2, MAX_SLOTS),
            landing=_env_int("VLLM_GLM53_CE_HOP_LANDING", 2, 1, 8),
            npieces=_env_int("VLLM_GLM53_CE_HOP_PIECES", 4, 1, 64),
            min_tokens=_env_int("VLLM_GLM53_CE_HOP_MIN_TOKENS", int(default_min_tokens), 0, 1 << 30),
            timeout_s=float(_env_int("VLLM_GLM53_CE_HOP_TIMEOUT_S", 900, 1, 86400)),
            poll_s=_env_int("VLLM_GLM53_CE_HOP_POLL_US", 50, 1, 100000) * 1e-6,
            directory=os.environ.get("VLLM_GLM53_CE_HOP_DIR") or "/dev/shm",
            log_first=int(log_raw[0] or 5),
            log_every=int(log_raw[1] if len(log_raw) > 1 else 1000),
            mode=(os.environ.get("VLLM_GLM53_CE_HOP_MODE") or "gpu").strip().lower(),
        )

    def describe(self) -> str:
        return ("mode=%s slots=%d landing=%d pieces=%d min_tokens=%d timeout=%.0fs poll=%.0fus dir=%s"
                % (self.mode, self.nslots, self.landing, self.npieces, self.min_tokens, self.timeout_s,
                   self.poll_s * 1e6, self.directory))


class _SharedRing:
    """A /dev/shm file mapped into this process and page-locked for CUDA DMA."""

    def __init__(self, path: str, nbytes: int, create: bool) -> None:
        import torch

        self.path, self.nbytes, self.creator = path, nbytes, create
        flags = os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0)
        fd = os.open(path, flags, 0o600)
        try:
            if create:
                os.ftruncate(fd, nbytes)
            elif os.fstat(fd).st_size != nbytes:
                raise HopError("ring file %s has %d B, expected %d" % (path, os.fstat(fd).st_size, nbytes))
            self.mm = mmap.mmap(fd, nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        except BaseException:
            if create:  # never leave a half-made ring file behind
                try:
                    os.unlink(path)
                except OSError:
                    pass
            raise
        finally:
            os.close(fd)
        if create:
            # Touch every page so the tmpfs pages exist before they are pinned.
            page = mmap.PAGESIZE
            for off in range(0, nbytes, page):
                self.mm[off] = 0
        self.u8 = torch.frombuffer(self.mm, dtype=torch.uint8)
        self.ptr = self.u8.data_ptr()
        err = torch.cuda.cudart().cudaHostRegister(self.ptr, nbytes, 0)
        code = getattr(err, "value", err)
        if code not in (0,):
            self.close()  # unmaps and, for the creator, unlinks the file
            raise HopError("cudaHostRegister(%s, %d B) failed: %s" % (path, nbytes, err))
        self.registered = True
        if not self.u8.is_pinned():
            # cudaMemcpyAsync would silently degrade to a staged/synchronous copy.
            self.close()
            raise HopError("registered ring %s is not reported pinned by torch" % path)
        self.hdr = RingHeader(self.mm)

    def close(self) -> None:
        import torch

        hdr = getattr(self, "hdr", None)
        if hdr is not None:
            hdr.release()
            self.hdr = None
        if getattr(self, "registered", False):
            try:
                torch.cuda.cudart().cudaHostUnregister(self.ptr)
            except Exception as exc:  # pragma: no cover - best effort at shutdown
                _log.warning("[g90] cudaHostUnregister failed: %r", exc)
            self.registered = False
        self.u8 = None
        gc.collect()
        try:
            self.mm.close()
        except BufferError:
            pass  # a lingering export keeps the mapping alive until process exit
        if self.creator:
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass


class _Stats:
    def __init__(self) -> None:
        self.n = 0
        self.bytes = 0
        self.copy_s = 0.0
        self.wait_s = 0.0
        self.max_wait_s = 0.0

    def add(self, nbytes: int, copy_s: float, wait_s: float) -> None:
        self.n += 1
        self.bytes += nbytes
        self.copy_s += copy_s
        self.wait_s += wait_s
        self.max_wait_s = max(self.max_wait_s, wait_s)

    def line(self) -> str:
        n = max(self.n, 1)
        gbps = (self.bytes / self.copy_s / 1e9) if self.copy_s > 0 else 0.0
        return ("n=%d avg_bytes=%.1fMiB avg_copy=%.2fms (%.2f GB/s) avg_wait=%.2fms max_wait=%.2fms"
                % (self.n, self.bytes / n / 2**20, self.copy_s / n * 1e3, gbps,
                   self.wait_s / n * 1e3, self.max_wait_s * 1e3))


class CeSender:
    """Sender half of one hop. `submit` is called on the worker's main thread at the
    point where the NCCL isend used to be issued; the helper thread does the rest."""

    def __init__(self, ring: _SharedRing, device: Any, cfg: CeConfig, name: str, log: Callable[[str], None]) -> None:
        import torch

        self.ring, self.device, self.cfg, self.name, self.log = ring, device, cfg, name, log
        self.nslots, self.slot_bytes, self.npieces = ring.hdr.validate(ring.hdr.get(G_NONCE))
        self.stream = torch.cuda.Stream(device=device)
        self._q: collections.deque = collections.deque()
        self._cv = threading.Condition()
        self._stop = threading.Event()
        self.err: Optional[BaseException] = None
        self.stats = _Stats()
        self._thread = threading.Thread(target=self._run, name="g90-tx-" + name, daemon=True)
        self._thread.start()

    def submit(self, seq: int, tensors: Sequence[Any]) -> None:
        """Hand step `seq`'s payload tensors (in PP dict order) to the helper. Records the
        'forward done' event on the CURRENT stream; must run after the forward is enqueued."""
        import torch

        if self.err is not None:
            raise HopError("copy-engine sender %s failed earlier: %r" % (self.name, self.err))
        tensors = [t.contiguous() for t in tensors]
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        with self._cv:
            self._q.append((seq, tensors, ev, time.time_ns()))
            self._cv.notify()

    def _run(self) -> None:
        import torch

        torch.cuda.set_device(self.device)
        try:
            with torch.inference_mode():
                while not self._stop.is_set():
                    with self._cv:
                        while not self._q and not self._stop.is_set():
                            self._cv.wait(0.2)
                        if self._stop.is_set():
                            return
                        item = self._q.popleft()
                    self._transfer(*item)
        except BaseException as exc:  # noqa: BLE001 - surfaced to the main thread and the peer
            self.err = exc
            try:
                self.ring.hdr.set(G_ERROR, 1)
            except Exception:
                pass
            if not (isinstance(exc, HopAborted) and self._stop.is_set()):
                self.log("[g90 tx %s] helper thread failed: %r" % (self.name, exc))

    def _transfer(self, seq: int, tensors: List[Any], fwd_event: Any, ts_ns: int) -> None:
        import torch

        hdr = self.ring.hdr
        s = slot_of(seq, self.nslots)
        waited = wait_until(lambda: tx_slot_free(hdr.slot_get(s, S_CONSUMED_SEQ), seq, self.nslots),
                            self.cfg.timeout_s, self.cfg.poll_s, "free host slot %d (seq %d)" % (s, seq),
                            hdr, self._stop)
        n_tokens = int(tensors[0].shape[0]) if tensors else 0
        key_nbytes = [t.numel() * t.element_size() for t in tensors]
        offs, total, pieces = piece_plan(n_tokens, key_nbytes, self.npieces)
        if total > self.slot_bytes:
            raise HopError("seq %d payload %d B exceeds host slot %d B" % (seq, total, self.slot_bytes))
        hdr.tx_publish(s, seq, n_tokens, key_nbytes, ts_ns)
        base = HEADER_BYTES + s * self.slot_bytes
        u8 = self.ring.u8
        events = []
        t0 = time.perf_counter()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(fwd_event)
            for (k, b0, b1) in pieces:
                src = tensors[k].view(torch.uint8).reshape(-1)[b0:b1]
                dst = u8[base + offs[k] + b0: base + offs[k] + b1]
                dst.copy_(src, non_blocking=True)  # one cudaMemcpyAsync D2H (same dtype, contiguous)
                ev = torch.cuda.Event(blocking=True)
                ev.record(self.stream)
                events.append(ev)
        for i, ev in enumerate(events):
            ev.synchronize()  # GIL released; the copy engine keeps running the later pieces
            hdr.slot_set(s, S_PIECES_READY, i + 1)
        copy_s = time.perf_counter() - t0
        del tensors  # drops this frame's reference only; _run's `item` tuple keeps the payload alive until the
        #              next pop (at most one extra step's source blocks resident; harmless)
        self.stats.add(total, copy_s, waited)
        if self.stats.n <= self.cfg.log_first or self.stats.n % self.cfg.log_every == 0:
            self.log("[g90 tx %s] seq=%d slot=%d n_tokens=%d bytes=%d pieces=%d d2h=%.2fms slot_wait=%.2fms | %s"
                     % (self.name, seq, s, n_tokens, total, len(pieces), copy_s * 1e3, waited * 1e3,
                        self.stats.line()))

    def close(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        self._thread.join(timeout=2.0)


class CeRecvHandle:
    """The `Handle` the worker hands to AsyncIntermediateTensors: wait() makes the current
    (compute) stream wait for the landing event; mark_consumed() is called by the runner
    right after its copy_ out of the landing views."""

    def __init__(self, rx: "CeReceiver", seq: int, expect_tokens: int) -> None:
        self.rx, self.seq, self.expect_tokens = rx, seq, expect_tokens
        self._event: Optional[Any] = None
        self._done = False

    def wait(self) -> None:
        import torch

        if self._done:
            return
        ev, n_tokens, waited = self.rx.wait_ready(self.seq)
        if n_tokens != self.expect_tokens:
            raise HopError("seq %d: shm header says %d tokens, gloo metadata says %d"
                           % (self.seq, n_tokens, self.expect_tokens))
        torch.cuda.current_stream().wait_event(ev)
        self._event = ev
        self._done = True
        self.rx.main_wait_s += waited

    def is_completed(self) -> bool:
        return self._done and self._event is not None and self._event.query()

    def mark_consumed(self) -> None:
        import torch

        if not self._done:
            self.wait()
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        self.rx.mark_consumed(self.seq, ev)


class CeReceiver:
    """Receiver half of one hop: a helper thread that lands each step's payload into the
    device landing ring as soon as the sender's pieces are ready."""

    def __init__(self, ring: _SharedRing, device: Any, cfg: CeConfig, landing: List[Any], keys: List[str],
                 name: str, log: Callable[[str], None]) -> None:
        import torch

        self.ring, self.device, self.cfg, self.landing, self.keys = ring, device, cfg, landing, keys
        self.name, self.log = name, log
        self.nslots, self.slot_bytes, self.npieces = ring.hdr.validate(ring.hdr.get(G_NONCE))
        self.nlanding = int(landing[0].shape[0]) if landing else cfg.landing
        self.stream = torch.cuda.Stream(device=device)
        self._cv = threading.Condition()
        self._ready: Dict[int, Tuple[Any, int]] = {}
        self._consumed: Dict[int, Any] = {}
        self._expected = 0  # highest seq announced by take(); wakes an idle helper early
        self._stop = threading.Event()
        self.err: Optional[BaseException] = None
        self.stats = _Stats()
        self.main_wait_s = 0.0
        self._thread = threading.Thread(target=self._run, name="g90-rx-" + name, daemon=True)
        self._thread.start()

    # --- main-thread API ---
    def take(self, seq: int, metas: Sequence[Tuple[str, Any]]) -> Tuple[List[Any], CeRecvHandle]:
        """Landing views for step `seq` given the gloo metadata [(key, TensorMetadata)]
        in dict order; no waiting here, the handle waits lazily."""
        if self.err is not None:
            raise HopError("copy-engine receiver %s failed earlier: %r" % (self.name, self.err))
        with self._cv:
            if seq > self._expected:
                self._expected = seq
                self._cv.notify_all()
        if [k for k, _ in metas] != self.keys:
            raise HopError("PP dict keys %r do not match the persistent buffer keys %r"
                           % ([k for k, _ in metas], self.keys))
        ls = (seq - 1) % self.nlanding
        n_tokens = int(metas[0][1].size[0]) if metas else 0
        views = []
        for (key, meta), land in zip(metas, self.landing):
            size = tuple(meta.size)
            if size[0] != n_tokens or size[1:] != tuple(land.shape[2:]) or meta.dtype != land.dtype:
                raise HopError("seq %d key %s: metadata %s/%s does not fit landing %s/%s"
                               % (seq, key, size, meta.dtype, tuple(land.shape), land.dtype))
            if n_tokens > land.shape[1]:
                raise HopError("seq %d: %d tokens exceed the landing ring (%d)" % (seq, n_tokens, land.shape[1]))
            views.append(land[ls, :n_tokens])
        return views, CeRecvHandle(self, seq, n_tokens)

    def wait_ready(self, seq: int) -> Tuple[Any, int, float]:
        t0 = time.monotonic()
        with self._cv:
            while seq not in self._ready:
                if self.err is not None:
                    raise HopError("copy-engine receiver %s failed: %r" % (self.name, self.err))
                if time.monotonic() - t0 > self.cfg.timeout_s:
                    raise HopTimeout("main thread timed out waiting for seq %d" % seq)
                self._cv.wait(0.05)
            ev, n_tokens = self._ready.pop(seq)
        return ev, n_tokens, time.monotonic() - t0

    def mark_consumed(self, seq: int, event: Any) -> None:
        with self._cv:
            self._consumed[seq] = event
            self._cv.notify_all()

    # --- helper thread ---
    def _run(self) -> None:
        import torch

        torch.cuda.set_device(self.device)
        seq = 0
        try:
            with torch.inference_mode():
                while not self._stop.is_set():
                    seq += 1
                    self._land(seq)
        except BaseException as exc:  # noqa: BLE001
            self.err = exc
            try:
                self.ring.hdr.set(G_ERROR, 1)
            except Exception:
                pass
            with self._cv:
                self._cv.notify_all()
            if not (isinstance(exc, HopAborted) and self._stop.is_set()):
                self.log("[g90 rx %s] helper thread failed: %r" % (self.name, exc))

    def _wait_consumed(self, seq: int) -> Any:
        t0 = time.monotonic()
        with self._cv:
            while seq not in self._consumed:
                if self._stop.is_set():
                    raise HopAborted("shutdown")
                if time.monotonic() - t0 > self.cfg.timeout_s:
                    raise HopTimeout("landing slot of seq %d never consumed" % seq)
                self._cv.wait(0.05)
            return self._consumed.pop(seq)

    def _idle_sleep(self, seq: int, dt: float) -> None:
        """Sleep between polls for the next head. Right after a step (dt < 1 ms) poll fast; later, idle
        sleeps wait on the condition variable so take(seq) or close() wake the helper at once. Once the
        main thread has announced the step, poll at <= 1 ms: the sender's first piece is >= 8 ms away,
        so 50 us polls would only contend for the GIL with input prep (review E minor 4)."""
        if dt < 1e-3:
            time.sleep(self.cfg.poll_s)
            return
        with self._cv:
            if self._expected < seq and not self._stop.is_set():
                self._cv.wait(dt)
                return
        time.sleep(min(dt, 1e-3))

    def _land(self, seq: int) -> None:
        import torch

        hdr = self.ring.hdr
        s = slot_of(seq, self.nslots)
        ls = (seq - 1) % self.nlanding
        # Untimed: decode-only or idle periods may last longer than cfg.timeout_s (review B2).
        waited = wait_next_head(lambda: hdr.slot_get(s, S_HEAD_SEQ) == seq, "head_seq %d in host slot %d" % (seq, s),
                                hdr, self._stop, self.cfg.poll_s, sleep=lambda dt: self._idle_sleep(seq, dt))
        n_tokens, key_nbytes, ts_ns = hdr.rx_read_meta(s)
        if len(key_nbytes) != len(self.landing):
            raise HopError("seq %d: sender shipped %d keys, landing has %d" % (seq, len(key_nbytes), len(self.landing)))
        offs, total, pieces = piece_plan(n_tokens, key_nbytes, self.npieces)
        base = HEADER_BYTES + s * self.slot_bytes
        u8 = self.ring.u8
        t0 = time.perf_counter()
        with torch.cuda.stream(self.stream):
            if seq > self.nlanding:
                # The compute stream must have copied out of this landing slot (seq - nlanding).
                self.stream.wait_event(self._wait_consumed(seq - self.nlanding))
            for i, (k, b0, b1) in enumerate(pieces):
                wait_until(lambda: hdr.slot_get(s, S_PIECES_READY) >= i + 1, self.cfg.timeout_s, self.cfg.poll_s,
                           "piece %d of seq %d" % (i, seq), hdr, self._stop)
                land = self.landing[k]
                if land[ls].numel() * land.element_size() < b1:
                    raise HopError("seq %d key %d: %d B exceeds landing slot" % (seq, k, b1))
                dst = land[ls].view(torch.uint8).reshape(-1)[b0:b1]
                src = u8[base + offs[k] + b0: base + offs[k] + b1]
                dst.copy_(src, non_blocking=True)  # one cudaMemcpyAsync H2D
            ev = torch.cuda.Event(blocking=True)
            ev.record(self.stream)
        with self._cv:
            self._ready[seq] = (ev, n_tokens)
            self._cv.notify_all()
        ev.synchronize()  # H2D physically done -> the host slot may be rewritten by the sender
        hdr.slot_set(s, S_CONSUMED_SEQ, seq)
        copy_s = time.perf_counter() - t0
        self.stats.add(total, copy_s, waited)
        if self.stats.n <= self.cfg.log_first or self.stats.n % self.cfg.log_every == 0:
            self.log("[g90 rx %s] seq=%d slot=%d landing=%d n_tokens=%d bytes=%d pieces=%d h2d=%.2fms "
                     "head_wait=%.2fms hop=%.2fms main_wait_total=%.1fms | %s"
                     % (self.name, seq, s, ls, n_tokens, total, len(pieces), copy_s * 1e3, waited * 1e3,
                        (time.time_ns() - ts_ns) / 1e6, self.main_wait_s * 1e3, self.stats.line()))

    def close(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        self._thread.join(timeout=2.0)


class _GpuStats:
    """Copy timing from CUDA timing events, harvested when complete (never waits)."""

    def __init__(self) -> None:
        self.n, self.bytes, self.copy_ms = 0, 0, 0.0
        self._pending: collections.deque = collections.deque()

    def add(self, seq: int, nbytes: int, t0: Any, t1: Any, keep: Any = None) -> None:
        self._pending.append((seq, nbytes, t0, t1, keep))

    def harvest(self) -> List[Tuple[int, int, float]]:
        done = []
        while self._pending and self._pending[0][3].query():
            seq, nbytes, t0, t1, _keep = self._pending.popleft()  # _keep (payload refs) released here
            ms = t0.elapsed_time(t1)
            self.n += 1
            self.bytes += nbytes
            self.copy_ms += ms
            done.append((seq, nbytes, ms))
        return done

    def line(self) -> str:
        n = max(self.n, 1)
        gbps = self.bytes / (self.copy_ms * 1e-3) / 1e9 if self.copy_ms > 0 else 0.0
        return "n=%d avg_bytes=%.1fMiB avg_copy=%.2fms (%.2f GB/s)" % (self.n, self.bytes / n / 2**20, self.copy_ms / n, gbps)


class CeSenderGpu:
    """v2 sender: submit() (main thread, where the NCCL isend was) enqueues on the copy stream: wait for the forward,
    wait until the receiver's GPU marked the host slot CONSUMED (seq - nslots), D2H each piece, write READY after each
    piece. No helper thread, no host wait. The payload tensors stay referenced until the copy stream passed them."""

    def __init__(self, ring: "_SharedRing", device: Any, cfg: CeConfig, name: str, log: Callable[[str], None]) -> None:
        import torch

        self.ring, self.device, self.cfg, self.name, self.log = ring, device, cfg, name, log
        self.nslots, self.slot_bytes, self.npieces = ring.hdr.validate(ring.hdr.get(G_NONCE))
        if self.npieces > READY_STRIDE:
            raise HopError("pieces %d > %d" % (self.npieces, READY_STRIDE))
        self.stream = torch.cuda.Stream(device=device)
        self.ops = StreamMemOps.get()
        self.base_ptr = ring.u8.data_ptr()  # UVA: the registered host mapping is also the device address
        self.err: Optional[BaseException] = None
        self.stats = _GpuStats()
        self._q: List[Any] = []  # compatibility with v1 callers that look at tx._q

    def submit(self, seq: int, tensors: Sequence[Any]) -> None:
        import torch

        tensors = [t.contiguous() for t in tensors]
        fwd = torch.cuda.Event()
        fwd.record(torch.cuda.current_stream())
        s = slot_of(seq, self.nslots)
        n_tokens = int(tensors[0].shape[0]) if tensors else 0
        key_nbytes = [t.numel() * t.element_size() for t in tensors]
        offs, total, pieces = piece_plan(n_tokens, key_nbytes, self.npieces)
        if total > self.slot_bytes:
            raise HopError("seq %d payload %d B exceeds host slot %d B" % (seq, total, self.slot_bytes))
        base = HEADER_BYTES + s * self.slot_bytes
        u8 = self.ring.u8
        # diagnostics only (v2 receivers take n_tokens from the gloo metadata): head/meta/ts of the slot
        self.ring.hdr.tx_publish(s, seq, n_tokens, key_nbytes, time.time_ns())
        t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(fwd)
            self.ops.wait_geq(self.stream, self.base_ptr + consumed_off(s), seq - self.nslots)
            t0.record(self.stream)
            for i, (k, b0, b1) in enumerate(pieces):
                src = tensors[k].view(torch.uint8).reshape(-1)[b0:b1]
                dst = u8[base + offs[k] + b0: base + offs[k] + b1]
                dst.copy_(src, non_blocking=True)  # one cudaMemcpyAsync D2H into the pinned host slot
                self.ops.write(self.stream, self.base_ptr + ready_off(s), seq * READY_STRIDE + i + 1)
            t1.record(self.stream)
        self.stats.add(seq, total, t0, t1, keep=tensors)
        for dseq, nbytes, ms in self.stats.harvest():
            if self.stats.n <= self.cfg.log_first or self.stats.n % self.cfg.log_every == 0:
                self.log("[g90v2 tx %s] seq=%d bytes=%d d2h=%.2fms | %s" % (self.name, dseq, nbytes, ms, self.stats.line()))

    def close(self) -> None:
        pass


class CeRecvHandleGpu:
    """The `Handle` for AsyncIntermediateTensors: wait() makes the current (compute) stream wait on the landing event
    (a normal CUDA event recorded at take() time, i.e. before this wait: CUDA-visible ordering)."""

    def __init__(self, rx: "CeReceiverGpu", seq: int, landed: Any) -> None:
        self.rx, self.seq, self.landed = rx, seq, landed
        self._done = False

    def wait(self) -> None:
        import torch

        if not self._done:
            torch.cuda.current_stream().wait_event(self.landed)
            self._done = True

    def is_completed(self) -> bool:
        return self._done and self.landed.query()

    def mark_consumed(self) -> None:
        import torch

        if not self._done:
            self.wait()
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        self.rx._consumed[self.seq] = ev


class CeReceiverGpu:
    """v2 receiver: take() (main thread, after the gloo metadata) enqueues on the copy stream: wait until the compute
    stream released this landing slot (event), then per piece wait for the sender GPU's READY flag and H2D it, then
    write CONSUMED (the sender may reuse the host slot) and record the landing event. No helper thread, no host wait."""

    def __init__(self, ring: "_SharedRing", device: Any, cfg: CeConfig, landing: List[Any], keys: List[str],
                 name: str, log: Callable[[str], None]) -> None:
        import torch

        self.ring, self.device, self.cfg, self.landing, self.keys = ring, device, cfg, landing, keys
        self.name, self.log = name, log
        self.nslots, self.slot_bytes, self.npieces = ring.hdr.validate(ring.hdr.get(G_NONCE))
        self.nlanding = int(landing[0].shape[0]) if landing else cfg.landing
        self.stream = torch.cuda.Stream(device=device)
        self.ops = StreamMemOps.get()
        self.base_ptr = ring.u8.data_ptr()
        self.err: Optional[BaseException] = None
        self.stats = _GpuStats()
        self.main_wait_s = 0.0
        self._consumed: Dict[int, Any] = {}

    def take(self, seq: int, metas: Sequence[Tuple[str, Any]]) -> Tuple[List[Any], CeRecvHandleGpu]:
        import torch

        if [k for k, _ in metas] != self.keys:
            raise HopError("PP dict keys %r do not match the persistent buffer keys %r"
                           % ([k for k, _ in metas], self.keys))
        ls = (seq - 1) % self.nlanding
        n_tokens = int(metas[0][1].size[0]) if metas else 0
        views, key_nbytes = [], []
        for (key, meta), land in zip(metas, self.landing):
            size = tuple(meta.size)
            if size[0] != n_tokens or size[1:] != tuple(land.shape[2:]) or meta.dtype != land.dtype:
                raise HopError("seq %d key %s: metadata %s/%s does not fit landing %s/%s"
                               % (seq, key, size, meta.dtype, tuple(land.shape), land.dtype))
            if n_tokens > land.shape[1]:
                raise HopError("seq %d: %d tokens exceed the landing ring (%d)" % (seq, n_tokens, land.shape[1]))
            views.append(land[ls, :n_tokens])
            numel = 1
            for d in size:
                numel *= int(d)
            key_nbytes.append(numel * land.element_size())
        offs, total, pieces = piece_plan(n_tokens, key_nbytes, self.npieces)
        if total > self.slot_bytes:
            raise HopError("seq %d payload %d B exceeds host slot %d B" % (seq, total, self.slot_bytes))
        s = slot_of(seq, self.nslots)
        base = HEADER_BYTES + s * self.slot_bytes
        u8 = self.ring.u8
        landed = torch.cuda.Event()
        t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.stream):
            if seq > self.nlanding:
                ev = self._consumed.pop(seq - self.nlanding, None)
                if ev is None:
                    raise HopError("landing slot of seq %d was never released (mark_consumed missing)" % (seq - self.nlanding))
                self.stream.wait_event(ev)
            for i, (k, b0, b1) in enumerate(pieces):
                self.ops.wait_geq(self.stream, self.base_ptr + ready_off(s), seq * READY_STRIDE + i + 1)
                if i == 0:
                    t0.record(self.stream)
                land = self.landing[k]
                if land[ls].numel() * land.element_size() < b1:
                    raise HopError("seq %d key %d: %d B exceeds landing slot" % (seq, k, b1))
                dst = land[ls].view(torch.uint8).reshape(-1)[b0:b1]
                src = u8[base + offs[k] + b0: base + offs[k] + b1]
                dst.copy_(src, non_blocking=True)  # one cudaMemcpyAsync H2D
            if not pieces:
                t0.record(self.stream)
            self.ops.write(self.stream, self.base_ptr + consumed_off(s), seq)
            t1.record(self.stream)
            landed.record(self.stream)
        self.stats.add(seq, total, t0, t1)
        for dseq, nbytes, ms in self.stats.harvest():
            if self.stats.n <= self.cfg.log_first or self.stats.n % self.cfg.log_every == 0:
                self.log("[g90v2 rx %s] seq=%d bytes=%d h2d=%.2fms | %s" % (self.name, dseq, nbytes, ms, self.stats.line()))
        return views, CeRecvHandleGpu(self, seq, landed)

    def close(self) -> None:
        pass


def poison_flags(ring: "_SharedRing") -> None:
    """Release every GPU waiter on this ring (shutdown): READY/CONSUMED far ahead, by host stores."""
    try:
        import torch

        ring.u8[FLAGS_BYTE_OFF: FLAGS_BYTE_OFF + 128].view(torch.int32).fill_(POISON)  # CPU stores into pinned memory
    except Exception:
        pass


def make_landing(persistent: Dict[str, Any], nlanding: int, device: Any) -> Tuple[List[str], List[Any], int]:
    """Device landing ring shaped like the runner's persistent PP buffers:
    one [nlanding, max_tokens, ...] tensor per key. Returns (keys, tensors, slot_bytes)."""
    import torch

    keys, tensors, row_bytes = [], [], []
    max_tokens = None
    for key, t in persistent.items():
        if max_tokens is None:
            max_tokens = int(t.shape[0])
        if int(t.shape[0]) != max_tokens:
            raise HopError("persistent PP buffers disagree on max_tokens (%s)" % key)
        keys.append(key)
        tensors.append(torch.empty((nlanding,) + tuple(t.shape), dtype=t.dtype, device=device))
        row_bytes.append(t[0].numel() * t.element_size())
    if max_tokens is None:
        raise HopError("empty persistent PP buffer dict")
    return keys, tensors, slot_bytes_for(max_tokens, row_bytes)


class CeHopTransport:
    """Both halves for one PP rank: `rx` (from rank-1) unless first rank, `tx` (to rank+1)
    unless last rank. Construction is collective over the PP group (uses the gloo
    send_obj/recv_obj callables in a fixed order: every rank first creates and announces its
    receive ring to rank-1, then opens the ring announced by rank+1, acks that to rank+1, and
    finally takes rank-1's ack and unlinks its own ring file. The mappings stay valid, so a
    SIGKILLed worker can never leave a 0.5 GiB file in /dev/shm. With blocking p2p the chain
    unwinds from the last rank; no cycle.)"""

    def __init__(self, device: Any, pp_rank: int, pp_world: int, persistent: Optional[Dict[str, Any]],
                 cfg: CeConfig, send_obj: Callable[[Any, int], None], recv_obj: Callable[[int], Any],
                 log: Callable[[str], None] = _log.info, tag: str = "") -> None:
        self.device, self.pp_rank, self.pp_world, self.cfg, self.log = device, pp_rank, pp_world, cfg, log
        self.rx: Optional[CeReceiver] = None
        self.tx: Optional[CeSender] = None
        self._rings: List[_SharedRing] = []
        self.tx_seq = 0
        self.rx_seq = 0
        try:
            self._setup(persistent, send_obj, recv_obj, tag)
        except BaseException:
            # Stop helper threads, unregister and unlink every ring created so far (review E minor 3), then
            # re-raise: a failed setup never leaves a 0.5 GiB file in /dev/shm.
            self.close()
            raise

    def _setup(self, persistent: Optional[Dict[str, Any]], send_obj: Callable[[Any, int], None],
               recv_obj: Callable[[int], Any], tag: str) -> None:
        device, pp_rank, pp_world, cfg, log = self.device, self.pp_rank, self.pp_world, self.cfg, self.log
        tag = tag or ("%d-" % os.getppid())
        if pp_rank > 0:
            if persistent is None:
                raise HopError("non-first rank needs the runner's persistent PP buffers")
            keys, landing, slot_bytes = make_landing(persistent, cfg.landing, device)
            nbytes = ring_bytes(cfg.nslots, slot_bytes)
            free = shutil.disk_usage(cfg.directory).free
            if free < nbytes + (64 << 20):
                raise HopError("%s has %d MiB free, ring needs %d MiB" % (cfg.directory, free >> 20, nbytes >> 20))
            nonce = secrets.randbits(62)
            path = os.path.join(cfg.directory, "glm53_g90_hop.%s%d-%d.%s" % (tag, pp_rank - 1, pp_rank, secrets.token_hex(4)))
            ring = _SharedRing(path, nbytes, create=True)
            self._rings.append(ring)
            rx_ring, rx_path = ring, path
            ring.hdr.init_creator(cfg.nslots, slot_bytes, cfg.npieces, nonce)
            name = "%d<-%d" % (pp_rank, pp_rank - 1)
            if cfg.mode == "gpu":
                self._memops_selftest(ring)
                self.rx = CeReceiverGpu(ring, device, cfg, landing, keys, name, log)
            else:
                self.rx = CeReceiver(ring, device, cfg, landing, keys, name, log)
            send_obj({"g90": VERSION, "path": path, "nbytes": nbytes, "nonce": nonce, "keys": list(keys)}, pp_rank - 1)
            log("[g90 rank%d] rx ring %s: %d slots x %.1f MiB, landing %d x %.1f MiB on %s, keys=%s, pinned=%s"
                % (pp_rank, path, cfg.nslots, slot_bytes / 2**20, cfg.landing, slot_bytes / 2**20, device,
                   keys, ring.u8.is_pinned()))
        if pp_rank < pp_world - 1:
            info = recv_obj(pp_rank + 1)
            if not isinstance(info, dict) or info.get("g90") != VERSION:
                raise HopError("rank %d: unexpected ring announcement from rank %d: %r" % (pp_rank, pp_rank + 1, info))
            ring = _SharedRing(info["path"], int(info["nbytes"]), create=False)
            self._rings.append(ring)
            ring.hdr.validate(int(info["nonce"]))
            self.peer_keys = list(info["keys"])  # the receiver's landing order, for positional senders
            name = "%d->%d" % (pp_rank, pp_rank + 1)
            if cfg.mode == "gpu":
                self._memops_selftest(ring)
                self.tx = CeSenderGpu(ring, device, cfg, name, log)
            else:
                self.tx = CeSender(ring, device, cfg, name, log)
            log("[g90 rank%d] tx ring %s opened (%d slots x %.1f MiB, %d pieces), pinned=%s"
                % (pp_rank, info["path"], self.tx.nslots, self.tx.slot_bytes / 2**20, self.tx.npieces,
                   ring.u8.is_pinned()))
            send_obj({"g90ack": VERSION, "path": info["path"]}, pp_rank + 1)
        if pp_rank > 0:
            ack = recv_obj(pp_rank - 1)
            if not isinstance(ack, dict) or ack.get("g90ack") != VERSION or ack.get("path") != rx_path:
                raise HopError("rank %d: unexpected ring ack from rank %d: %r" % (pp_rank, pp_rank - 1, ack))
            os.unlink(rx_path)       # both sides hold the mapping; the name is no longer needed
            rx_ring.creator = False  # close() must not unlink it again
            log("[g90 rank%d] rx ring mapped by rank %d; file unlinked" % (pp_rank, pp_rank - 1))
        log("[g90 rank%d] copy-engine hop ready: %s" % (pp_rank, cfg.describe()))

    def _memops_selftest(self, ring: "_SharedRing") -> None:
        """v2: the stream memory operations must work on this device against this host mapping (spare header word
        at byte 384, outside the flag array)."""
        import torch

        StreamMemOps.get().selftest(self.device, ring.u8[384:388].view(torch.int32))

    def next_tx_seq(self) -> int:
        self.tx_seq += 1
        return self.tx_seq

    def next_rx_seq(self) -> int:
        self.rx_seq += 1
        return self.rx_seq

    def close(self) -> None:
        for half in (self.tx, self.rx):
            if half is not None:
                try:
                    half.close()
                except Exception as exc:  # pragma: no cover
                    self.log("[g90] close failed: %r" % exc)
        if self.cfg.mode == "gpu":
            for ring in self._rings:
                poison_flags(ring)  # a copy stream parked on a flag must not keep the context alive
        for ring in self._rings:
            try:
                ring.close()
            except Exception as exc:  # pragma: no cover
                self.log("[g90] ring close failed: %r" % exc)
        self._rings = []
        self.tx = self.rx = None
