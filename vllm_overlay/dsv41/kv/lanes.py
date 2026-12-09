# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 kv lanes: ``PacedCopyBackend(DmaCopyBackend)``, the RAM tier's copy backend.

dsv41 neon-kv-fullduplex: dedicated ``_evict_stream`` (GPU -> CPU D2H) paired with ``_load_stream``
(CPU -> GPU H2D) for full-duplex PCIe DMA during P evict+load swaps:
  - Disjoint loads start immediately on ``_load_stream`` in parallel with evict D2H.
  - Overlapping GPU blocks (evicted and reloaded in the same P) are wave-pipelined so load wave k
    runs H2D on ``_load_stream`` as soon as evict wave k completes on ``_evict_stream``, overlapping
    with evict wave k+1 D2H (both during B0w pacing and during bulk ``flush_critical()`` at fence).
  - Pre-copy (``store`` lane) runs only when both critical lanes (``evict`` and ``load``) are idle.
"""

from __future__ import annotations

import collections

import torch

from vllm.v1.simple_kv_offload.copy_backend import DmaCopyBackend
from vllm.v1.simple_kv_offload.cuda_mem_ops import (
    CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
    BatchMemcpyParams,
    build_params,
    copy_blocks,
)

# Upper bound on blocks per wave when pipelining overlapping evict+load pairs
# (~64 blocks * 92 KB = ~5.9 MB = ~3.5 ms/wave on PCIe Gen2 x4).
_MAX_WAVE_BLOCKS = 64


class _Transfer:
    """dsv41 KVOX2: one paced copy (block lists, params) cut into chunks the host issues one at a time."""

    __slots__ = ("src", "dst", "params", "chunk", "start", "dep", "pos", "done")

    def __init__(self, src, dst, params, chunk: int, start, dep=None) -> None:
        self.src, self.dst, self.params, self.chunk, self.start, self.dep = (
            src,
            dst,
            params,
            chunk,
            start,
            dep,
        )
        self.pos = 0  # blocks issued so far
        self.done = None  # event of the last chunk, once every chunk is issued

    def query(self) -> bool:
        return self.done is not None and self.done.query()


class _CompositeTransfer:
    """dsv41 neon-kv-fullduplex: FIFO group of wave transfers on a single stream.

    Because every constituent transfer runs on the same CUDA stream in issue order,
    completion of the last transfer guarantees completion of the whole logical copy.
    """

    __slots__ = ("transfers",)

    def __init__(self, transfers: list[_Transfer]) -> None:
        assert transfers
        self.transfers = transfers

    @property
    def done(self):
        return self.transfers[-1].done

    def query(self) -> bool:
        return self.transfers[-1].query()


class _Lane:
    """dsv41 KVOX2: a paced stream: its queued transfers (FIFO) and the one chunk it has in flight."""

    def __init__(self, stream) -> None:
        self.stream = stream
        self.q: collections.deque = collections.deque()  # transfers with chunks not yet issued
        self.ev = None  # event of the last issued chunk
        self.t_next = 0.0

    def busy(self) -> bool:
        if self.ev is not None and self.ev.query():
            self.ev = None
        return self.ev is not None

    def front_ready(self) -> bool:
        """Whether the head transfer's cross-lane dependency (if any) has its completion event recorded."""
        if not self.q:
            return False
        t = self.q[0]
        if t.pos > 0 or t.dep is None:
            return True
        if isinstance(t.dep, (_Transfer, _CompositeTransfer)):
            return t.dep.done is not None
        return True

    def issue_one(self, rest: bool = False) -> None:
        t = self.q[0]
        i, j = t.pos, len(t.src) if rest else t.pos + t.chunk
        if i == 0 and t.dep is not None:
            dep_ev = t.dep.done if isinstance(t.dep, (_Transfer, _CompositeTransfer)) else t.dep
            assert dep_ev is not None, (
                "dsv41 neon-kv-fullduplex: transfer issued before its dependency event was recorded"
            )
            self.stream.wait_event(dep_ev)
        if t.start is not None:  # dsv41 KVOX3: None = no device-side dependency (evict_nowait)
            self.stream.wait_event(t.start)  # ordered after the compute work queued at the transfer's entry
        copy_blocks(t.src[i:j], t.dst[i:j], t.params)
        ev = torch.Event()
        ev.record(self.stream)
        self.ev = ev
        t.pos = min(j, len(t.src))
        if t.pos >= len(t.src):
            t.done = ev
            self.q.popleft()


class PacedCopyBackend(DmaCopyBackend):
    """Upstream's cuMemcpyBatchAsync backend plus the RAM tier's main-thread copies: sync loads, full-duplex
    evict/load lanes (``evict`` D2H stream + ``load`` H2D stream) and background pre-copy (``store`` stream)."""

    def __init__(self) -> None:
        super().__init__()
        # dsv41 neon-kv-fullduplex: dedicated GPU->CPU evict stream & params (built on first capture)
        self._evict_stream: torch.cuda.Stream | None = None
        self._evict_params: BatchMemcpyParams | None = None
        self._load_stream_order_params: BatchMemcpyParams | None = None
        self._gpu_caches: dict[str, torch.Tensor] | None = None
        self._cpu_caches: dict[str, torch.Tensor] | None = None
        self._device: torch.device | None = None
        self._last_evict_transfer: _Transfer | None = None

    def init(
        self,
        gpu_caches: dict[str, torch.Tensor],
        cpu_caches: dict[str, torch.Tensor],
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
    ) -> None:
        super().init(gpu_caches, cpu_caches, device, load_stream, store_stream)
        self._gpu_caches = gpu_caches
        self._cpu_caches = cpu_caches
        self._device = device

    def copy_now(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        after: torch.cuda.Stream,
    ) -> torch.Event:
        """dsv41 KVO: a load issued on the calling thread, ordered after
        the work already queued on ``after``; returns its completion event."""
        assert self._load_params is not None and self._load_stream is not None
        # dsv41 KVOX2 / neon-kv-fullduplex: never ahead of queued paced chunks on load or evict lanes
        assert not self.lane_pending("load") and not self.lane_pending("evict"), (
            "dsv41 1101 KVOX2: a sync load ahead of queued paced chunks"
        )
        if self._lanes is not None:
            ev_lane = self._lanes.get("evict")
            if ev_lane is not None and ev_lane.ev is not None and not ev_lane.ev.query():
                self._load_stream.wait_event(ev_lane.ev)
        start = torch.Event()
        start.record(after)
        self._load_stream.wait_event(start)
        copy_blocks(src_blocks, dst_blocks, self._load_params)
        done = torch.Event()
        done.record(self._load_stream)
        return done

    # ------------------------------------------------------------------
    # dsv41 KVOX2 / neon-kv-fullduplex: paced chunked full-duplex copies
    # ------------------------------------------------------------------
    _lanes: "dict[str, _Lane] | None" = None

    def lanes_setup(self) -> None:
        if self._lanes is None:
            assert self._load_stream is not None and self._store_stream is not None
            if self._evict_stream is None:
                if isinstance(self._load_stream, torch.cuda.Stream):
                    low_pri, _ = torch.cuda.Stream.priority_range()
                    try:
                        self._evict_stream = torch.cuda.Stream(
                            device=self._device, priority=low_pri
                        )
                    except TypeError:
                        self._evict_stream = torch.cuda.Stream(priority=low_pri)
                else:
                    self._evict_stream = self._load_stream
            self._lanes = {
                "evict": _Lane(self._evict_stream),
                "load": _Lane(self._load_stream),
                "store": _Lane(self._store_stream),
            }

    def _ensure_evict_params(self) -> BatchMemcpyParams:
        if self._evict_params is None:
            assert self._gpu_caches is not None and self._cpu_caches is not None
            assert self._evict_stream is not None
            self._evict_params = build_params(
                self._gpu_caches,
                self._cpu_caches,
                self._evict_stream,
                src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
            )
        return self._evict_params

    def _ensure_load_stream_order_params(self) -> BatchMemcpyParams:
        """H2D params with STREAM source access order (required when a CPU source block
        was just written by D2H evict on another stream, preventing driver early prefetch)."""
        if self._load_stream_order_params is None:
            assert self._gpu_caches is not None and self._cpu_caches is not None
            assert self._load_stream is not None
            self._load_stream_order_params = build_params(
                self._cpu_caches,
                self._gpu_caches,
                self._load_stream,
                src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
            )
        return self._load_stream_order_params

    def _active_evict_dep(self):
        """Return the active tail dependency on the evict lane (Transfer or Event), or None if idle."""
        if self._lanes is None:
            return None
        ev_lane = self._lanes["evict"]
        if ev_lane.q:
            return ev_lane.q[-1]
        if ev_lane.busy():
            return ev_lane.ev
        return None

    def paced_copy(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        kind: str,
        after: "torch.cuda.Stream | None",
        chunk_blocks: int,
    ) -> _Transfer:
        """Queue a paced copy ordered after the work queued on ``after`` now.  kind: "evict" (GPU->CPU, evict lane),
        "load" (CPU->GPU, load lane) or "precopy" (GPU->CPU, store lane).  Nothing is issued here (pump / flush);
        the returned transfer's query() is True once its last chunk completed.  dsv41 KVOX3: ``after`` None
        (evict_nowait) = the chunks wait on nothing; they may run while the current forward does."""
        assert self._lanes is not None and chunk_blocks > 0 and len(src_blocks) == len(dst_blocks) > 0
        dep = None
        if kind == "evict":
            params, lane = self._ensure_evict_params(), self._lanes["evict"]
        elif kind == "load":
            params, lane = self._load_params, self._lanes["load"]
            # Standalone load after any prior unfenced evict stays WAR-safe across streams.
            dep = self._active_evict_dep()
        elif kind == "precopy":
            params, lane = self._store_params, self._lanes["store"]
        else:
            raise ValueError(kind)
        assert params is not None
        start = None  # dsv41 KVOX3
        if after is not None:
            start = torch.Event()
            start.record(after)
        t = _Transfer(list(src_blocks), list(dst_blocks), params, chunk_blocks, start, dep=dep)
        lane.q.append(t)
        if kind == "evict":
            self._last_evict_transfer = t
        return t

    def paced_evict_and_load(
        self,
        evict_gpu_blocks: list[int],
        evict_cpu_blocks: list[int],
        load_cpu_blocks: list[int],
        load_gpu_blocks: list[int],
        evict_after: "torch.cuda.Stream | None",
        load_after: "torch.cuda.Stream | None",
        chunk_blocks: int,
    ) -> "tuple[_Transfer | _CompositeTransfer, _Transfer | _CompositeTransfer]":
        """dsv41 neon-kv-fullduplex: queue a P's evict (D2H) and early load (H2D) for full-duplex overlap
        with exact per-block WAR ordering across ``_evict_stream`` and ``_load_stream``."""
        assert self._lanes is not None and chunk_blocks > 0
        assert len(evict_gpu_blocks) == len(evict_cpu_blocks) > 0
        assert len(load_cpu_blocks) == len(load_gpu_blocks) > 0

        evict_params = self._ensure_evict_params()
        load_params = self._load_params
        assert load_params is not None

        prev_evict = self._active_evict_dep()
        evict_lane = self._lanes["evict"]
        load_lane = self._lanes["load"]

        evict_start = None
        if evict_after is not None:
            evict_start = torch.Event()
            evict_start.record(evict_after)
        load_start = None
        if load_after is not None:
            load_start = torch.Event()
            load_start.record(load_after)

        # Defensive RAW check: if a synthetic caller ever aliases a CPU block between evict and load,
        # serialize the whole load after the whole evict with STREAM source access order so CUDA
        # cannot prefetch the CPU source before the cross-stream wait_event(te.done) completes.
        if set(evict_cpu_blocks) & set(load_cpu_blocks):
            alias_load_params = self._ensure_load_stream_order_params()
            te = _Transfer(
                list(evict_gpu_blocks), list(evict_cpu_blocks), evict_params, chunk_blocks, evict_start
            )
            tl = _Transfer(
                list(load_cpu_blocks), list(load_gpu_blocks), alias_load_params, chunk_blocks, load_start, dep=te
            )
            evict_lane.q.append(te)
            load_lane.q.append(tl)
            self._last_evict_transfer = te
            return te, tl

        overlap_gpu = set(evict_gpu_blocks) & set(load_gpu_blocks)
        load_by_gpu: dict[int, list[int]] = {}
        disjoint_load_cpu: list[int] = []
        disjoint_load_gpu: list[int] = []
        for c, g in zip(load_cpu_blocks, load_gpu_blocks):
            if g in overlap_gpu:
                load_by_gpu.setdefault(g, []).append(c)
            else:
                disjoint_load_cpu.append(c)
                disjoint_load_gpu.append(g)

        ov_ev_gpu: list[int] = []
        ov_ev_cpu: list[int] = []
        tail_ev_gpu: list[int] = []
        tail_ev_cpu: list[int] = []
        for g, c in zip(evict_gpu_blocks, evict_cpu_blocks):
            if g in overlap_gpu:
                ov_ev_gpu.append(g)
                ov_ev_cpu.append(c)
            else:
                tail_ev_gpu.append(g)
                tail_ev_cpu.append(c)

        evict_trs: list[_Transfer] = []
        load_trs: list[_Transfer] = []

        # 1) Disjoint loads start immediately on _load_stream in parallel with Evict Wave 0.
        if disjoint_load_cpu:
            tl0 = _Transfer(
                disjoint_load_cpu,
                disjoint_load_gpu,
                load_params,
                chunk_blocks,
                load_start,
                dep=prev_evict,
            )
            load_lane.q.append(tl0)
            load_trs.append(tl0)
            load_start = None  # FIFO _load_stream orders later waves after wave 0's wait

        # 2) Wave-pipeline overlapping evict/load blocks so H2D wave k overlaps D2H wave k+1.
        n_ov = len(ov_ev_gpu)
        if n_ov > 0:
            wave = (
                chunk_blocks
                if n_ov <= chunk_blocks
                else max(chunk_blocks, min(_MAX_WAVE_BLOCKS, (n_ov + 3) // 4))
            )
            for off in range(0, n_ov, wave):
                w_ev_g = ov_ev_gpu[off : off + wave]
                w_ev_c = ov_ev_cpu[off : off + wave]
                te = _Transfer(w_ev_g, w_ev_c, evict_params, chunk_blocks, evict_start)
                evict_start = None  # FIFO _evict_stream orders later waves after wave 0's wait
                evict_lane.q.append(te)
                evict_trs.append(te)
                self._last_evict_transfer = te

                w_ld_c: list[int] = []
                w_ld_g: list[int] = []
                for g in w_ev_g:
                    cs = load_by_gpu.pop(g, None)
                    if cs:
                        for c in cs:
                            w_ld_c.append(c)
                            w_ld_g.append(g)
                if w_ld_c:
                    tl = _Transfer(w_ld_c, w_ld_g, load_params, chunk_blocks, load_start, dep=te)
                    load_start = None
                    load_lane.q.append(tl)
                    load_trs.append(tl)

        # 3) Non-overlapping evicts trail after overlapping evicts (run in parallel with last load wave).
        if tail_ev_gpu:
            te_tail = _Transfer(tail_ev_gpu, tail_ev_cpu, evict_params, chunk_blocks, evict_start)
            evict_lane.q.append(te_tail)
            evict_trs.append(te_tail)
            self._last_evict_transfer = te_tail

        evict_out = evict_trs[0] if len(evict_trs) == 1 else _CompositeTransfer(evict_trs)
        load_out = load_trs[0] if len(load_trs) == 1 else _CompositeTransfer(load_trs)
        return evict_out, load_out

    def flush(self, name: str) -> None:
        """Issue everything queued on this lane now, each transfer's remainder as one batch."""
        if name == "load" and self.lane_pending("evict"):
            self.flush("evict")
        lane = self._lanes[name] if self._lanes is not None else None
        while lane is not None and lane.q:
            lane.issue_one(rest=True)

    def flush_critical(self) -> None:
        """dsv41 neon-kv-fullduplex: flush evict (D2H) first so every wave dependency event is recorded,
        then flush load (H2D) so overlapping load waves run concurrently with evict waves on the GPU."""
        self.flush("evict")
        self.flush("load")

    def lane_pending(self, name: str) -> bool:
        return self._lanes is not None and name in self._lanes and bool(self._lanes[name].q)

    def pump(self, now: float, precopy_gap_s: float) -> None:
        """Issue each critical lane's next chunk independently in parallel (evict D2H + load H2D) once its
        previous chunk is done; issue a pre-copy chunk only when BOTH critical lanes are idle."""
        lanes = self._lanes
        if lanes is None:
            return
        evict, load, store = lanes["evict"], lanes["load"], lanes["store"]
        evict_busy = evict.busy()
        if not evict_busy and evict.q:
            evict.issue_one()
            evict_busy = True
        load_busy = load.busy()
        if not load_busy and load.q and load.front_ready():
            load.issue_one()
            load_busy = True
        if evict_busy or load_busy or evict.q or load.q:
            return
        if store.q and not store.busy() and now >= store.t_next:
            store.issue_one()
            store.t_next = now + precopy_gap_s
