# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 kv worker: ``RamTierWorker(SimpleCPUOffloadWorker)``, the RAM tier's worker side.

Worker-facing RAM tier transfer handler; upstream ``v1/simple_kv_offload/worker.py`` carries only
the ``backend_cls`` seam (the class attribute and its one use in ``_init_cpu_mode``).  Production's connector values
are constants here (sync loads, evict-time stores, pre-copy, early load, evict_nowait, paced copies): every branch
those values never took is gone; the paced-copy chunk comes from ``DSV41_KV_CHUNK_BYTES``.

Device-side event/stream synchronization (dual-stream full-duplex D2H evict + H2D load):

  issue(metadata)  a P's entry on this rank, before B0w: D2H evict capture on the evict lane (no compute-stream
                   event except on the last PP rank) and H2D early load on the load lane (full-duplex overlapped
                   with per-wave WAR event waits for reused GPU blocks), pre-copy on the store lane (never fenced;
                   all at once with ``precopy_flush``), then one pump
  fence()          after B0w, before the P's zeroing / CoW / loads / forward: flush_critical() issues the rest of
                   the evict and load lanes, then the compute stream waits on each unfenced transfer's done event
  pump()           one chunk per critical lane in parallel (the nester's poll, a D's entry)

The runner reaches these through ``v1/worker/gpu/kv_connector.py`` (``ram_issue`` / ``ram_fence`` / ``ram_pump_fn``)
and the connector (``vllm.dsv41.kv.connector``).  A D -- also one nested in the P's B0w -- never issues and never
waits on the fence: no block a D writes was evicted by a P build whose copy may still be unfenced (the P's request
holds the block; once freed, K1 holds it until that P is processed), and a D zeroes only its own new blocks.  A D's
entry only pumps one chunk and never reads the connector metadata.

How the local code sits around upstream's (re-check these on every upstream sync):

  register_kv_caches  the PP position (and its ``evict_nowait on`` line) first, then upstream's
  _init_cpu_mode      wraps upstream's: the KVO line and bytes-per-block assignment before RAM initialization, then copy-lane setup.
  wait_for_save       returns when there is no store; otherwise upstream's, then the issued store event is pending
  overridden without calling upstream (the production branch only):
                      _resolve_num_cpu_blocks, bind_connector_metadata, start_load_kv, handle_preemptions
  copied from upstream (the local parts sit inside upstream's body):
                      get_finished (upstream cf5cea2d worker.py, lines 345-377: the load loop reports per event instead of
                      by request; the fence probe, captures and pre-copies are polled between the load and the store
                      loops), build_connector_worker_meta (lines 379-387: three tables, the local metadata type)
"""
import collections
import time

import torch

from vllm.dsv41 import config
from vllm.dsv41.kv.lanes import PacedCopyBackend, _CompositeTransfer, _Transfer
from vllm.dsv41.kv.metadata import RamTierMetadata, RamTierWorkerMetadata
from vllm.logger import init_logger
from vllm.v1.simple_kv_offload.copy_backend import DmaCopyBackend
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker

logger = init_logger(__name__)


KV_CHUNK_BYTES = 819200  # original DSV41_KV_CHUNK_BYTES


class RamTierWorker(SimpleCPUOffloadWorker):
    """Worker side of the RAM tier: entry issue, fence, pump and per-event completion reports."""

    backend_cls = PacedCopyBackend

    # dsv41 KVOX3: is this worker the last PP rank?  None = unknown (treated as last: the entry wait stays).
    # The last rank's DSpark propose() writes draft-layer KV AFTER the step's AsyncOutput was built
    # (model_runner.py: AsyncOutput before speculator.propose), so the scheduler can process the step, free the
    # request with fence (0, 0) and a P build can capture its last hashed block while propose() may still write
    # it; K1's "processed" does not cover that write.  Only the compute-stream entry event orders the copy after
    # it, so nowait never applies on the last rank (no downstream hop D2H there: section 6.2's stall is absent).
    _pp_last_rank: "bool | None" = None

    def __init__(self, *args, **kwargs):
        # upstream's signature: the connector builds it with upstream's arguments
        super().__init__(*args, **kwargs)
        # (event_idx, done event) in issue order (one stream: FIFO completion)
        self._evict_events: list[tuple[int, torch.Event]] = []
        # done events the compute stream has not waited on yet
        self._evict_unfenced: list[torch.Event] = []
        self._completed_evict_events: dict[int, int] = {}
        # dsv41 KVOX2: paced copies, pre-copy, the sync load issued at the P's entry
        self.chunk_bytes = KV_CHUNK_BYTES
        self._precopy_gap_s = 2000e-6
        # dsv41 KVOX3: evict stores wait on nothing (K1 orders the blocks' owners before the P that evicts
        # them) except on the last PP rank (_evict_waits); a probe of the compute stream's stall at the evict fence
        # (timing events, read in get_finished)
        self._pp_last_rank = None
        self._fence_probe = collections.deque()
        self._fence_stats = [0, 0.0, 0.0, 0.0]  # fences, total ms, max ms, next log time
        self._bytes_per_block = 0
        self._precopy_events: list[tuple[int, torch.Event]] = []  # store stream, issue order
        self._early_load_event = -1
        self._completed_load_events: dict[int, int] = {}  # dsv41 KVO

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
    ) -> None:
        # dsv41 KVOX3: learn the PP position (unknown = last = keep the entry wait)
        try:
            from vllm.distributed.parallel_state import get_pp_group

            self._pp_last_rank = bool(get_pp_group().is_last_rank)
        except Exception:  # no PP group (tests, single process): conservative
            self._pp_last_rank = None
        logger.info("dsv41 1102 KVOX3: evict_nowait on, last PP rank %s (entry wait %s)",
                    self._pp_last_rank, "kept" if self._evict_waits() else "dropped")
        super().register_kv_caches(kv_caches)

    def _init_cpu_mode(
        self,
        unique_gpu_caches: dict[str, torch.Tensor],
        total_bytes_per_block: int,
        device: torch.device,
    ) -> None:
        # dsv41 KVO: same ids on every rank
        logger.info(
            "dsv41 1030 KVO: %d CPU blocks x %d B per block (%.2f GiB pinned)",
            self.num_cpu_blocks,
            total_bytes_per_block,
            self.num_cpu_blocks * total_bytes_per_block / (1024**3),
        )
        self._bytes_per_block = total_bytes_per_block

        super()._init_cpu_mode(unique_gpu_caches, total_bytes_per_block, device)
        # dsv41 KVOX2: the paced copy lanes
        assert isinstance(self._backend, DmaCopyBackend)
        self._backend.lanes_setup()

    def _evict_waits(self) -> bool:  # dsv41 KVOX3
        """Do this rank's evict stores keep their compute-stream entry event?  Only on the last PP rank (or when the
        PP position is unknown), see _pp_last_rank."""
        return self._pp_last_rank is not False

    def _chunk_blocks(self, nbytes: int) -> int:  # dsv41 KVOX2
        return max(1, nbytes // max(1, self._bytes_per_block))

    def _resolve_num_cpu_blocks(self, capacity_bytes: int, bytes_per_block: int) -> int:
        requested = self._num_cpu_blocks_override
        # dsv41 KVO: num_cpu_blocks is authoritative under B2 (one block count for every rank, whatever
        # its layers occupy); the byte budgets upstream bounds it with do not apply (no cpu_bytes_to_use in the
        # production extra config).
        if type(requested) is not int or requested <= 0:
            raise ValueError(f"num_cpu_blocks={requested!r} must be a positive int")
        return requested

    def bind_connector_metadata(self, metadata: RamTierMetadata) -> None:
        self._connector_metadata = metadata
        # dsv41 KVO: an event is pending only once its copy was issued

    def start_load_kv(self) -> None:
        metadata = self._connector_metadata
        if (
            metadata is not None
            and metadata.load_cpu_blocks
            and metadata.load_event == self._early_load_event
        ):
            return  # dsv41 KVOX2: issued at the P's entry and waited for by its fence
        if metadata is not None and metadata.load_cpu_blocks:
            # dsv41 KVO: copied in this step, between whatever the compute
            # stream queued before it (block zeroing) and this step's forward.
            backend = self._backend
            assert isinstance(backend, DmaCopyBackend)
            compute = torch.cuda.current_stream()
            event = backend.copy_now(metadata.load_cpu_blocks, metadata.load_gpu_blocks, compute)
            self._load_events.append((metadata.load_event, event))
            self._pending_load_event_indices.add(metadata.load_event)
            compute.wait_event(event)

    def issue(self, metadata: RamTierMetadata) -> None:
        """dsv41 neon-kv-fullduplex: a P's entry (D never carries RAM transfer metadata and only pumps).
        D2H evict stores and H2D early loads are queued on separate evict/load streams with wave-pipelined
        WAR events for reused GPU blocks; pump() advances both directions in parallel during B0w while
        fence() flushes both critical lanes and makes the P's compute stream wait on their completion.
        Pre-copy is queued on the store lane and never fenced."""
        backend = self._backend
        assert isinstance(backend, DmaCopyBackend)
        compute = torch.cuda.current_stream()
        cb = self._chunk_blocks(self.chunk_bytes)
        has_evict = metadata.evict_event >= 0 and bool(metadata.evict_gpu_blocks)
        has_load = bool(metadata.load_early and metadata.load_cpu_blocks)
        if has_evict:
            assert len(metadata.evict_cpu_blocks) == len(metadata.evict_gpu_blocks), (
                "dsv41 1031 KVOX: evict store block lists differ in length"
            )
        if has_load:
            assert metadata.load_event >= 0 and len(metadata.load_cpu_blocks) == len(metadata.load_gpu_blocks)
        if has_evict and has_load:
            # dsv41 neon-kv-fullduplex: pipeline D2H evict + H2D early load across separate streams
            after = compute if self._evict_waits() else None  # dsv41 KVOX3
            ev_tr, ld_tr = backend.paced_evict_and_load(
                metadata.evict_gpu_blocks,
                metadata.evict_cpu_blocks,
                metadata.load_cpu_blocks,
                metadata.load_gpu_blocks,
                after,
                compute,
                cb,
            )
            self._evict_events.append((metadata.evict_event, ev_tr))
            self._evict_unfenced.append(ev_tr)
            self._load_events.append((metadata.load_event, ld_tr))
            self._pending_load_event_indices.add(metadata.load_event)
            self._evict_unfenced.append(ld_tr)
            self._early_load_event = metadata.load_event
        elif has_evict:
            after = compute if self._evict_waits() else None  # dsv41 KVOX3
            event = backend.paced_copy(
                metadata.evict_gpu_blocks, metadata.evict_cpu_blocks, "evict", after, cb
            )
            self._evict_events.append((metadata.evict_event, event))  # a transfer: query() as an event
            self._evict_unfenced.append(event)
        elif has_load:
            event = backend.paced_copy(
                metadata.load_cpu_blocks, metadata.load_gpu_blocks, "load", compute, cb
            )
            self._load_events.append((metadata.load_event, event))
            self._pending_load_event_indices.add(metadata.load_event)
            self._evict_unfenced.append(event)  # the P's fence waits for it, before zeroing / CoW / forward
            self._early_load_event = metadata.load_event
        if metadata.precopy_event >= 0 and metadata.precopy_gpu_blocks:
            assert len(metadata.precopy_gpu_blocks) == len(metadata.precopy_cpu_blocks), (
                "dsv41 1101 KVOX2: pre-copy block lists differ in length"
            )
            event = backend.paced_copy(
                metadata.precopy_gpu_blocks,
                metadata.precopy_cpu_blocks,
                "precopy",
                compute,
                cb,
            )
            self._precopy_events.append((metadata.precopy_event, event))
            if metadata.precopy_flush:  # dsv41 KVOX2: nothing decodes (no hop to protect): all at once
                backend.flush("store")
        self.pump()

    def pump(self) -> None:
        """dsv41 KVOX2: issue the next paced chunk (B2 nester poll, every micro-batch entry)."""
        backend = self._backend
        if isinstance(backend, DmaCopyBackend):
            backend.pump(time.monotonic(), self._precopy_gap_s)

    def fence(self) -> None:
        """dsv41 KVOX: the compute stream waits for every issued evict
        store before it may write the reallocated blocks (also with no loads)."""
        if not self._evict_unfenced:
            return
        # dsv41 KVOX2 / neon-kv-fullduplex: flush evict then load so compute never depends on a pump
        backend = self._backend
        assert isinstance(backend, DmaCopyBackend)
        backend.flush_critical()
        self._evict_unfenced = [
            e.done if isinstance(e, (_Transfer, _CompositeTransfer)) else e for e in self._evict_unfenced
        ]
        compute = torch.cuda.current_stream()
        probe = self._fence_probe  # dsv41 KVOX3
        before = torch.Event(enable_timing=True)
        before.record(compute)
        for event in self._evict_unfenced:
            compute.wait_event(event)
        self._evict_unfenced.clear()
        after = torch.Event(enable_timing=True)
        after.record(compute)
        probe.append((before, after))

    def _fence_probe_poll(self) -> None:
        """dsv41 KVOX3: harvest completed fence probes (FIFO on the compute stream) and log the stall."""
        probe = self._fence_probe
        st = self._fence_stats
        while probe and probe[0][1].query():
            before, after = probe.popleft()
            ms = float(before.elapsed_time(after))
            st[0] += 1
            st[1] += ms
            st[2] = max(st[2], ms)
        if not st[0]:
            return
        now = time.monotonic()
        if now < st[3]:
            return
        log_s = config.get("DSV41_KVO_EVICT_LOG_S")
        if log_s <= 0:
            return
        st[3] = now + log_s
        logger.info(
            "dsv41 1102 KVOX3 fence probe: fences %d stall total %.1f ms mean %.2f ms max %.2f ms "
            "(cumulative; the compute stream's wait at the evict-store fence; nowait %s)",
            st[0], st[1], st[1] / st[0], st[2], not self._evict_waits(),
        )

    def wait_for_save(self) -> None:
        metadata = self._connector_metadata
        if metadata is None or not metadata.store_gpu_blocks:
            return
        super().wait_for_save()
        self._pending_store_event_indices.add(metadata.store_event)  # dsv41 KVO

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """Report completed transfer events to the scheduler, per event as worker metadata (dsv41 KVO): a
        request whose sync load completed is running, so it never appears in finished_recving.

        Returns:
            (None, None).
        """
        if self._pending_load_event_indices:
            load_wm = self._poll_stream_events(is_store=False)
            for j in [j for j in self._pending_load_event_indices if j <= load_wm]:
                self._pending_load_event_indices.discard(j)
                self._completed_load_events[j] = 1  # dsv41 KVO: per event, as worker metadata

        self._fence_probe_poll()  # dsv41 KVOX3
        # dsv41 KVOX: evict stores complete in issue order (one stream).
        while self._evict_events:
            event_idx, event = self._evict_events[0]
            if not event.query():
                break
            self._evict_events.pop(0)
            self._completed_evict_events[event_idx] = 1
        # dsv41 KVOX2: pre-copies complete in issue order (the store stream), reported as evict events
        while self._precopy_events:
            event_idx, event = self._precopy_events[0]
            if not event.query():
                break
            self._precopy_events.pop(0)
            self._completed_evict_events[event_idx] = 1

        if self._pending_store_event_indices:
            store_wm = self._poll_stream_events(is_store=True)
            for j in [j for j in self._pending_store_event_indices if j <= store_wm]:
                self._pending_store_event_indices.discard(j)
                self._completed_store_events[j] = 1

        return None, None

    def build_connector_worker_meta(self) -> RamTierWorkerMetadata | None:
        """Return completed store, load and evict (capture / pre-copy) events since the last call."""
        evicts = self._completed_evict_events
        if (
            not self._completed_store_events
            and not self._completed_load_events
            and not evicts
        ):
            return None
        meta = RamTierWorkerMetadata(
            completed_store_events=self._completed_store_events,
            completed_load_events=self._completed_load_events,
            completed_evict_events=evicts,
        )
        self._completed_store_events = {}
        self._completed_load_events = {}
        self._completed_evict_events = {}
        return meta

    def handle_preemptions(self, kv_connector_metadata: RamTierMetadata) -> None:
        """dsv41 KVO: no host wait under B2.  Stores keep their GPU blocks
        by ref count until every worker reported them; sync loads are already
        ordered before any later compute-stream write."""
        return
