# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 kv: RamTier, the scheduler side of the RAM tier.

Scheduler-facing RAM tier manager subclassing upstream's ``SimpleCPUOffloadScheduler``.  Fixed behaviour (each was a switch, all on in
production): synchronous loads (``dsv41_sync_load``), evict-time store (capture), pre-copy on every sent P
(``precopy`` + ``precopy_busy``), loads issued at the P's entry (``kvo_early_load``), the D builds' skip filter
(``d_alloc_skip``), lookup counters, RAMLRU, RAM free order (``DSV41_NEON_RAM_ORDER``), the stitched GPU U RAM lookup
(``DSV41_NEON_CROSS_TIER``) as the only lookup, route C (tail window 128, no prefix replay).  Gone: the RPK replay
branches, TORD, eager / lazy stores (the upstream methods stay in the base class and are never called), the
non-stitched ``find_longest_cache_hit`` lookup and its ``_pending_cpu_hits`` / ``_pending_local_hits``.

RAM3 allocation policy: reserves a 256-block RAM-backed cushion for decode allocations alongside
DSV41_RAM3_PC_AHEAD=1 + a capture budget of 8,448: the free queue's head keeps a cushion of R RAM-backed cached
blocks for the D builds (a P passes over it: ``alloc.PReservePolicy``; a D takes the unhashed head first and walks a
per-build cursor: ``alloc.DCursorPolicy``), the pre-copy window is counted behind the cushion
(``precopy.Precopy._pc_scan``), and one build's capture budget covers a 1M load.

Fixed limits: captures per P build, a D build's skip budget and cushion, and the pre-copy window (precopy.Precopy).
Lookup stats are collected on every lookup. DSV41_KVO_EVICT_LOG_S controls the counter lines (counters).

Boot assertions: at construction the layout must allow the stitched lookup (``_check_layout``); the GPU pool the
scheduler binds after building its KV cache manager must be a ``Dsv41BlockPool`` (``bind_gpu_block_pool``; the
scheduler builds the connector, then the KV cache manager, then binds, so the pool is None at construction).

Upstream internals this class depends on (re-check them when syncing upstream's manager.py):
  attributes set by SimpleCPUOffloadScheduler.__init__: vllm_config, cpu_kv_cache_config, num_cpu_blocks,
    cpu_coordinator (single_type_managers, drop_eagle_group_ids), cpu_block_pool, _gpu_block_pool, fa_gidx,
    fa_block_size, block_size, hash_block_size, prefix_cacheable_group_ids, group_block_sizes, cp_world_size,
    enable_kv_cache_events, kv_event_medium, _reqs_to_load, _load_event_to_reqs, _abandoned_reqs_to_load,
    _load_event_counter, _expected_worker_count, _interval_load_blocks_completed;
  __init__ calls self._derive_cpu_config(gpu_config, capacity, num_cpu_blocks, aligned_num_cpu_blocks) (overridden);
  module types LoadRequestState(request, transfer_meta, load_event, finished) and TransferMeta(gpu_block_ids,
    cpu_block_ids);
  methods used as they are: bind_gpu_block_pool (extended), get_stats, get_boundary_store_stats, take_events;
  methods overridden (the upstream connector calls them): get_num_new_matched_tokens, update_state_after_alloc,
    build_connector_meta, update_connector_output, has_pending_stores, request_finished,
    request_finished_all_groups, reset, _cleanup_load_request;
  BlockPool internals read: cached_block_hash_to_block (get_one_block / contain), cached_block_hashes_by_block,
    free_block_queue (remove / append / iter_blocks_after / fake_free_list_head), blocks, get_cached_block,
    get_new_blocks, touch, free_blocks, get_num_free_blocks, _insert_block_hash, kv_event_queue, reset_prefix_cache;
    Dsv41BlockPool: evict_listener, alloc_policy, pin, unpin_lru, _b2_gid_of, _b2_qtick.
"""
import collections
import contextlib
import time
from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.distributed.kv_events import BlockStored
from vllm.dsv41.kv import counters, route_c, stitch
from vllm.dsv41.kv.alloc import DCursorPolicy, PReservePolicy
from vllm.dsv41.kv.metadata import RamTierMetadata, RamTierWorkerMetadata
from vllm.dsv41.kv.pool import Dsv41BlockPool
from vllm.dsv41.kv.precopy import EvictCapture, Precopy
from vllm.dsv41.kv.stitch import StitchedHitPlan
from vllm.logger import init_logger
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHashWithGroupId,
    get_block_hash,
    get_group_id,
    maybe_convert_block_hash,
    resolve_block_hashes,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    ChunkedLocalAttentionSpec,
    SlidingWindowSpec,
    get_kv_cache_spec_kind,
    get_kv_cache_spec_sliding_window,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.simple_kv_offload.manager import (
    LoadRequestState,
    SimpleCPUOffloadScheduler,
    TransferMeta,
)
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

REFUSED = "dsv41 v2 RAM tier refused: "

# kinds of ``build_begin`` (the scheduler's B2 channels)
P_BUILD, D_BUILD = 0, 1


KV_CAPTURE_BUDGET = 8448  # original DSV41_KV_CAPTURE_BUDGET
KV_D_SKIP = 256  # original DSV41_KV_D_SKIP
KV_D_CUSHION = 256  # original DSV41_KV_D_CUSHION


class RamTier(SimpleCPUOffloadScheduler):
    """Scheduler-side manager of the B2 RAM tier (exclusive: a GPU block is copied to RAM when a build evicts it or
    a pre-copy picks it at the head of the free queue; a hit is looked up over GPU U RAM and loaded synchronously)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: "KVCacheConfig | None",
        cpu_capacity_bytes: int,
        scheduler_block_size: int,
        hash_block_size: int,
        lazy_offload: bool = False,
        disk_capacity_bytes: int = 0,
        use_page_cache: bool = False,
        num_cpu_blocks: int | None = None,
        aligned_num_cpu_blocks: int | None = None,
    ):
        # the connector refuses lazy_offload and the disk backend (connector.py)
        assert not lazy_offload and not disk_capacity_bytes and not use_page_cache, (
            "dsv41 v2 RAM tier: eager CPU mode only (lazy %s, disk %s, page cache %s)"
            % (lazy_offload, disk_capacity_bytes, use_page_cache)
        )
        super().__init__(
            vllm_config,
            kv_cache_config,
            cpu_capacity_bytes,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            lazy_offload=False,
            disk_capacity_bytes=0,
            use_page_cache=False,
            num_cpu_blocks=num_cpu_blocks,
            aligned_num_cpu_blocks=aligned_num_cpu_blocks,
        )
        assert kv_cache_config is not None
        # dsv41 route C: a hit leaves at least this many new tokens (the scheduler's cap), so the lookup stops there
        # and the window tails it returns end at the hit it reports.
        self._tail_window = route_c.tail_window(kv_cache_config)
        # Captures per P build at most (an eviction storm beyond it is evicted
        # as without the RAM tier, counted dropped_cap).
        self._evict_max = KV_CAPTURE_BUDGET
        self._load_event_pending_counts: dict[int, int] = {}  # dsv41 KVO

        # dsv41 KVOX: evict-time store state.
        # Groups whose evicted blocks are captured (the DSV4.1 compressor ring
        # is not prefix-cacheable and never is).
        self._evict_groups: frozenset[int] = frozenset(
            g
            for g, grp in enumerate(self.cpu_kv_cache_config.kv_cache_groups)
            if grp.kv_cache_spec.prefix_cacheable
        )
        # Captures of the P build being scheduled, by primary hash (dedupe).
        self._evict_captured: dict[BlockHashWithGroupId, EvictCapture] = {}
        # Primary hashes whose copy is in flight (dedupe across builds).
        self._evict_inflight: set[BlockHashWithGroupId] = set()
        # event -> [(capture, cpu block id)] in capture order.
        self._evict_events: dict[int, list[tuple[EvictCapture, int]]] = {}
        self._abandoned_evict_events: dict[int, list[tuple[EvictCapture, int]]] = {}
        self._evict_event_pending_counts: dict[int, int] = {}
        self._evict_event_counter: int = 0
        self.evict_stats: collections.Counter = collections.Counter()
        self._evict_log_next = 0.0
        # RAM3 (dsv41 neon-d-reserve, K11 / K13): the D builds' cushion, the first R RAM-backed cached blocks of the
        # GPU free queue; a P build passes over them (alloc.PReservePolicy) and the pre-copy window starts behind them
        # (precopy.Precopy reads it at construction).
        self._d_cushion = KV_D_CUSHION
        # RAM3 (K12, K15): the largest single P build's capture event and the largest load event so far (the
        # `dsv41 ram3:` line only; a build's PP1 fence wait is about (loads + captures) x 50 us).
        self._max_build_captured = 0
        self._max_load_blocks = 0

        # dsv41 KVOX2: the background pre-copy (its events share the id space and completion path above).
        self.precopy = Precopy(self, kv_cache_config, vllm_config)
        # dsv41 KVOX3: a D build's allocations pass over up to this many cached GPU blocks whose content is not
        # in RAM (a D's eviction is a hole in the RAM copy of a prefix).
        self._d_skip = KV_D_SKIP
        # dsv41 neon-cross-tier: request id -> the stitched hit plan of its last lookup (its RAM blocks pinned)
        self._pending_plans: dict[str, StitchedHitPlan] = {}
        self._check_layout()

    def _check_layout(self) -> None:
        """The stitched lookup's conditions on the layout (legacy ``_neon_cross_tier_eligible``, which fell back to the
        RAM-only lookup when one failed; production always met them): refuse the boot instead."""
        bad = []
        if self.fa_block_size != self.block_size:
            bad.append("full-attention block %d != scheduler block %d" % (self.fa_block_size, self.block_size))
        if getattr(self.cpu_coordinator, "drop_eagle_group_ids", None):
            bad.append("EAGLE drop groups %s" % sorted(self.cpu_coordinator.drop_eagle_group_ids))
        for g in self.prefix_cacheable_group_ids:
            m = self.cpu_coordinator.single_type_managers[g]
            if m.dcp_world_size != 1 or m.pcp_world_size != 1 or m.use_eagle:
                bad.append("group %d: dcp %d pcp %d use_eagle %s" % (g, m.dcp_world_size, m.pcp_world_size,
                                                                     m.use_eagle))
            if g != self.fa_gidx:
                spec = self.cpu_kv_cache_config.kv_cache_groups[g].kv_cache_spec
                if not isinstance(spec, SlidingWindowSpec) or self.block_size % m.block_size != 0:
                    bad.append("group %d: %s block %d (want a sliding window dividing %d)"
                               % (g, type(spec).__name__, m.block_size, self.block_size))
        for g, grp in enumerate(self.cpu_kv_cache_config.kv_cache_groups):
            if grp.kv_cache_spec.prefix_replay_tokens:
                bad.append("group %d replays %d tokens" % (g, grp.kv_cache_spec.prefix_replay_tokens))
        if bad:
            raise RuntimeError(REFUSED + "the layout does not allow the stitched lookup: " + "; ".join(bad))

    @staticmethod
    def _derive_cpu_config(
        gpu_config: "KVCacheConfig",
        cpu_capacity_bytes: int,
        num_cpu_blocks: int | None = None,
        aligned_num_cpu_blocks: int | None = None,
    ) -> "KVCacheConfig":
        """dsv41 KVO: ``num_cpu_blocks`` (the connector's) is authoritative: one count for every rank (the
        per-rank bytes per block differ under PP), a positive int, not bounded by the byte budget.  The rest is
        upstream's derivation, given the count as the aligned one."""
        assert type(num_cpu_blocks) is int and num_cpu_blocks > 0, (
            f"num_cpu_blocks={num_cpu_blocks!r} must be a positive int"
        )
        return SimpleCPUOffloadScheduler._derive_cpu_config(gpu_config, cpu_capacity_bytes, None, num_cpu_blocks)

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        """The scheduler binds its GPU pool after building its KV cache manager: the pool-dependent boot check."""
        super().bind_gpu_block_pool(gpu_block_pool)
        if not isinstance(self._gpu_block_pool, Dsv41BlockPool):
            raise RuntimeError(REFUSED + "the GPU block pool is %s, not a Dsv41BlockPool"
                               % type(self._gpu_block_pool).__name__)
        # one hop fewer on the hot calls: the pre-copy's bound methods as this tier's own
        # attributes (they shadow the forwarding methods below, which serve only before the binding)
        pc = self.precopy
        self.precopy_arm, self.precopy_pressure, self.precopy_wanted = (
            pc.precopy_arm, pc.precopy_pressure, pc.precopy_wanted)
        self._pc_on_evict = pc._pc_on_evict

    # ------------------------------------------------------------------ lookup and the plan
    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """Return (num_new_tokens, False): the stitched GPU U RAM hit past the local one (sync loads).  The plan's
        RAM blocks stay pinned until update_state_after_alloc() consumes it; a plan from an earlier call on the same
        request (e.g. retry after a failed allocate_slots) is dropped first."""
        assert self._gpu_block_pool is not None, "dsv41 v2 RAM tier: lookup before bind_gpu_block_pool"
        if stale := self._pending_plans.pop(request.request_id, None):
            self._free_plan(stale)

        if request.skip_reading_external_kv:
            return 0, False

        # dsv41 KVO: a re-admitted request whose earlier load is not yet
        # confirmed by every worker waits (the scheduler retries next step).
        # So does one whose load a reset abandoned: that
        # event still holds its references and completes by request id.
        if request.request_id in self._reqs_to_load or request.request_id in self._abandoned_reqs_to_load:
            return None, False

        if num_computed_tokens % self.block_size != 0:
            # Transfers are whole-block copies, so an external suffix cannot
            # start in the middle of a destination block. When the GPU-side
            # coordinator also serves fine-grained hits, the local prefix can
            # land on a hash boundary that is not a scheduler-block boundary;
            # such a request keeps its local hit and skips the external one.
            logger.warning_once(
                "SimpleCPU external lookup requires scheduler-block-aligned "
                "local tokens, got %d tokens with scheduler block size %d.",
                num_computed_tokens,
                self.block_size,
            )
            return 0, False

        # Suffix-relative chunk boundaries must match absolute token positions.
        for group_id in self.prefix_cacheable_group_ids:
            spec = self.cpu_kv_cache_config.kv_cache_groups[group_id].kv_cache_spec
            if (
                isinstance(spec, ChunkedLocalAttentionSpec)
                and num_computed_tokens % spec.attention_chunk_size
            ):
                return 0, False

        num_skipped_hashes = num_computed_tokens // self.hash_block_size
        remaining_hashes = request.block_hashes[num_skipped_hashes:]

        if not remaining_hashes:
            return 0, False
        # Must recompute at least the last token (route C: the tail window),
        # matching the logic in kv_cache_manager.get_computed_blocks().
        max_hit_len = request.num_tokens - max(1, self._tail_window) - num_computed_tokens
        if max_hit_len <= 0:
            return 0, False
        return stitch.lookup(self, request, num_computed_tokens, max_hit_len, remaining_hashes)

    def _free_plan(self, plan: StitchedHitPlan) -> None:  # dsv41 neon-cross-tier
        if plan.ram_pins:
            blks = plan.ram_pins
            if len(blks) > 1:
                blks = self._order_for_free(blks, reverse=True)
            self.cpu_block_pool.free_blocks(blks)

    def plan(self, req_id: str) -> StitchedHitPlan | None:  # dsv41 neon-cross-tier
        return self._pending_plans.get(req_id)

    def drop_plan(self, req_id: str) -> None:  # dsv41 neon-cross-tier
        plan = self._pending_plans.pop(req_id, None)
        if plan is not None:
            self._free_plan(plan)

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        """Consume the request's stitched plan: its GPU blocks were reused in place by the allocation
        (``stitch_alloc.apply_plan``), its RAM blocks are loaded into the GPU blocks the allocation made for them
        (``plan.resolved_loads``), synchronously, by the P that carries this build's metadata."""
        req_id = request.request_id
        stitched = self._pending_plans.pop(req_id, None)
        if stitched is None:
            # only the stitched lookup reports external tokens
            assert num_external_tokens == 0, (
                f"dsv41 v2 RAM tier: {num_external_tokens} external tokens for {req_id} without a stitched plan"
            )
            return
        if num_external_tokens == 0:
            self._free_plan(stitched)
            return
        assert num_external_tokens == stitched.ext_tokens, (
            f"neon-cross-tier: ext mismatch {num_external_tokens} != {stitched.ext_tokens}"
        )
        gpu_block_ids = [gbid for gbid, _ in stitched.resolved_loads]
        cpu_blocks_to_touch = [cblk for _, cblk in stitched.resolved_loads]
        cpu_block_ids = [cblk.block_id for cblk in cpu_blocks_to_touch]
        if cpu_blocks_to_touch:
            self.cpu_block_pool.touch(cpu_blocks_to_touch)
        self._free_plan(stitched)
        self.evict_stats["ram_hit_reqs"] += 1
        self.evict_stats["ram_hit_tokens"] += num_external_tokens
        self.evict_stats["ram_hit_blocks"] += len(cpu_block_ids)
        self.evict_stats["neon_stitched_reqs"] += 1
        self.evict_stats["neon_stitched_tokens"] += num_external_tokens
        self.evict_stats["neon_stitched_gpu_blocks"] += stitched.gpu_reused_count
        self.evict_stats["neon_stitched_ram_blocks"] += len(cpu_block_ids)
        if gpu_block_ids:
            assert self._gpu_block_pool is not None
            self._gpu_block_pool.touch(
                [self._gpu_block_pool.blocks[bid] for bid in gpu_block_ids]
            )
            assert self._reqs_to_load.get(req_id) is None
            self._reqs_to_load[req_id] = LoadRequestState(
                request=request,
                transfer_meta=TransferMeta(gpu_block_ids, cpu_block_ids),
            )

    # ------------------------------------------------------------------ the metadata of a sent P
    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> RamTierMetadata:
        """A sent P's metadata: its sync loads, its captures and (armed) a pre-copy.  No store event ever (the
        RAM tier stores at eviction, not when a block is computed)."""
        # --- Loads ---
        load_event = -1
        load_gpu: list[int] = []
        load_cpu: list[int] = []
        load_req_ids: list[str] = []
        nothing_to_copy: list[str] = []
        for req_id, load_state in self._reqs_to_load.items():
            if load_state.load_event is not None:
                continue
            assert load_state.transfer_meta is not None
            if not load_state.transfer_meta.cpu_block_ids:
                # dsv41 KVO: no copy would be issued, so nothing would
                # ever confirm it; release it now.
                nothing_to_copy.append(req_id)
                continue
            load_gpu.extend(load_state.transfer_meta.gpu_block_ids)
            load_cpu.extend(load_state.transfer_meta.cpu_block_ids)
            load_req_ids.append(req_id)
        for req_id in nothing_to_copy:
            self._cleanup_load_request(req_id)
        if load_req_ids:
            load_event = self._load_event_counter
            self._load_event_counter += 1
            for req_id in load_req_ids:
                self._reqs_to_load[req_id].load_event = load_event
            self._load_event_to_reqs[load_event] = load_req_ids
            self._max_load_blocks = max(self._max_load_blocks, len(load_gpu))  # RAM3: the `dsv41 ram3:` line

        # --- dsv41 KVOX: evict-time stores of this (sent) P build ---
        evict_event, evict_gpu, evict_cpu = self._prepare_evict_stores()
        # --- dsv41 KVOX2: background pre-copy (armed by the scheduler) / early sync load ---
        pc = self.precopy
        pc_event, pc_gpu, pc_cpu = -1, [], []
        if pc._pc_armed:
            pc_event, pc_gpu, pc_cpu = pc._prepare_precopy()
        pc._pc_armed = False
        pc._pc_flush = False
        pc._pc_cand = None
        load_early = bool(load_gpu and not scheduler_output.kv_cache_block_copies)

        return RamTierMetadata(
            load_event=load_event,
            load_gpu_blocks=load_gpu,
            load_cpu_blocks=load_cpu,
            load_event_to_reqs={
                event_idx: list(req_ids)
                for event_idx, req_ids in self._load_event_to_reqs.items()
            },
            store_event=-1,
            store_gpu_blocks=[],
            store_cpu_blocks=[],
            need_flush=bool(scheduler_output.preempted_req_ids),
            evict_event=evict_event,
            evict_gpu_blocks=evict_gpu,
            evict_cpu_blocks=evict_cpu,
            precopy_event=pc_event,
            precopy_gpu_blocks=pc_gpu,
            precopy_cpu_blocks=pc_cpu,
            precopy_flush=bool(pc_gpu) and pc._pc_ev_flush,
            load_early=load_early,
        )

    # ------------------------------------------------------------------ dsv41 KVOX2: the pre-copy's calls
    def precopy_arm(self, quiet: bool, flush: bool = False) -> None:
        self.precopy.precopy_arm(quiet, flush)

    def precopy_pressure(self) -> None:
        self.precopy.precopy_pressure()

    def precopy_wanted(self) -> bool:
        return self.precopy.precopy_wanted()

    def load_gpu_blocks(self, req_id: str) -> list[int]:
        """dsv41 KVOX2: the GPU blocks this request's (not yet sent) sync load writes (zeroing skip)."""
        st = self._reqs_to_load.get(req_id)
        if st is None or st.load_event is not None:
            return []
        return list(st.transfer_meta.gpu_block_ids)

    # ------------------------------------------------------------------ dsv41 KVOX: evict-time store
    def _is_in_ram_evict_group(self, block_hash: BlockHashWithGroupId) -> bool:  # dsv41 neon-d-reserve
        """True iff this cached block belongs to an offloaded group AND already has a confirmed copy in RAM."""
        return (
            get_group_id(block_hash) in self._evict_groups
            and self.cpu_block_pool.cached_block_hash_to_block.get_one_block(block_hash) is not None
        )

    def _p_capture_headroom(self) -> int:  # dsv41 neon-d-reserve
        """How many additional un-copied GPU blocks this P build can capture without hitting cap or CPU full."""
        cur = len(self._evict_captured)
        return min(
            self._evict_max - cur,
            self.cpu_block_pool.get_num_free_blocks() - cur,
        )

    def build_begin(self, kind: int) -> None:
        """A B2 build starts.  P (kind 0): capture the cached GPU blocks it reallocates; its allocations pass over
        the D cushion (the first ``min(R, num_gpu_blocks // 4)`` RAM-backed cached blocks at the free queue's head,
        RAM3 K11) and take the un-copied blocks behind it while the capture headroom lasts, then the head
        (alloc.PReservePolicy; one cursor and cushion per build).  D (kind 1): its evictions are NOT stored (the D
        overwrites the blocks without connector metadata), only counted (dropped_d); its allocations take the
        unhashed head first, then walk from a per-build cursor and pass over up to the skip budget of cached blocks
        whose content is not in RAM yet, falling back to window-tail blocks before full-attention ones (dsv41 KVOX3 + neon-d-reserve, alloc.DCursorPolicy; one budget and cursor per build).  Captures left over from an
        earlier build that was not sent are stale (their blocks may have been rewritten since) and are dropped."""
        pool = self._gpu_block_pool
        assert pool is not None, "dsv41 v2 RAM tier: build before bind_gpu_block_pool"
        self._evict_discard()
        if kind == P_BUILD:
            pool.evict_listener = self._on_gpu_evict
            eff_res = min(self._d_cushion, max(0, pool.num_gpu_blocks // 4))  # dsv41 neon-d-reserve
            pool.alloc_policy = PReservePolicy(
                self._is_in_ram_evict_group, self._p_capture_headroom, [None, eff_res], self.evict_stats
            )
        else:
            assert kind == D_BUILD, kind
            pool.evict_listener = self._on_gpu_evict_d
            pool.alloc_policy = DCursorPolicy(self._d_keep, [self._d_skip], [None, self.fa_gidx], self.evict_stats)

    def _d_keep(self, block_hash: BlockHashWithGroupId) -> bool:  # dsv41 KVOX3
        """May a D build evict this cached block without losing its content: already in RAM, or of a group the RAM
        tier never stores (the compressor ring)."""
        return (
            get_group_id(block_hash) not in self._evict_groups
            or self.cpu_block_pool.cached_block_hash_to_block.get_one_block(block_hash) is not None
        )

    def build_end(self) -> None:
        """The build ended: stop capturing / counting.  A sent P build consumed its captures in
        build_connector_meta(); an unsent build's are dropped (no worker will copy them, and a D may reuse the
        blocks next)."""
        pool = self._gpu_block_pool
        assert pool is not None
        pool.evict_listener = None
        pool.alloc_policy = None
        self._evict_discard()
        if time.monotonic() >= self._evict_log_next:  # the lines' period checked here: no call until due
            counters.log_lines(self)

    def _evict_discard(self) -> None:
        if self._evict_captured:
            self.evict_stats["discarded"] += len(self._evict_captured)
            self._evict_captured.clear()

    def _on_gpu_evict(self, block: "KVCacheBlock") -> None:
        """BlockPool.get_new_blocks: ``block`` is about to lose its hashes."""
        h = block.block_hash
        if h is None:
            return
        self._pc_on_evict(block, d=False)  # dsv41 KVOX2: a pre-copied block needs no copy now
        st = self.evict_stats
        if get_group_id(h) not in self._evict_groups:
            st["skip_group"] += 1
            return
        if h in self._evict_captured or h in self._evict_inflight:
            st["skip_dup"] += 1
            return
        cb = self.cpu_block_pool.cached_block_hash_to_block.get_one_block(h)
        if cb is not None:
            st["skip_in_cpu"] += 1
            self._ram_touch_lru(cb)  # dsv41 RAMLRU
            return
        if len(self._evict_captured) >= self._evict_max:
            st["dropped_cap"] += 1
            return
        assert self._gpu_block_pool is not None
        secondary = self._gpu_block_pool.cached_block_hashes_by_block.get(
            block.block_id, ()
        )
        self._evict_captured[h] = EvictCapture(
            block_id=block.block_id,
            block_hash=h,
            num_tokens=block.block_hash_num_tokens,
            secondary_hashes=tuple(secondary),
        )
        st["captured"] += 1

    def _ram_touch_lru(self, cb: "KVCacheBlock") -> None:
        """dsv41 RAMLRU: move a free RAM block to the LRU end of RAM's free queue.  The RAM pool has no B2 fences
        (K1 is the GPU pool's), so a block with no reference is in the free queue; a referenced one (a load reads it,
        a pre-copy pinned it) is not, and is left alone: it rejoins the queue at the end when it is freed."""
        if cb.ref_cnt != 0 or cb.is_null:
            self.evict_stats["ram_touch_busy"] += 1
            return
        q = self.cpu_block_pool.free_block_queue
        q.remove(cb)
        q.append(cb)
        self.evict_stats["ram_touch"] += 1

    def _on_gpu_evict_d(self, block: "KVCacheBlock") -> None:
        """A D build reallocates a cached block: its content is lost (counted)."""
        h = block.block_hash
        if h is not None:  # dsv41 KVOX2: pre-copied = not lost
            self._pc_on_evict(block, d=True)
        if h is not None and get_group_id(h) in self._evict_groups:  # dsv41 RAMLRU
            cb = self.cpu_block_pool.cached_block_hash_to_block.get_one_block(h)
            if cb is not None:
                self._ram_touch_lru(cb)
        if (
            h is not None
            and get_group_id(h) in self._evict_groups
            and h not in self._evict_inflight
            and self.cpu_block_pool.cached_block_hash_to_block.get_one_block(h) is None
        ):
            self.evict_stats["dropped_d"] += 1
        elif h is not None and get_group_id(h) in self._evict_groups:
            if self.cpu_block_pool.cached_block_hash_to_block.get_one_block(h) is not None:
                self.evict_stats["d_in_ram"] += 1  # dsv41 KVOX3: a D eviction whose content RAM already holds
            else:
                self.evict_stats["d_inflight"] += 1  # dsv41 KVOX3: its copy is in flight (a P captured it)

    def _prepare_evict_stores(self) -> tuple[int, list[int], list[int]]:
        """Turn this build's captures into one evict event (CPU blocks bound by
        the CPU pool's free blocks; the rest are dropped and counted)."""
        if not self._evict_captured:
            return -1, [], []
        captures = list(self._evict_captured.values())
        self._evict_captured.clear()
        num_free = self.cpu_block_pool.get_num_free_blocks()
        if len(captures) > num_free:
            self.evict_stats["dropped_cpu"] += len(captures) - num_free
            captures = captures[:num_free]
        if not captures:
            return -1, [], []
        cpu_blocks = self.cpu_block_pool.get_new_blocks(len(captures))
        event = self._evict_event_counter
        self._evict_event_counter += 1
        self._evict_events[event] = [
            (cap, blk.block_id) for cap, blk in zip(captures, cpu_blocks)
        ]
        self._evict_inflight.update(cap.block_hash for cap in captures)
        self._max_build_captured = max(self._max_build_captured, len(captures))  # RAM3: the `dsv41 ram3:` line
        self.evict_stats["issued"] += len(captures)
        self.evict_stats["events"] += 1
        return (
            event,
            [cap.block_id for cap in captures],
            [blk.block_id for blk in cpu_blocks],
        )

    def _process_evict_event(self, event_idx: int) -> None:
        """Every worker copied: the snapshot hashes enter the CPU cache.  GPU
        blocks are never touched here (they belong to their new owners)."""
        entries = self._evict_events.pop(event_idx, None)
        if entries is None:
            entries = self._abandoned_evict_events.pop(event_idx, None)
            if entries is None:
                return  # stale event from before a reset
            self.cpu_block_pool.free_blocks(
                self.cpu_block_pool.blocks[cpu_id] for _, cpu_id in entries
            )
            self.evict_stats["abandoned_done"] += len(entries)
            if event_idx in self.precopy._pc_events:  # dsv41 KVOX2: its GPU pins go too
                self.precopy._pc_unpin(event_idx, entries, stored=False)
            return
        cpu_pool = self.cpu_block_pool
        cpu_blocks = []
        precopy = event_idx in self.precopy._pc_events
        for cap, cpu_id in entries:
            self._evict_inflight.discard(cap.block_hash)
            cpu_block = cpu_pool.blocks[cpu_id]
            cpu_blocks.append(cpu_block)
            if precopy and self._gpu_block_pool.blocks[cap.block_id].block_hash != cap.block_hash:
                # dsv41 KVOX2: the pinned block lost its hash (a prefix-cache reset): do not cache the copy
                self.evict_stats["pc_reset_skip"] += 1
                continue
            if (
                cpu_pool.cached_block_hash_to_block.get_one_block(cap.block_hash)
                is not None
            ):
                self.evict_stats["late_dup"] += 1
                continue
            cpu_pool._insert_block_hash(
                cap.block_hash, cpu_block, num_tokens=cap.num_tokens
            )
            for block_hash in cap.secondary_hashes:
                cpu_pool._insert_block_hash(block_hash, cpu_block, num_tokens=None)
            if self.enable_kv_cache_events:
                self._emit_evict_stored(cap)
            self.evict_stats["stored"] += 1
        # Free CPU refs: the blocks become CPU prefix cache, newest at the tail.
        if len(cpu_blocks) > 1:  # dsv41 neon-ram-order
            cpu_blocks = self._order_for_free(cpu_blocks, reverse=False)
        cpu_pool.free_blocks(cpu_blocks)
        if precopy:  # dsv41 KVOX2: a pre-copy: unpin (LRU place)
            self.evict_stats["pc_stored"] += len(entries)
            self.precopy._pc_unpin(event_idx, entries, stored=True)
        if time.monotonic() >= self._evict_log_next:  # the lines' period checked here: no call until due
            counters.log_lines(self)

    def _emit_evict_stored(self, cap: EvictCapture) -> None:
        """BlockStored events without token metadata (not kept at eviction)."""
        for block_hash in (cap.block_hash, *cap.secondary_hashes):
            group_idx = get_group_id(block_hash)
            spec = self.cpu_kv_cache_config.kv_cache_groups[group_idx].kv_cache_spec
            self.cpu_block_pool.kv_event_queue.append(
                BlockStored(
                    block_hashes=[maybe_convert_block_hash(get_block_hash(block_hash))],
                    parent_block_hash=None,
                    token_ids=[],
                    block_size=0,
                    lora_id=None,
                    medium=self.kv_event_medium,
                    lora_name=None,
                    extra_keys=None,
                    group_idx=group_idx,
                    kv_cache_spec_kind=get_kv_cache_spec_kind(spec).value,
                    kv_cache_spec_sliding_window=get_kv_cache_spec_sliding_window(spec),
                    locality="LOCAL",
                )
            )

    def _lookup_record(self, remaining_hashes, max_hit_len: int, hit_length: int) -> None:
        """dsv41 KVOX3 lookup_stats: what cut this RAM lookup.  The full-attention group alone (its run of
        consecutive RAM blocks from the suffix start, walked directly: one RAM-map lookup per block of the run, no
        second hybrid lookup) against the reconciled hit: a hit more than one scheduler block shorter was cut by a
        sliding-window group's retained tail missing at the boundary (a one-block gap is the eagle drop /
        alignment); the first full-attention block the run lacks is classified: still cached on the GPU (the two
        tiers split one prefix) or nowhere (a hole: a D build's eviction, a dropped capture, or the RAM tier's own
        eviction)."""
        st = self.evict_stats
        st["lk_calls"] += 1
        st["lk_hit_tokens"] += hit_length
        if hit_length == 0:
            st["lk_zero"] += 1
        fa_hashes = resolve_block_hashes(remaining_hashes, self.hash_block_size, self.fa_block_size)
        n_max = min(len(fa_hashes), max_hit_len // self.fa_block_size)
        cpu_pool, gids = self.cpu_block_pool, [self.fa_gidx]
        n_fa = 0
        while n_fa < n_max and cpu_pool.get_cached_block(fa_hashes[n_fa], gids):
            n_fa += 1
        fa_len = n_fa * self.fa_block_size
        st["lk_fa_tokens"] += fa_len
        if fa_len - hit_length > self.block_size:
            st["lk_swa_cut"] += 1
        if n_fa >= n_max:
            st["lk_fa_full"] += 1  # the whole usable suffix (to the lookup's last block) is in RAM
            return
        assert self._gpu_block_pool is not None
        if self._gpu_block_pool.get_cached_block(fa_hashes[n_fa], [self.fa_gidx]):
            st["lk_fa_next_on_gpu"] += 1
        else:
            st["lk_fa_next_nowhere"] += 1

    # ------------------------------------------------------------------ completions
    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        """Completions from the workers.  Sync loads and captures / pre-copies complete per event once every
        worker reported it (counts accumulate across steps); no store event is ever issued."""
        # --- Load completions ---
        for req_id in list(connector_output.finished_recving or []):
            completed_blocks = self._cleanup_load_request(req_id)
            if completed_blocks:
                self._interval_load_blocks_completed += completed_blocks

        meta = connector_output.kv_connector_worker_meta
        if not isinstance(meta, SimpleCPUOffloadWorkerMetadata):
            return
        assert isinstance(meta, RamTierWorkerMetadata), (
            "dsv41 v2 RAM tier: worker metadata %s is not RamTierWorkerMetadata" % type(meta).__name__
        )
        # dsv41 KVO: sync loads complete per event, once every worker copied.
        for event_idx, count in meta.completed_load_events.items():
            total = self._load_event_pending_counts.get(event_idx, 0) + count
            if total >= self._expected_worker_count:
                self._load_event_pending_counts.pop(event_idx, None)
                for req_id in list(self._load_event_to_reqs.get(event_idx, ())):
                    completed_blocks = self._cleanup_load_request(req_id)
                    if completed_blocks:
                        self._interval_load_blocks_completed += completed_blocks
            else:
                self._load_event_pending_counts[event_idx] = total
        # dsv41 KVOX: evict stores complete per event, once every worker copied.
        for event_idx, count in meta.completed_evict_events.items():
            total = self._evict_event_pending_counts.get(event_idx, 0) + count
            if total >= self._expected_worker_count:
                self._evict_event_pending_counts.pop(event_idx, None)
                self._process_evict_event(event_idx)
            else:
                self._evict_event_pending_counts[event_idx] = total
        assert not meta.completed_store_events, (
            "dsv41 v2 RAM tier: store completions %s (no store is ever issued)" % sorted(meta.completed_store_events)
        )

    def has_pending_loads(self) -> bool:  # dsv41 KVO
        """Return True while a load is not yet confirmed by every worker."""
        return bool(self._reqs_to_load or self._abandoned_reqs_to_load)

    def has_pending_stores(self) -> bool:
        """Return True while a capture or pre-copy is in flight (the B2 carrier P brings their completions back)."""
        return bool(self._evict_events or self._abandoned_evict_events)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Always returns (False, None). GPU blocks are protected by ref_cnt,
        so the scheduler can free blocks immediately."""
        req_id = request.request_id

        # Release the plan's RAM pins if the request is canceled or preempted
        # before update_state_after_alloc().
        stitched = self._pending_plans.pop(req_id, None)  # dsv41 neon-cross-tier
        if stitched is not None:
            self._free_plan(stitched)

        # Handle load: defer cleanup if load is in-flight
        load_state = self._reqs_to_load.get(req_id)
        if load_state is not None:
            if load_state.load_event is not None:
                load_state.finished = True  # Defer: load in-flight
            else:
                self._cleanup_load_request(req_id)

        return False, None

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished(request, block_ids=[])

    def _order_for_free(
        self, blocks: list["KVCacheBlock"], *, reverse: bool
    ) -> list["KVCacheBlock"]:  # dsv41 neon-ram-order
        """Order blocks for free_blocks() (first = evicted first): full-attention before SWA tails, and when
        `reverse=True` (forward-ordered hit lists) deepest positions first so block 0 and SWA tails survive last."""
        fa_gidx = self.fa_gidx
        fa: list[KVCacheBlock] = []
        other: list[KVCacheBlock] = []
        for b in blocks:
            h = b.block_hash
            if h is not None and fa_gidx is not None and get_group_id(h) == fa_gidx:
                fa.append(b)
            else:
                other.append(b)
        if reverse:
            fa.reverse()
            other.reverse()
        return fa + other

    def _cleanup_load_request(self, req_id: str) -> int:
        """Release all load resources for a request.

        Shared between request_finished() and update_connector_output() paths.
        Removes the request from _reqs_to_load, cleans up event mappings,
        and frees CPU/GPU touch refs.

        Returns the number of blocks in the load if it had been issued to
        the worker, else 0 (never-issued loads are not counted as completed
        by the caller).
        """
        state = self._reqs_to_load.pop(req_id, None)
        if state is None:
            state = self._abandoned_reqs_to_load.pop(req_id, None)
        if state is None:
            return 0
        # Remove from load event mapping (only this req, not whole event)
        if state.load_event is not None:
            reqs = self._load_event_to_reqs.get(state.load_event)
            if reqs is not None:
                with contextlib.suppress(ValueError):
                    reqs.remove(req_id)
                if not reqs:
                    self._load_event_to_reqs.pop(state.load_event, None)

        if state.transfer_meta is not None:
            # Free CPU touch refs
            cpu_blks = [
                self.cpu_block_pool.blocks[bid]
                for bid in state.transfer_meta.cpu_block_ids
            ]
            if len(cpu_blks) > 1:  # dsv41 neon-ram-order
                cpu_blks = self._order_for_free(cpu_blks, reverse=True)
            self.cpu_block_pool.free_blocks(cpu_blks)
            # Free GPU touch refs
            assert self._gpu_block_pool is not None
            gpu_blks = [
                self._gpu_block_pool.blocks[bid]
                for bid in state.transfer_meta.gpu_block_ids
            ]
            if len(gpu_blks) > 1:  # dsv41 neon-ram-order
                gpu_blks = self._order_for_free(gpu_blks, reverse=True)
            self._gpu_block_pool.free_blocks(gpu_blks)

        if state.load_event is None:
            return 0
        return len(state.transfer_meta.gpu_block_ids)

    def reset(self) -> bool:
        """Abandon pending transfers and reset the CPU cache when safe.

        Worker-side DMA may still be using blocks after reset is requested.
        Keep those block refs pinned until the existing completion path reports
        the transfer finished, then release refs without caching abandoned
        capture results.
        """
        for stitched in self._pending_plans.values():  # dsv41 neon-cross-tier
            self._free_plan(stitched)
        self._pending_plans.clear()

        # dsv41 KVOX: in-flight evict stores are abandoned: their CPU blocks
        # stay pinned until every worker reported the copy, then are freed
        # without entering the CPU cache.
        self._abandoned_evict_events.update(self._evict_events)
        self._evict_events.clear()
        self._evict_inflight.clear()
        self._evict_discard()
        # dsv41 KVOX2 (_pc_events stays: the abandoned events unpin on completion)
        self.precopy._pc_done.clear()
        self.precopy._pc_cand = None
        self._evict_event_pending_counts = {
            event_idx: count
            for event_idx, count in self._evict_event_pending_counts.items()
            if event_idx in self._abandoned_evict_events
        }

        # Loads that have not been sent to the worker cannot have running DMA.
        # In-flight loads stay pinned and are cleaned up on completion.
        for req_id in list(self._reqs_to_load):
            state = self._reqs_to_load.pop(req_id)
            if state.load_event is None:
                self._reqs_to_load[req_id] = state
                self._cleanup_load_request(req_id)
            else:
                self._abandoned_reqs_to_load[req_id] = state
        # NOTE: _load_event_counter / _evict_event_counter are not reset as
        # they are monotonic and must stay ahead of the workers high-water
        # marks to avoid event index collisions

        if self._abandoned_reqs_to_load or self._abandoned_evict_events:  # dsv41 KVOX
            return False

        return self.cpu_block_pool.reset_prefix_cache()
