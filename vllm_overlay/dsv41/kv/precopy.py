# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 kv: the RAM tier's background pre-copy.

Moved from legacy ``v1/simple_kv_offload/manager.py`` 1202-1399 (and the state of 457-473): a bounded window at the
head of the GPU free queue (the next blocks any P or D build would evict) is copied to RAM while P's are sent; the
evict-time store (capture, ``tier.RamTier``) stays the fallback for blocks not yet covered.  The copied GPU blocks
are pinned (out of the free queue) until every rank copied them, then go back to their LRU place, so no build can
reallocate (and write) a block whose copy may still be reading it.

Folded switches (production): pre-copy on, armed on every sent P (``precopy_busy``), no RPK scan counters.  A
pre-copy event shares the capture events' id space, in-flight set and completion path: those belong to the tier and
are reached through ``self.tier``.

RAM3 pre-copy ahead of the 256-block decode cushion: the
window is counted BEHIND the D cushion (``tier._d_cushion`` = R, the first R RAM-backed cached blocks of the free
queue, which a P build passes over and a D build takes), so the pre-copy runs ahead of the blocks the next P builds
take; if the cushion were counted inside the scan window (reserve == window == 256) the scan would end where the cushion
ends and the P captured those blocks itself (41K -> 67K in the replay hour).  ``precopy_wanted`` returns at once
while the pressure pause holds (no idle signature latched then).

Values: window ``W = min(_PRECOPY_WINDOW, the per-round allocation bound)``, at most ``min(64, W)`` pinned
(one event), no pin below ``min(W, 256)`` free GPU blocks, unpin walk ``max(4 W + 64, 4 max(W, R + 64) + 64,
4 (R + W) + 64)`` nodes (2,112 with R = W = 256), a scan at most every 50 ms over at most ``max(4 (R + W), 2048)``
nodes, no new pins for 1 s after an allocation waited on pins.
"""
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.config import VllmConfig
from vllm.dsv41.kv.route_c import is_scratch_window
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import (
    BlockHashWithGroupId,
    get_group_id,
    resolve_dcp_kv_block_size,
)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig


@dataclass(frozen=True)
class EvictCapture:
    """dsv41 KVOX: a GPU block's prefix-cache identity, snapshotted when
    the block pool reallocated it (before its hashes were cleared)."""

    block_id: int
    block_hash: BlockHashWithGroupId
    num_tokens: int | None
    secondary_hashes: tuple[BlockHashWithGroupId, ...]


_PRECOPY_WINDOW = 256  # original DSV41_KV_PRECOPY_WINDOW
_PRECOPY_RESERVE_CAP = 256  # dsv41 neon-d-reserve: cap independent of the scan window
_PRECOPY_HOLD_S = 1.0

# dsv41 KVOX2: one event's blocks at most (OLD dsv41_precopy_event_blocks, 64) and the scan interval (OLD
# dsv41_precopy_interval_ms, 50); production never set either key.
_PRECOPY_EVENT_BLOCKS = 64
_PRECOPY_INTERVAL_S = 0.05


class Precopy:
    """The pre-copy state and decisions of one RAM tier (``RamTier.precopy``)."""

    def __init__(self, tier, kv_cache_config: "KVCacheConfig", vllm_config: VllmConfig):
        self.tier = tier
        # a small explicit scan window; the per-round allocation bound only caps it (v2: on the real
        # layout the bound is 3,530 blocks = 9.5 % of the pool)
        self._pc_window = min(
            _PRECOPY_WINDOW,
            self._estimate_precopy_window(kv_cache_config, vllm_config, tier.cp_world_size, True),
        )
        # pins = one event's blocks (what the workers have queued or in flight), never the whole window
        self._pc_max_pinned = min(_PRECOPY_EVENT_BLOCKS, self._pc_window)
        self._pc_reserve = self._pc_window  # never pin below this many free GPU blocks
        self._pc_walk_max = 4 * self._pc_window + 64  # unpin: LRU position search bound (one walk per event)
        # dsv41 neon-d-reserve: decouple _pc_reserve from _pc_window so a larger window/cushion never starves precopy
        # at moderate free; the unpin walk reaches a block's LRU place behind the cushion
        cushion = tier._d_cushion
        self._pc_reserve = min(self._pc_reserve, _PRECOPY_RESERVE_CAP)
        eff_win = max(self._pc_window, cushion + self._pc_max_pinned)
        self._pc_walk_max = max(self._pc_walk_max, 4 * eff_win + 64)
        # dsv41 ram3-pc-ahead: the window is counted behind the cushion, so the walk must reach that depth
        depth = cushion + self._pc_window
        self._pc_walk_max = max(self._pc_walk_max, 4 * depth + 64)
        self._pc_hold_s = _PRECOPY_HOLD_S
        self._pc_hold_until = 0.0  # no new pins before this (an allocation waited on pins)
        self._pc_flush = False  # this P's pre-copy may be issued at once (nothing decodes: no hop to protect)
        self._pc_ev_flush = False
        self._pc_interval_s = _PRECOPY_INTERVAL_S
        self._pc_next_scan = 0.0
        self._pc_idle_sig: tuple | None = None  # free-queue signature of the last scan that found nothing
        self._pc_armed = False  # set per sent P build by the scheduler
        self._pc_cand: list[KVCacheBlock] | None = None  # candidates of the last scan (this build)
        self._pc_pinned = 0
        # pre-copy event -> K1 free ticks of its GPU blocks at pin time (their LRU place); survives reset()
        self._pc_events: dict[int, list[int | None]] = {}
        # GPU block id -> (hash, free tick) of a completed pre-copy whose block went back to the free queue
        self._pc_done: dict[int, tuple[BlockHashWithGroupId, int | None]] = {}

    @staticmethod
    def _estimate_precopy_window(
        kv_cache_config: "KVCacheConfig", vllm_config: VllmConfig, cp_world_size: int = 1, replay: bool = False
    ) -> int:
        """dsv41 KVOX2: blocks the builds of one pipeline round can allocate, at most: a P chunk
        (max_num_batched_tokens) plus a D of every seat with its draft lookahead (1 + num_speculative_tokens per
        seat), over each prefix-cacheable group, times the micro-batches in flight on both channels (2 x pp).
        A sync load allocates its whole external range at admission and is NOT bounded by this (the evict-time
        store covers the rest).
        dsv41 RPK (`replay`): the bounded-replay sliding-window groups are not prefix-cacheable, but their
        blocks for every scheduled token come from the same free queue (the shape of vLLM #64229 for the lazy
        target), so they count too."""
        sc = vllm_config.scheduler_config
        chunk = int(getattr(sc, "max_num_batched_tokens", 0) or 0)
        seats = int(getattr(sc, "max_num_seqs", 0) or 0)
        spec = getattr(vllm_config, "speculative_config", None)
        k = int(getattr(spec, "num_speculative_tokens", 0) or 0) if spec is not None else 0
        pp = int(getattr(vllm_config.parallel_config, "pipeline_parallel_size", 1) or 1)
        per_round = 0
        for g in kv_cache_config.kv_cache_groups:
            spec_g = g.kv_cache_spec
            if not spec_g.prefix_cacheable and not (
                replay and (spec_g.prefix_replay_tokens > 0 or is_scratch_window(spec_g))
            ):
                continue  # dsv41 route C: the scratch window groups allocate from the same queue (replay = tails)
            bs = resolve_dcp_kv_block_size(spec_g, cp_world_size)
            per_round += cdiv(chunk, bs) + 1 + seats * cdiv(1 + k, bs)
        return max(1, 2 * pp * per_round)

    # ------------------------------------------------------------------ the scheduler's three calls (via the tier)
    def precopy_arm(self, quiet: bool, flush: bool = False) -> None:
        """The scheduler, before this sent P's metadata: every sent P may carry a pre-copy (dsv41 KVOX3
        precopy_busy); may the workers issue it at once?  A flush (all chunks at once) needs a quiet P (no prefill
        in flight: a prefill's hops share the copy engine) and nothing decoding."""
        self._pc_armed = True
        self._pc_flush = bool(flush and quiet)

    def precopy_pressure(self, now: float | None = None) -> None:
        """An allocation waits on pinned blocks: no new pins for a while (the outstanding ones drain within one
        event's copy and report, so the wait is bounded)."""
        now = time.monotonic() if now is None else now
        self._pc_hold_until = now + self._pc_hold_s
        self.tier.evict_stats["pc_pressure"] += 1

    def precopy_wanted(self, now: float | None = None) -> bool:
        """A quiet P build without other work: is a pre-copy due (interval passed, the window holds a block not
        yet in RAM, pins and free blocks allow it)?  Scans at most once per interval; the candidates are kept for
        this build's metadata."""
        now = time.monotonic() if now is None else now
        if now < self._pc_next_scan:
            return False
        self._pc_next_scan = now + self._pc_interval_s
        if now < self._pc_hold_until:  # dsv41 neon-d-reserve: never latch idle_sig during hold
            return False
        sig = self._pc_sig()
        if sig == self._pc_idle_sig:
            return False  # nothing allocated, freed or hit since the last scan found nothing to copy
        self._pc_cand = self._pc_scan(now) or None
        self._pc_idle_sig = None if self._pc_cand is not None else self._pc_sig()
        return self._pc_cand is not None

    # ------------------------------------------------------------------ scan, pin, settle
    def _pc_sig(self) -> tuple:
        gpu = self.tier._gpu_block_pool
        assert gpu is not None
        head = gpu.free_block_queue.fake_free_list_head.next_free_block
        return (head.block_id, gpu.get_num_free_blocks(), self._pc_pinned, len(self._pc_done),
                self.tier.cpu_block_pool.get_num_free_blocks())

    def _pc_budget(self, now: float | None = None) -> int:
        assert self.tier._gpu_block_pool is not None
        if (time.monotonic() if now is None else now) < self._pc_hold_until:
            return 0
        free = self.tier._gpu_block_pool.get_num_free_blocks()
        budget = min(
            self._pc_max_pinned - self._pc_pinned,
            free - self._pc_reserve,
            self.tier.cpu_block_pool.get_num_free_blocks(),
        )
        if budget <= 0 and self._pc_max_pinned - self._pc_pinned > 0:
            self.tier.evict_stats["pc_low_free"] += 1
        return budget

    def _pc_scan(self, now: float | None = None) -> "list[KVCacheBlock]":
        """The pre-copy candidates in the GPU free queue (eviction order: what the next allocations take): cached
        blocks of a prefix-cacheable group, neither in RAM nor in flight, counted behind the D cushion (RAM3).  The
        first R such blocks that ARE in RAM or in flight are the cushion and do not count toward the window; an
        un-copied block met before the cushion is full is already a candidate; behind the cushion every cached block
        counts 1.  Stops at W counted blocks, at the pin budget's worth of candidates, or after
        max(4 (R + W), 2048) nodes.  Also settles _pc_done (a block evicted, or hit again -- held, or freed again
        with a newer tick -- since its pre-copy)."""
        gpu = self.tier._gpu_block_pool
        if gpu is None:
            return []
        self._pc_settle()
        budget = self._pc_budget(now)
        if budget <= 0:
            return []
        cpu_map = self.tier.cpu_block_pool.cached_block_hash_to_block
        picks: list[KVCacheBlock] = []
        cushion = self.tier._d_cushion  # dsv41 ram3-pc-ahead: the window is counted behind the D cushion
        window = self._pc_window
        node_limit = max(4 * (cushion + window), 2048)
        evict_groups, inflight = self.tier._evict_groups, self.tier._evict_inflight
        backed_seen = cached_seen = 0
        for covered, node in enumerate(gpu.free_block_queue.iter_blocks_after(None)):
            if covered >= node_limit or cached_seen >= window or len(picks) >= budget:
                break
            h = node.block_hash
            if h is None or node.is_null or get_group_id(h) not in evict_groups:
                continue
            if h in inflight or cpu_map.get_one_block(h) is not None:
                if backed_seen < cushion:
                    backed_seen += 1  # the cushion: a P build passes over it, a D build takes it
                else:
                    cached_seen += 1
                continue
            cached_seen += 1
            picks.append(node)
        self.tier.evict_stats["ram3_pc_scans"] += 1
        self.tier.evict_stats["ram3_pc_scan_blocks"] += backed_seen + cached_seen
        return picks

    def _pc_settle(self) -> None:
        gpu = self.tier._gpu_block_pool
        assert gpu is not None
        st = self.tier.evict_stats
        qtick = gpu._b2_qtick
        for bid, (h, tick) in list(self._pc_done.items()):
            blk = gpu.blocks[bid]
            if blk.block_hash != h:
                del self._pc_done[bid]  # evicted outside a listened build (never under B2)
                st["pc_lost"] += 1
            elif blk.ref_cnt > 0 or qtick.get(bid) != tick:
                del self._pc_done[bid]  # hit again on the GPU before its eviction: the copy was not needed
                st["pc_hit"] += 1

    def _prepare_precopy(self) -> tuple[int, list[int], list[int]]:
        """Pin the candidates (scanned by precopy_wanted in this build, or now) and allocate their RAM blocks:
        one pre-copy event, completed like an evict event (every worker reports it)."""
        cand = self._pc_cand
        if cand is None:
            if time.monotonic() < self._pc_next_scan:
                return -1, [], []
            self._pc_next_scan = time.monotonic() + self._pc_interval_s
            cand = self._pc_scan()
        gpu = self.tier._gpu_block_pool
        assert gpu is not None
        # this build's allocations ran after the scan: keep only blocks still cached and IN the free queue (a block
        # reallocated, re-hashed and freed under an unmet K1 fence has ref 0 but may still be written)
        cpu_map = self.tier.cpu_block_pool.cached_block_hash_to_block
        picks = [
            b for b in cand
            if b.ref_cnt == 0 and b.prev_free_block is not None and b.block_id not in gpu._b2_gid_of
            and b.block_hash is not None and b.block_hash not in self.tier._evict_inflight
            and cpu_map.get_one_block(b.block_hash) is None
        ]
        picks = picks[: max(0, self._pc_budget())]
        if not picks:
            return -1, [], []
        captures = [
            EvictCapture(
                block_id=b.block_id,
                block_hash=b.block_hash,
                num_tokens=b.block_hash_num_tokens,
                secondary_hashes=tuple(gpu.cached_block_hashes_by_block.get(b.block_id, ())),
            )
            for b in picks
        ]
        ticks = gpu.pin(picks)  # pinned: out of the free queue, no build can reallocate them
        cpu_blocks = self.tier.cpu_block_pool.get_new_blocks(len(picks))
        event = self.tier._evict_event_counter
        self.tier._evict_event_counter += 1
        self.tier._evict_events[event] = [(cap, blk.block_id) for cap, blk in zip(captures, cpu_blocks)]
        self._pc_events[event] = ticks
        self.tier._evict_inflight.update(cap.block_hash for cap in captures)
        self._pc_pinned += len(picks)
        st = self.tier.evict_stats
        st["pc_issued"] += len(picks)
        st["pc_events"] += 1
        self._pc_ev_flush = self._pc_flush
        return event, [cap.block_id for cap in captures], [blk.block_id for blk in cpu_blocks]

    def _pc_unpin(self, event_idx: int, entries, stored: bool) -> None:
        """Every worker copied a pre-copy event (or it was abandoned): release the GPU pins in one merge walk.  A
        block whose pin was its last reference goes back to its LRU place; one a request hit meanwhile goes the
        normal way (held, or the LRU tail)."""
        ticks = self._pc_events.pop(event_idx)
        gpu = self.tier._gpu_block_pool
        assert gpu is not None
        blocks = [gpu.blocks[cap.block_id] for cap, _ in entries]
        back, hit = gpu.unpin_lru(blocks, ticks, self._pc_walk_max)
        self._pc_pinned -= len(blocks)
        assert self._pc_pinned >= 0
        if not stored:
            return
        self.tier.evict_stats["pc_hit"] += len(hit)  # hit while its copy was in flight: the copy was not needed
        cpu_map = self.tier.cpu_block_pool.cached_block_hash_to_block
        for block, tick in zip(back, (gpu._b2_qtick.get(b.block_id) for b in back)):
            if cpu_map.get_one_block(block.block_hash) is not None:
                self._pc_done[block.block_id] = (block.block_hash, tick)

    def _pc_on_evict(self, block: "KVCacheBlock", d: bool) -> None:
        """A build reallocates `block`: was it pre-copied (and is its RAM copy still there)?"""
        got = self._pc_done.pop(block.block_id, None)
        if got is None or got[0] != block.block_hash:
            return
        if self.tier.cpu_block_pool.cached_block_hash_to_block.get_one_block(block.block_hash) is not None:
            self.tier.evict_stats["pc_evicted_d" if d else "pc_evicted_p"] += 1
        else:
            self.tier.evict_stats["pc_cpu_gone"] += 1  # its RAM copy was evicted first: the fallback handles it
