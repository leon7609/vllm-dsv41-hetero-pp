# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 kv pool: ``Dsv41BlockPool(BlockPool)``, the local state of the KV block pool.

Subclasses upstream ``v1/core/block_pool.py:BlockPool``; the upstream file keeps two seams
(``_num_tier_held``, ``_allow_resident_reuse``) and nothing else of ours.  ``get_new_blocks`` here is a full copy,
so the allocation needs no seam upstream.

  K1 fences (dsv41 B2)     ``b2_enable``, ``free_blocks(..., fence=)``, ``b2_advance``; a fenced group is always
                                the O(1) ``_B2OrderedBlockSet`` (DSV41_NEON_B2_UNFENCE_O1 / _CROSS_TIER folded)
  pins (dsv41 KVOX2)       ``pin``, ``num_pinned``, ``unpin_lru``, ``is_pinned``: a RAM pre-copy's blocks
  allocation policy             ``alloc_policy`` (``vllm.dsv41.kv.alloc``; None = the head of the free queue)
  evict listener (KVOX)    ``evict_listener(block)``: each cached block ``get_new_blocks`` reallocates, before
                                its hashes are cleared (not for ``evict_blocks`` / other callers of the evictor)
  evict counter (KVX S4)   ``kvx_evict`` (``v1/core/dsv41_kvx_evict.py``), attached by ``make_block_pool``
  stitched hit (neon cross-tier) ``_allow_resident_reuse = True``: ``cache_full_blocks`` skips a block that already
                                holds the same hash (a resident block a stitched hit reuses in place)

Hot-path overrides of upstream ``BlockPool`` methods (``get_new_blocks``, ``_maybe_evict_cached_block``,
``_insert_block_hash``, ``touch``) keep the RAM-tier edits inline to avoid per-block call overhead.
Re-check all four methods whenever syncing to a newer upstream vLLM commit.
"""
from collections.abc import Callable, Iterable, Sequence

from vllm.distributed.kv_events import MEDIUM_GPU
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.dsv41_kvx_evict import maybe_enable
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock


class _B2OrderedBlockSet:  # dsv41 neon-unfence-o1
    """Insertion-ordered block container with O(1) remove() by block_id (avoids O(N^2) list.remove on _b2_unfence)."""

    __slots__ = ("_d",)

    def __init__(self, blocks: Sequence[KVCacheBlock]) -> None:
        self._d: dict[int, KVCacheBlock] = {b.block_id: b for b in blocks}
        assert len(self._d) == len(blocks), "B2: duplicate block in fenced group"

    def remove(self, block: KVCacheBlock) -> None:
        del self._d[block.block_id]

    def __iter__(self):
        return iter(self._d.values())

    def __len__(self) -> int:
        return len(self._d)

    def __bool__(self) -> bool:
        return bool(self._d)


class Dsv41BlockPool(BlockPool):
    """The KV block pool of both tiers (the GPU pool and the RAM tier's pool; only the GPU pool is ``b2_enable``d)."""

    _allow_resident_reuse = True  # dsv41 neon-cross-tier: a stitched hit reuses resident blocks in place

    def __init__(
        self,
        num_gpu_blocks: int,
        enable_caching: bool,
        hash_block_size: int,
        enable_kv_cache_events: bool = False,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        medium: str = MEDIUM_GPU,
    ):
        super().__init__(
            num_gpu_blocks,
            enable_caching,
            hash_block_size,
            enable_kv_cache_events=enable_kv_cache_events,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            medium=medium,
        )
        # dsv41 B2 (K1, = GLM g140): fenced free list.  Every ref drop stamps the block with the releasing
        # request's fence (fp, fd) = (unprocessed P seq, unprocessed D seq), max-merged; a block whose last
        # reference drops with an unmet stamp waits in a fenced group (one per free call, insertion order) instead
        # of the free queue, until b2_advance(done) sees done[P] >= fp and done[D] >= fd.  A prefix hit on a fenced
        # block unfences it.  Off (the scheduler never calls b2_enable): unused.
        # dsv41 KVX S4: eviction / re-cache counter (dsv41_kvx_evict); None = off.
        self.kvx_evict = None
        # dsv41 KVOX: called with each cached block get_new_blocks is about to
        # reallocate, before its hashes are cleared (the CPU offload's evict-time
        # store sets it only while a B2 P is being built); None = off.
        self.evict_listener: Callable[[KVCacheBlock], None] | None = None
        # dsv41 KVOX2: blocks pinned for a background RAM pre-copy -> hit by a request while pinned
        self._pins: dict[int, bool] = {}
        # dsv41 v2 RAM3: the allocation policy while a B2 build allocates (vllm.dsv41.kv.alloc: PReservePolicy for a
        # P, DCursorPolicy for a D, installed by RamTier.build_begin): get_new_blocks takes from the free queue as the
        # policy says instead of from its head; None = the head of the free queue
        self.alloc_policy = None
        self.b2_enabled = False
        self._b2_done = (0, 0)
        self._b2_stamp: dict[int, tuple[int, int]] = {}  # block_id -> max fence of its ref drops
        self._b2_groups: dict[int, list] = {}  # gid -> [(fp, fd), _B2OrderedBlockSet(blocks), free tick]
        self._b2_gid_of: dict[int, int] = {}  # fenced block_id -> gid
        self._b2_next_gid = 0
        self.b2_num_fenced = 0
        self._b2_tick = 0  # free-call counter; LRU position of released hashed blocks
        self._b2_qtick: dict[int, int] = {}  # hashed block in the free queue -> its free tick

    def b2_enable(self) -> None:
        """K1 on (the pipeline runtime, PP >= 2: the scheduler calls it before any allocation)."""
        assert self.get_num_free_blocks() == self.num_gpu_blocks - 1, "B2: K1 enabled after use"
        self.b2_enabled = True

    # ------------------------------------------------------------------ allocation, eviction, hash insert
    # Guarded copies: no extra call layer per allocation, per evicted block or per hash.
    #
    # get_new_blocks: upstream BlockPool.get_new_blocks (upstream cf5cea2d block_pool.py:681-729).  Replaced: the take
    # (``popleft_n``) -> the build's allocation policy, else ``popleft_n``; then the K1 check.  Added: the evict
    # listener read once before the caching loops and called on each cached block before its eviction (both loops);
    # the counter's tick at the end.  The reuse notification (_notify_reuse) stays between the take and the loops.
    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """Get new blocks from the free block pool.

        Note that we do not check block cache in this function.

        Args:
            num_blocks: The number of blocks to allocate.

        Returns:
            A list of new block.

        """
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        policy = self.alloc_policy
        if policy is not None:  # dsv41 KVOX3: the build's allocation policy
            ret: list[KVCacheBlock] = policy.take(self, num_blocks)
        else:
            ret = self.free_block_queue.popleft_n(num_blocks)
        if self.b2_enabled:  # dsv41 B2 (K1): a stamped block never reaches the free queue
            for block in ret:
                assert block.block_id not in self._b2_stamp, ("K1: fenced block allocated", block.block_id)
                self._b2_qtick.pop(block.block_id, None)

        if self._reuse_watchers:
            self._notify_reuse(ret)

        # In order to only iterate the list once, we duplicated code a bit
        if self.enable_caching:
            listener = self.evict_listener  # dsv41 KVOX
            if self.metrics_collector:
                for block in ret:
                    if listener is not None and block.block_hash is not None:  # dsv41 KVOX
                        listener(block)
                    self._maybe_evict_cached_block(block)
                    assert block.ref_cnt == 0
                    block.ref_cnt = 1
                    self.metrics_collector.on_block_allocated(block)
            else:
                for block in ret:
                    if listener is not None and block.block_hash is not None:  # dsv41 KVOX
                        listener(block)
                    # Most blocks were never cached, so skip the call when possible.
                    if block.block_hash is not None:
                        self._maybe_evict_cached_block(block)
                    assert block.ref_cnt == 0
                    block.ref_cnt = 1
        else:
            for block in ret:
                assert block.ref_cnt == 0
                block.ref_cnt = 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        if self.kvx_evict is not None:  # dsv41 KVX S4: periodic line
            self.kvx_evict.tick(self)
        return ret

    # _maybe_evict_cached_block: upstream (upstream cf5cea2d block_pool.py:751-772).  Added: the counter's on_evict after the
    # removed events.  Every caller counts (get_new_blocks, evict_blocks, Mamba's checkpoint path); the listener is
    # get_new_blocks' only.
    def _maybe_evict_cached_block(self, block: KVCacheBlock) -> bool:
        """If a block is cached in `cached_block_hash_to_block`, we reset its hash
        metadata and evict it from the cache.

        Args:
            block: The block to evict.

        Returns:
            True if the block is evicted, False otherwise.

        """
        # Clean up metrics tracking first to prevent leaks
        if self.metrics_collector:
            self.metrics_collector.on_block_evicted(block)

        evicted_hashes = self._remove_cached_block_hashes(block)
        if not evicted_hashes:
            # The block doesn't have hash, eviction is not needed
            return False

        self._emit_block_removed_events(evicted_hashes)
        if self.kvx_evict is not None:  # dsv41 KVX S4
            self.kvx_evict.on_evict(evicted_hashes)
        return True

    # _insert_block_hash: upstream (upstream cf5cea2d block_pool.py:641-661).  Added: the counter's on_insert just before the
    # map insert, i.e. only for a hash that is really inserted (not after the two early returns).
    def _insert_block_hash(
        self,
        block_hash_with_group_id: BlockHashWithGroupId,
        block: KVCacheBlock,
        num_tokens: int | None,
    ) -> None:
        if block.block_hash is None:
            # A block without a hash has no entries in the cache yet.
            block.set_block_hash(block_hash_with_group_id, num_tokens=num_tokens)
        elif (
            block.block_hash == block_hash_with_group_id
            or self.cached_block_hash_to_block.contain(
                block_hash_with_group_id, block.block_id
            )
        ):
            return
        else:
            self.cached_block_hashes_by_block.setdefault(block.block_id, set()).add(
                block_hash_with_group_id
            )
        if self.kvx_evict is not None:  # dsv41 KVX S4
            self.kvx_evict.on_insert(block_hash_with_group_id)
        self.cached_block_hash_to_block.insert(block_hash_with_group_id, block)

    # ------------------------------------------------------------------ prefix hits and pins
    # touch: upstream BlockPool.touch (upstream cf5cea2d block_pool.py:774-792).  Added: the pinned-hit mark.  Replaced: the
    # free-queue removal of a ref-0 block -> unfence it if it is fenced (K1), else the removal and its tick.
    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        """Touch a block increases its reference count by 1, and may remove
        the block from the free queue. This is used when a block is hit by
        another request with the same prefix.

        Args:
            blocks: A list of blocks to touch.

        """
        for block in blocks:
            if block.is_null:
                continue
            if self._pins and block.block_id in self._pins:  # dsv41 KVOX2: hit while pinned
                self._pins[block.block_id] = True
            # ref_cnt=0 means this block is in the free list (i.e. eviction
            # candidate), so remove it.
            if block.ref_cnt == 0:
                if self.b2_enabled and block.block_id in self._b2_gid_of:  # dsv41 B2 (K1): hit on a fenced block
                    self._b2_unfence(block)  # keeps its stamp; the next ref drop max-merges it
                else:
                    self.free_block_queue.remove(block)
                    if self.b2_enabled:
                        self._b2_qtick.pop(block.block_id, None)
            block.ref_cnt += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_accessed(block)

    def pin(self, blocks) -> list:  # dsv41 KVOX2
        """Pin free-queue blocks for a background RAM pre-copy: out of the free queue (no allocation can take them),
        one reference, no access counted.  Returns their K1 free ticks (their LRU place)."""
        q = self.free_block_queue
        ticks = []
        for block in blocks:
            bid = block.block_id
            assert block.ref_cnt == 0 and not block.is_null and block.prev_free_block is not None, (
                "KVOX2: pin of a block not in the free queue", bid)
            assert bid not in self._b2_gid_of and bid not in self._pins, ("KVOX2: pin of a fenced / pinned block", bid)
            q.remove(block)
            ticks.append(self._b2_qtick.pop(bid, None))
            block.ref_cnt = 1
            self._pins[bid] = False
        return ticks

    def num_pinned(self) -> int:  # dsv41 KVOX2
        """Pinned blocks no request holds: free again once their copies are confirmed."""
        blocks = self.blocks
        return sum(1 for bid in self._pins if blocks[bid].ref_cnt == 1)

    def unpin_lru(self, blocks, ticks, walk_max: int) -> tuple:  # dsv41 KVOX2
        """Release the pins of `blocks` (every rank's copy of them is confirmed).  A block nobody else holds goes
        back where LRU had it, NOT to the tail: before the first hashed free block freed with it or after it (its K1
        free tick; None = right after the unhashed front).  The whole set is merged in ONE walk from the head, in tick order,
        at most `walk_max` nodes: O(N log N + walk).  A block hit while pinned (just used), K1-stamped by a request
        that released it, or unhashed by a prefix-cache reset is released the normal (K1) way instead.  Returns
        (blocks back at their LRU place, ids of blocks hit while pinned)."""
        pins = self._pins
        lru, hit = [], set()
        for i, (block, tick) in enumerate(zip(blocks, ticks)):
            bid = block.block_id
            if pins.pop(bid):
                hit.add(bid)
            block.ref_cnt -= 1
            assert block.ref_cnt >= 0, ("KVOX2: unpin underflow", bid)
            if block.ref_cnt != 0 or block.is_null:
                continue  # a request holds it: its own release decides
            assert bid not in self._b2_gid_of, ("KVOX2: a pinned block in the fenced list", bid)
            if bid in hit or bid in self._b2_stamp or block.block_hash is None:
                block.ref_cnt += 1
                self._b2_free_blocks([block], None)
                continue
            lru.append((-1 if tick is None else tick, i, tick, block))
        lru.sort(key=lambda x: (x[0], x[1]))
        q = self.free_block_queue
        qtick = self._b2_qtick
        tail = q.fake_free_list_tail
        node = q.fake_free_list_head.next_free_block
        n = 0
        for _, _, tick, block in lru:
            while node is not tail and n < walk_max:
                t = qtick.get(node.block_id)
                if t is not None and (tick is None or t >= tick):  # ahead of its same-tick peers (head picks)
                    break
                node = node.next_free_block
                n += 1
            prev = node.prev_free_block
            block.prev_free_block, block.next_free_block = prev, node
            prev.next_free_block = block
            node.prev_free_block = block
            if tick is not None:
                qtick[block.block_id] = tick
        q.num_free_blocks += len(lru)
        return [x[3] for x in lru], hit

    def is_pinned(self, block_id: int) -> bool:  # dsv41 KVOX2
        """A RAM pre-copy pins the block (whether or not a request also holds it)."""
        return block_id in self._pins

    def _num_tier_held(self) -> int:  # dsv41 KVOX2: a pre-copy's pins hold no request's KV (its copy only reads)
        return self.num_pinned() if self._pins else 0

    # ------------------------------------------------------------------ K1 fences
    def free_blocks(
        self,
        ordered_blocks: Iterable[KVCacheBlock],
        evict_first: bool = False,
        fence: tuple[int, int] | None = None,  # dsv41 B2 (K1)
    ) -> None:
        """``BlockPool.free_blocks`` with the K1 fence: once ``b2_enable``d every free goes through
        ``_b2_free_blocks`` (``evict_first`` is not part of it); before, the fence is ignored."""
        if self.b2_enabled:  # dsv41 B2 (K1)
            assert not evict_first, "B2: evict_first is not part of the K1 free path"
            self._b2_free_blocks(ordered_blocks, fence)
            return
        super().free_blocks(ordered_blocks, evict_first)

    def _b2_free_blocks(self, ordered_blocks, fence) -> None:  # dsv41 B2 (K1)
        """free_blocks with a fence: blocks whose stamp is met go to today's two buckets in today's order; the
        others form one fenced group (fence = max of their stamps)."""
        fp, fd = fence if fence is not None else (0, 0)
        dp, dd = self._b2_done
        stamp = self._b2_stamp
        blocks_to_evict_last = []
        blocks_to_evict_first = []
        fenced = []
        gp = gd = 0
        self._b2_tick += 1
        tick = self._b2_tick
        qtick = self._b2_qtick
        for block in ordered_blocks:
            if block.is_null:  # never pooled; its ref_cnt is not maintained
                continue
            assert block.pool is None or block.pool is self._weak_self, "B2: a block of another pool"
            block.ref_cnt -= 1
            bid = block.block_id
            s = stamp.get(bid)
            if fp or fd:
                s = (fp, fd) if s is None else (max(s[0], fp), max(s[1], fd))
                stamp[bid] = s
            if block.ref_cnt != 0:
                continue
            if s is not None and (s[0] > dp or s[1] > dd):
                fenced.append(block)
                gp, gd = max(gp, s[0]), max(gd, s[1])
                continue
            if s is not None:
                del stamp[bid]
            if block.block_hash is None or not self.enable_caching:
                blocks_to_evict_first.append(block)
                qtick.pop(bid, None)
            else:
                blocks_to_evict_last.append(block)
                qtick[bid] = tick
        self.free_block_queue.prepend_n(blocks_to_evict_first)
        self.free_block_queue.append_n(blocks_to_evict_last)
        if fenced:
            gid = self._b2_next_gid
            self._b2_next_gid += 1
            self._b2_groups[gid] = [
                (gp, gd),
                _B2OrderedBlockSet(fenced),
                tick,
            ]  # dsv41 neon-unfence-o1: always the O(1) set
            for block in fenced:
                self._b2_gid_of[block.block_id] = gid
            self.b2_num_fenced += len(fenced)

    def _b2_unfence(self, block: KVCacheBlock) -> None:  # dsv41 B2 (K1)
        gid = self._b2_gid_of.pop(block.block_id)
        group = self._b2_groups[gid]
        group[1].remove(block)
        if not group[1]:
            del self._b2_groups[gid]
        self.b2_num_fenced -= 1

    def b2_advance(self, done) -> int:  # dsv41 B2 (K1)
        """Release every fenced group whose fence `done` = (done[P], done[D]) now meets, in insertion order, each
        into today's buckets: unhashed to the front (LIFO reuse); hashed into the LRU tail at the place of their
        FREE time, i.e. before hashed blocks freed later.  Returns the number of blocks released."""
        dp, dd = done
        assert dp >= self._b2_done[0] and dd >= self._b2_done[1], ("K1: done went backwards", done)
        self._b2_done = (dp, dd)
        if not self._b2_groups:
            return 0
        ready = [gid for gid, g in self._b2_groups.items() if g[0][0] <= dp and g[0][1] <= dd]
        n = 0
        for gid in ready:
            _, blocks, gtick = self._b2_groups.pop(gid)
            first, last = [], []
            for block in blocks:
                del self._b2_gid_of[block.block_id]
                self._b2_stamp.pop(block.block_id, None)
                assert block.ref_cnt == 0, ("K1: referenced block in the fenced list", block.block_id)
                if block.block_hash is None or not self.enable_caching:
                    first.append(block)
                else:
                    last.append(block)
            self.free_block_queue.prepend_n(first)
            if last:
                self._b2_insert_lru(last, gtick)
            n += len(blocks)
        self.b2_num_fenced -= n
        return n

    def _b2_insert_lru(self, blocks, gtick) -> None:  # dsv41 B2 (K1)
        """Link hashed `blocks` (freed at tick `gtick`) into the free queue right before the first hashed block
        freed after them; walking from the tail stops at unhashed / older blocks (no or lower tick)."""
        q = self.free_block_queue
        qtick = self._b2_qtick
        node = q.fake_free_list_tail.prev_free_block
        while node is not q.fake_free_list_head and qtick.get(node.block_id, -1) > gtick:
            node = node.prev_free_block
        nxt = node.next_free_block
        prev = node
        for b in blocks:
            b.prev_free_block = prev
            prev.next_free_block = b
            prev = b
            qtick[b.block_id] = gtick
        prev.next_free_block = nxt
        nxt.prev_free_block = prev
        q.num_free_blocks += len(blocks)


def make_block_pool(
    *,
    kv_cache_config,
    num_gpu_blocks: int,
    enable_caching: bool,
    hash_block_size: int,
    enable_kv_cache_events: bool = False,
    metrics_collector: KVCacheMetricsCollector | None = None,
    num_hash_lookahead_tokens: int = 0,
) -> Dsv41BlockPool:
    """The KV cache coordinator's block pool (both tiers: the scheduler's GPU pool and the RAM tier's pool), with
    its prefix-cache eviction counter attached (dsv41 KVX S4, ``dsv41_kvx_evict.maybe_enable``)."""
    pool = Dsv41BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=enable_caching,
        hash_block_size=hash_block_size,
        enable_kv_cache_events=enable_kv_cache_events,
        metrics_collector=metrics_collector,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
    )
    maybe_enable(pool, kv_cache_config, enable_caching)  # dsv41 KVX
    return pool
