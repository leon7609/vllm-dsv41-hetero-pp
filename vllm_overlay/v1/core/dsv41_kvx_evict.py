# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 KVX S4: prefix-cache eviction counter (observation only).

    DSV41_KVX_EVICT_S=<seconds>      one cumulative line every <seconds> (from block allocation; 0 = off; a
                                     diagnostic of vllm.dsv41.config, default 60 = production)
    remembered evicted block hashes: 4 x pool blocks (dsv41 v2: DSV41_KVX_EVICT_TRACK folded to its default)

Counts, per KV cache group, in the scheduler's BlockPool:
  * evicted   -- cached block hashes dropped because their block was reallocated (LRU eviction);
  * inserted  -- block hashes newly cached (full blocks a request computed; also the rare re-point of a block's
                 hashes to a private copy, BlockPool.move_block_hashes);
  * recached  -- inserted hashes that had been evicted earlier and were still remembered, i.e. prefix KV the
                 engine computed again after the cache squeezed it out ("evicted-then-rehit"); x the group's
                 block size = tokens recomputed because of the eviction.
plus the number of physical blocks that lost their hashes.  The remembered set is a FIFO of the last
4 x pool blocks evicted hashes (four pool turnovers), so "recached" is a lower bound for reuse
after longer gaps.  Cost: one dict operation per evicted / inserted hash; the BlockPool hooks are a single
`is not None` test when off.  Pure Python (no torch), imported by vllm.dsv41.kv.pool, whose make_block_pool() calls
maybe_enable(), a no-op unless DSV41_KVX_EVICT_S > 0.

Line (cumulative since boot):
    dsv41 KVX evict: pool <blocks> free <blocks> cached_hashes <n> evicted_blocks <n> evicted <per group>
    inserted <per group> recached <per group> recached_tokens <n> (group <g>, block <b>) tracked <n>/<cap>
    forgotten <n>
"""
import collections
import time

from vllm.dsv41 import config
from vllm.logger import init_logger

logger = init_logger(__name__)


def _group(key: bytes) -> int:
    # BlockHashWithGroupId = hash bytes + 4-byte big-endian group id (kv_cache_utils.make_block_hash_with_group_id)
    return int.from_bytes(key[-4:], "big", signed=False)


class EvictCounter:
    def __init__(self, period_s: int, track_cap: int, block_sizes: list, num_gpu_blocks: int):
        n = len(block_sizes)
        self.period = float(period_s)
        self.cap = int(track_cap)
        self.block_sizes = [int(b) for b in block_sizes]
        self.num_gpu_blocks = int(num_gpu_blocks)
        # headline group: the largest block (DSV4.1: the full / compressed group, 128 tokens per block)
        self.head = max(range(n), key=lambda g: (self.block_sizes[g], -g)) if n else 0
        self.evicted = [0] * n
        self.inserted = [0] * n
        self.recached = [0] * n
        self.evicted_blocks = 0
        self.forgotten = 0
        self.track: collections.OrderedDict = collections.OrderedDict()
        self.next = 0.0
        self.lines = 0
        self.stamp = False  # dsv41 COLDDIAG sets it: track values = monotonic eviction time instead of None

    def _grow(self, g: int) -> None:
        while g >= len(self.evicted):
            for lst in (self.evicted, self.inserted, self.recached):
                lst.append(0)
            self.block_sizes.append(0)

    def on_evict(self, hashes) -> None:
        """A cached block was reallocated; `hashes` are the BlockHashWithGroupId keys it lost."""
        self.evicted_blocks += 1
        track = self.track
        t = time.monotonic() if self.stamp else None  # dsv41 COLDDIAG: eviction time, else None as before
        for key in hashes:
            g = _group(key)
            if g >= len(self.evicted):
                self._grow(g)
            self.evicted[g] += 1
            if key in track:
                track.move_to_end(key)
                if t is not None:  # dsv41 COLDDIAG
                    track[key] = t
            else:
                track[key] = t
                if len(track) > self.cap:
                    track.popitem(last=False)
                    self.forgotten += 1

    def on_insert(self, key) -> None:
        """A block hash is newly cached (prefix computed by a request)."""
        g = _group(key)
        if g >= len(self.inserted):
            self._grow(g)
        self.inserted[g] += 1
        if key in self.track:
            del self.track[key]
            self.recached[g] += 1

    def recached_tokens(self) -> int:
        return self.recached[self.head] * self.block_sizes[self.head] if self.recached else 0

    def tick(self, block_pool) -> None:
        now = time.monotonic()
        if now < self.next:
            return
        self.next = now + self.period
        self.lines += 1
        logger.info(
            "dsv41 1020 KVX evict: pool %d free %d cached_hashes %d evicted_blocks %d evicted %s inserted %s "
            "recached %s recached_tokens %d (group %d, block %d) tracked %d/%d forgotten %d",
            self.num_gpu_blocks,
            block_pool.get_num_free_blocks(),
            len(block_pool.cached_block_hash_to_block),
            self.evicted_blocks,
            self.evicted,
            self.inserted,
            self.recached,
            self.recached_tokens(),
            self.head,
            self.block_sizes[self.head] if self.block_sizes else 0,
            len(self.track),
            self.cap,
            self.forgotten,
        )


def maybe_enable(block_pool, kv_cache_config, enable_caching: bool):
    """dsv41 KVX S4: attach a counter to the scheduler's BlockPool when DSV41_KVX_EVICT_S > 0."""
    period = config.get("DSV41_KVX_EVICT_S")
    if period <= 0:
        return None
    if not enable_caching:
        raise RuntimeError("dsv41 1020 KVX: DSV41_KVX_EVICT_S needs prefix caching on")
    block_sizes = [g.kv_cache_spec.block_size for g in kv_cache_config.kv_cache_groups]
    cap = 4 * int(block_pool.num_gpu_blocks)  # dsv41 v2: DSV41_KVX_EVICT_TRACK folded to its default
    counter = EvictCounter(period, cap, block_sizes, block_pool.num_gpu_blocks)
    block_pool.kvx_evict = counter
    logger.info(
        "dsv41 1020 KVX S4: prefix-cache eviction counter on: line every %d s, remembers %d evicted hashes, "
        "group block sizes %s (headline group %d)",
        period,
        cap,
        block_sizes,
        counter.head,
    )
    return counter
