# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 kv alloc: allocation policies for ``Dsv41BlockPool.alloc_policy``.

``pool.alloc_policy is None``: ``get_new_blocks`` takes from the head of the free queue (``popleft_n``).  Otherwise
it calls ``alloc_policy.take(pool, num_blocks)``, after the free-count check and before the K1 check.  The RAM tier
(``tier.RamTier.build_begin``) sets one at a build's start and clears it at the end; every ``take`` of one build
shares the policy object's state.

The free queue, head = evicted first:

  [unhashed] [cushion: the first R RAM-backed cached blocks] [pre-copy runway: W cached blocks behind it] [the rest]
   P, D first  a P passes over them; a D takes them            pre-copy picks un-copied ones; P takes from here,
                                                                capturing the un-copied ones itself

  PReservePolicy   a P build's allocation (dsv41 neon-d-reserve, legacy ``block_pool.py:_neon_p_popleft_reserved``)
  DCursorPolicy    a D build's allocation (dsv41 KVOX3 d_alloc_skip with the neon-d-reserve cursor, legacy
                   ``block_pool.py:_dsv41_popleft_filtered``' cursor branch)

Both policies unpack the P/D filter state and D cursor into policy-owned fields and were validated across
multi-hour replay and content-consistency suites.
"""
from collections import Counter
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock, get_group_id

if TYPE_CHECKING:
    from vllm.dsv41.kv.pool import Dsv41BlockPool


class AllocPolicy(Protocol):
    def take(self, pool: "Dsv41BlockPool", num_blocks: int) -> list[KVCacheBlock]: ...


class PReservePolicy:
    """A P build's allocation: ``is_d_safe(hash)`` = the cached block is RAM-backed (a capturable group whose copy
    the RAM table holds); ``headroom_fn()`` = how many more un-copied blocks this build may capture (capture budget
    and RAM free blocks, less what it captured so far); ``state`` = ``[cursor node, cushion left]``, shared by every
    ``take`` of the build (the cushion starts at ``min(R, num_gpu_blocks // 4)``); ``stats`` counts
    ``neon_p_reserved_skip``."""

    __slots__ = ("is_d_safe", "headroom_fn", "state", "stats")

    def __init__(
        self,
        is_d_safe: Callable[[BlockHashWithGroupId], bool],
        headroom_fn: Callable[[], int],
        state: list,
        stats: Counter,
    ) -> None:
        self.is_d_safe = is_d_safe
        self.headroom_fn = headroom_fn
        self.state = state
        self.stats = stats

    def take(self, pool: "Dsv41BlockPool", num_blocks: int) -> list[KVCacheBlock]:  # dsv41 neon-d-reserve
        """A P build's allocation under DSV41_NEON_D_RESERVE: pop unhashed blocks from head first; then pass over
        up to `reserved_left` oldest RAM-backed blocks (leaving a D-safe cushion near the head) and allocate the
        un-copied blocks behind them (which P's evict-store copies to RAM).  Falls back to head immediately if
        P's capture headroom or CPU free headroom is exhausted (never increases dropped_cap or dropped_cpu)."""
        is_d_safe, can_capture_fn, state, st = self.is_d_safe, self.headroom_fn, self.state, self.stats
        q = pool.free_block_queue
        head = q.fake_free_list_head
        tail = q.fake_free_list_tail
        ret: list[KVCacheBlock] = []
        # 1. Always take unhashed blocks at the head first in O(1).
        while len(ret) < num_blocks:
            hnode = head.next_free_block
            if hnode is tail or hnode.block_hash is not None:
                break
            q.remove(hnode)
            ret.append(hnode)
        if len(ret) == num_blocks:
            return ret
        cap_headroom = can_capture_fn()
        if cap_headroom <= 0:
            ret.extend(q.popleft_n(num_blocks - len(ret)))
            return ret
        reserved_left = state[1]
        node = state[0]
        if node is None or node is tail or node.prev_free_block is None or node.ref_cnt != 0:
            if reserved_left <= 0:
                ret.extend(q.popleft_n(num_blocks - len(ret)))
                return ret
            node = head.next_free_block
        skipped = 0
        taken_uncopied = 0
        while len(ret) < num_blocks and node is not tail:
            nxt = node.next_free_block
            h = node.block_hash
            if h is None:
                q.remove(node)
                ret.append(node)
            elif is_d_safe(h):
                if reserved_left > 0 and taken_uncopied < cap_headroom:
                    reserved_left -= 1
                    skipped += 1
                else:
                    q.remove(node)
                    ret.append(node)
            else:
                if taken_uncopied >= cap_headroom:
                    # Capture/CPU headroom reached: stop skipping cushion and take RAM-backed head blocks instead!
                    break
                q.remove(node)
                ret.append(node)
                taken_uncopied += 1
            node = nxt
        state[0] = node if node is not tail else None
        state[1] = reserved_left
        if skipped:
            st["neon_p_reserved_skip"] += skipped
        if len(ret) < num_blocks:
            popped = q.popleft_n(num_blocks - len(ret))
            if state[0] is not None and (state[0].prev_free_block is None or state[0].ref_cnt != 0):
                state[0] = None
            ret.extend(popped)
        return ret


class DCursorPolicy:
    """A D build's allocation: ``keep(hash)`` admits a cached block a D may evict (its content is in RAM, or a group
    the RAM tier never stores); ``budget`` = ``[skip budget left this build]`` and ``cursor_state`` = ``[cursor node,
    full-attention group id]``, both shared by every ``take`` of the build; ``stats`` counts ``d_taken`` /
    ``d_skipped`` / ``d_fallback`` / ``neon_d_fb_non_fa``."""

    __slots__ = ("keep", "budget", "cursor_state", "stats")

    def __init__(
        self,
        keep: Callable[[BlockHashWithGroupId], bool],
        budget: list[int],
        cursor_state: list,
        stats: Counter,
    ) -> None:
        self.keep = keep
        self.budget = budget
        self.cursor_state = cursor_state
        self.stats = stats

    def take(self, pool: "Dsv41BlockPool", num_blocks: int) -> list[KVCacheBlock]:  # dsv41 KVOX3
        """A D build's allocation under dsv41_d_alloc_skip with the neon-d-reserve cursor: take the unhashed blocks
        at the head first; then walk from the build's cursor (or the head), take unhashed blocks and cached blocks
        `keep` admits (their content is in RAM), pass over (leave in place, LRU order kept) cached blocks it does
        not, at most the build's remaining skip budget; the cursor resumes the next call of the build where this
        one stopped.  Whatever is still missing comes first from the passed-over blocks of the non-full-attention
        groups (a window tail's loss costs one boundary, a full-attention block's the whole prefix behind it), then
        from the head (the caller's evict listener counts those as lost)."""
        keep, budget, st = self.keep, self.budget, self.stats
        q = pool.free_block_queue
        head = q.fake_free_list_head
        tail = q.fake_free_list_tail
        ret: list[KVCacheBlock] = []
        cstate = self.cursor_state  # dsv41 neon-d-reserve: [cursor_node, fa_gidx]
        # dsv41 neon-d-reserve: unhashed-first from head + per-build resume cursor + FA-preserving fallback
        while len(ret) < num_blocks:
            hnode = head.next_free_block
            if hnode is tail or hnode.block_hash is not None:
                break
            q.remove(hnode)
            ret.append(hnode)
        if len(ret) == num_blocks:
            st["d_taken"] += len(ret)
            return ret
        node = cstate[0]
        if node is None or node is tail or node.prev_free_block is None or node.ref_cnt != 0:
            node = head.next_free_block
        fa_gidx = cstate[1]
        non_fa_fb: list[KVCacheBlock] = []
        skipped, left = 0, budget[0]
        while len(ret) < num_blocks and node is not tail and skipped < left:
            nxt = node.next_free_block
            h = node.block_hash
            if h is None or keep(h):
                q.remove(node)
                ret.append(node)
            else:
                skipped += 1
                if fa_gidx is not None and len(non_fa_fb) < num_blocks and get_group_id(h) != fa_gidx:
                    non_fa_fb.append(node)
            node = nxt
        cstate[0] = node if node is not tail else None
        budget[0] = left - skipped
        st["d_skipped"] += skipped
        if len(ret) < num_blocks:
            need = num_blocks - len(ret)
            st["d_fallback"] += need
            for fb in non_fa_fb:
                if need <= 0:
                    break
                if fb.prev_free_block is not None and fb.ref_cnt == 0:
                    if cstate[0] is fb:
                        cstate[0] = fb.next_free_block if fb.next_free_block is not tail else None
                    q.remove(fb)
                    ret.append(fb)
                    need -= 1
                    st["neon_d_fb_non_fa"] += 1
            if need > 0:
                popped = q.popleft_n(need)
                if cstate[0] is not None and (cstate[0].prev_free_block is None or cstate[0].ref_cnt != 0):
                    cstate[0] = None
                ret.extend(popped)
        else:
            st["d_taken"] += len(ret)
        return ret
