# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 kv: the stitched (GPU U RAM) prefix lookup, the RAM tier's only lookup.

Implements ``StitchedHitPlan`` and ``lookup(tier, ...)`` for cross-tier GPU+RAM prefix hits; the required
KV layout invariants are checked at boot by ``tier.RamTier``.

A hit H is valid iff the full-attention blocks [0, H) and both cacheable window groups' tails at H are each in
the GPU pool or in RAM (the GPU copy wins when both hold one).  The plan pins its RAM blocks (touch) until the
admission consumes it (``RamTier.update_state_after_alloc``) or drops it.  ``kv_cache_manager`` /
``stitch_alloc.apply_plan`` use the plan by attribute name only: ``group_slots``, ``total_hit``,
``resolved_loads``, ``verify_gpu(pool)``, ``count_saved_gpu_blocks(fa_only=)``; the scheduler reads
``ext_tokens`` and ``shared_prefix_boundary``.
"""
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    make_block_hash_with_group_id,
    resolve_block_hashes,
)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import BlockHashList, KVCacheBlock
    from vllm.v1.request import Request


@dataclass
class StitchedHitPlan:  # dsv41 neon-cross-tier
    """Cross-tier GPU+RAM stitched prefix hit plan for one request.

    Covers [start_tok, total_hit) across every prefix-cacheable group: each slot is
    either an in-place GPU-resident block (touched in Phase 1, zero DMA) or a RAM block
    (new GPU block allocated in Phase 2 and loaded H2D via the sync load path).
    """

    req_id: str
    start_tok: int
    ext_tokens: int
    total_hit: int
    fa_gidx: int
    shared_prefix_boundary: int
    group_slots: dict[int, dict[int, tuple[bool, "KVCacheBlock", BlockHashWithGroupId]]]
    ram_pins: list["KVCacheBlock"]
    gpu_reused_count: int
    resolved_loads: list[tuple[int, "KVCacheBlock"]] = field(default_factory=list)

    def verify_gpu(self, gpu_pool: BlockPool) -> bool:
        cmap = gpu_pool.cached_block_hash_to_block
        for slots in self.group_slots.values():
            for is_gpu, blk, key in slots.values():
                if not is_gpu:
                    continue
                if blk.is_null or blk.block_hash != key or not cmap.contain(key, blk.block_id):
                    return False
        return True

    def count_saved_gpu_blocks(self, *, fa_only: bool) -> int:
        seen: set[int] = set()
        saved = 0
        for g, slots in self.group_slots.items():
            if fa_only and g != self.fa_gidx:
                continue
            for is_gpu, blk, _ in slots.values():
                if is_gpu and blk.block_id not in seen:
                    seen.add(blk.block_id)
                    if blk.ref_cnt > 0:
                        saved += 1
        return saved


def lookup(
    tier,
    request: "Request",
    start_tok: int,
    max_hit_len: int,
    remaining_hashes: "BlockHashList",
) -> tuple[int, bool]:  # dsv41 neon-cross-tier
    """Single-pass cross-tier lookup over GPU U RAM.  Prefers GPU blocks in-place
        (zero DMA) and loads only missing FA / SWA-tail blocks from RAM."""
    assert tier._gpu_block_pool is not None and tier.fa_gidx is not None
    sbs = tier.block_size
    max_total_tok = ((start_tok + max_hit_len) // sbs) * sbs
    if max_total_tok <= start_tok:
        return 0, False

    gpu_map = tier._gpu_block_pool.cached_block_hash_to_block
    cpu_map = tier.cpu_block_pool.cached_block_hash_to_block
    fa_gidx = tier.fa_gidx
    fa_bs = tier.fa_block_size
    fa_hashes = resolve_block_hashes(request.block_hashes, tier.hash_block_size, fa_bs)
    fa_start = start_tok // fa_bs
    fa_max = min(len(fa_hashes), max_total_tok // fa_bs)
    fa_suffix = make_block_hash_with_group_id(BlockHash(b""), fa_gidx)

    fa_plan: list[tuple[bool, KVCacheBlock, BlockHashWithGroupId]] = []
    for j in range(fa_start, fa_max):
        key = BlockHashWithGroupId(fa_hashes[j] + fa_suffix)
        gb = gpu_map.get_one_block(key)
        if gb is not None:
            fa_plan.append((True, gb, key))
        else:
            cb = cpu_map.get_one_block(key)
            if cb is not None:
                fa_plan.append((False, cb, key))
            else:
                break

    fa_end_tok = (fa_start + len(fa_plan)) * fa_bs
    if fa_end_tok <= start_tok:
        tier._lookup_record(remaining_hashes, max_hit_len, 0)
        return 0, False

    # Collect cacheable SWA groups.
    swa_groups = []
    for g in tier.prefix_cacheable_group_ids:
        if g == fa_gidx:
            continue
        m_g = tier.cpu_coordinator.single_type_managers[g]
        bs_g = m_g.block_size
        hashes_g = resolve_block_hashes(request.block_hashes, tier.hash_block_size, bs_g)
        suffix_g = make_block_hash_with_group_id(BlockHash(b""), g)
        swa_groups.append((g, m_g, bs_g, hashes_g, suffix_g))

    best_H = 0
    best_swa: dict[int, list[tuple[int, bool, KVCacheBlock, BlockHashWithGroupId]]] = {}
    if not swa_groups:
        best_H = fa_end_tok
    else:
        g0, m0, bs0, hashes0, suf0 = swa_groups[0]
        for cand_H in range(fa_end_tok, start_tok, -sbs):
            # Quick reject: last block of first SWA group must exist in GPU or RAM.
            last0 = cand_H // bs0 - 1
            if last0 >= len(hashes0):
                continue
            k0 = BlockHashWithGroupId(hashes0[last0] + suf0)
            if gpu_map.get_one_block(k0) is None and cpu_map.get_one_block(k0) is None:
                continue
            ok = True
            found_swa: dict[int, list[tuple[int, bool, KVCacheBlock, BlockHashWithGroupId]]] = {}
            for g, m_g, bs_g, hashes_g, suf_g in swa_groups:
                end_idx = cand_H // bs_g
                if end_idx > len(hashes_g):
                    ok = False
                    break
                skip_g = m_g.get_num_skipped_tokens(cand_H) // bs_g
                slots_g: list[tuple[int, bool, KVCacheBlock, BlockHashWithGroupId]] = []
                for idx in range(skip_g, end_idx):
                    key = BlockHashWithGroupId(hashes_g[idx] + suf_g)
                    gb = gpu_map.get_one_block(key)
                    if gb is not None:
                        slots_g.append((idx, True, gb, key))
                    else:
                        cb = cpu_map.get_one_block(key)
                        if cb is not None:
                            slots_g.append((idx, False, cb, key))
                        else:
                            ok = False
                            break
                if not ok:
                    break
                found_swa[g] = slots_g
            if ok:
                best_H = cand_H
                best_swa = found_swa
                break

    hit_length = max(0, best_H - start_tok)
    tier._lookup_record(remaining_hashes, max_hit_len, hit_length)
    if hit_length <= 0:
        return 0, False

    fa_take = hit_length // fa_bs
    fa_plan = fa_plan[:fa_take]
    group_slots: dict[int, dict[int, tuple[bool, KVCacheBlock, BlockHashWithGroupId]]] = {
        fa_gidx: {fa_start + k: slot for k, slot in enumerate(fa_plan)}
    }
    for g, m_g, bs_g, _, _ in swa_groups:
        local_end = start_tok // bs_g
        skip_g = m_g.get_num_skipped_tokens(best_H) // bs_g
        need_from = max(skip_g, local_end)
        group_slots[g] = {
            idx: (is_gpu, blk, key)
            for idx, is_gpu, blk, key in best_swa[g]
            if idx >= need_from
        }

    ram_pins: list[KVCacheBlock] = []
    gpu_reused = 0
    for slots in group_slots.values():
        for is_gpu, blk, _ in slots.values():
            if is_gpu:
                gpu_reused += 1
            else:
                ram_pins.append(blk)

    if ram_pins:
        tier.cpu_block_pool.touch(ram_pins)
    tier._pending_plans[request.request_id] = StitchedHitPlan(
        req_id=request.request_id,
        start_tok=start_tok,
        ext_tokens=hit_length,
        total_hit=best_H,
        fa_gidx=fa_gidx,
        shared_prefix_boundary=fa_end_tok if fa_end_tok > best_H else 0,
        group_slots=group_slots,
        ram_pins=ram_pins,
        gpu_reused_count=gpu_reused,
    )
    return hit_length, False
