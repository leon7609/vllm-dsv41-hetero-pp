# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 kv stitch_alloc: a stitched hit's allocation in the KV cache coordinator (dsv41 neon-cross-tier).

``apply_plan`` is the body of legacy ``v1/core/kv_cache_coordinator.py:allocate_new_computed_blocks``'s
``if stitched_plan is not None:`` branch, moved verbatim (``self`` -> ``coordinator``,
``stitched_plan`` -> ``plan``).  It is the only place that allocates a stitched hit; the coordinator calls it instead
of its upstream external-tokens branch.

Order: every GPU-resident block of the plan is touched before the first ``get_new_blocks`` of this
admission (a stitched hit may reuse still-free or fenced cached blocks in place: touching them first keeps any
allocation of this admission from taking them); then each planned group gets its resident blocks back in place and
a new block for every RAM-sourced slot (zeroing recorded unless the group is in ``skip_zeroing_group_ids``), the
pair (new GPU block id, RAM block) going to ``plan.resolved_loads``; groups outside the plan allocate their
external computed blocks the upstream way.

The plan object is used by attribute name only (the v2 design; v2's ``StitchedHitPlan``): ``group_slots``
(``{group: {block index: (is_gpu, block, _)}}``), ``total_hit`` (tokens) and ``resolved_loads`` (a list).
"""
from typing import TYPE_CHECKING

from vllm.v1.core.kv_cache_utils import KVCacheBlock

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator


def apply_plan(
    coordinator: "KVCacheCoordinator",
    request_id: str,
    plan,
    num_local_computed_tokens: int,
    num_external_computed_tokens: int,
    skip_zeroing_group_ids: tuple[int, ...],
) -> None:
    gpu_to_touch: list[KVCacheBlock] = []
    for slots in plan.group_slots.values():
        for is_gpu, blk, _ in slots.values():
            if is_gpu:
                gpu_to_touch.append(blk)
    if gpu_to_touch:
        coordinator.block_pool.touch(gpu_to_touch)
    plan.resolved_loads.clear()
    for i, manager in enumerate(coordinator.single_type_managers):
        if i in plan.group_slots:
            slots = plan.group_slots[i]
            req_blocks = manager.req_to_blocks[request_id]
            target_blocks = plan.total_hit // manager.block_size
            assert len(req_blocks) <= target_blocks, (i, len(req_blocks), target_blocks)
            rec_zero = manager._record_new_block_ids and (i not in skip_zeroing_group_ids)
            for idx in range(len(req_blocks), target_blocks):
                is_gpu, blk, _ = slots[idx]
                if is_gpu:
                    req_blocks.append(blk)
                else:
                    new_blk = manager.block_pool.get_new_blocks(1)[0]
                    req_blocks.append(new_blk)
                    if rec_zero:
                        manager.new_block_ids.append(new_blk.block_id)
                    plan.resolved_loads.append((new_blk.block_id, blk))
        else:
            manager.allocate_external_computed_blocks(
                request_id,
                num_local_computed_tokens,
                num_external_computed_tokens,
                record_for_zeroing=i not in skip_zeroing_group_ids,
            )
