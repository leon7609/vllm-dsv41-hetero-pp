# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 kv: the KV block pool, the RAM tier and route C.

  route_c.py      tails_cacheable_layer, is_scratch_window, scratch_group_ids, tail_window
  pool.py         Dsv41BlockPool(BlockPool), make_block_pool
  alloc.py        allocation policies (RAM3: PReservePolicy for a P build, DCursorPolicy for a D build)
  stitch_alloc.py apply_plan: a stitched hit's allocation in the coordinator
  metadata.py     RamTierMetadata: the scheduler -> worker RAM-tier metadata
  tier.py         RamTier: the RAM tier's scheduler side (lookup, plans, captures, loads, reset)
  stitch.py       StitchedHitPlan and lookup: the GPU-or-RAM stitched prefix lookup
  precopy.py      Precopy, EvictCapture: the background pre-copy and the evict-time capture
  counters.py     the RAM tier's periodic counter lines
  connector.py    SimpleCPUOffloadConnector (loaded by kv_connector_module_path): the tier's roles
  lanes.py        PacedCopyBackend(DmaCopyBackend): the RAM tier's paced copy lanes
  worker.py       RamTierWorker(SimpleCPUOffloadWorker): the RAM tier's worker side (issue / fence / pump)

Nothing is imported here: ``from vllm.dsv41.kv import route_c``.
"""
