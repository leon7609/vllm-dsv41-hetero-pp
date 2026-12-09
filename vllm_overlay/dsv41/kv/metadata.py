# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 kv: the RAM tier's connector metadata.

Moved from legacy ``v1/simple_kv_offload/metadata.py`` (the local fields of its two classes); that file is back at
upstream's bytes.

``RamTierMetadata`` (scheduler -> every worker, on a sent P) is upstream's ``SimpleCPUOffloadMetadata`` plus the
evict-time store (capture), the background pre-copy and the early-load flag.  It subclasses upstream's type: the
upstream connector asserts ``isinstance(metadata, SimpleCPUOffloadMetadata)`` when a worker binds it.

``RamTierWorkerMetadata`` (worker -> scheduler) adds the per-event completions of sync loads and of captures /
pre-copies (one id space: a pre-copy completes as an evict event).  ``aggregate()`` merges all three tables and
returns the local type.  Upstream's ``aggregate()`` merges the store table only and returns its own type: with it
the five ranks' load / capture confirmations would never add up and the blocks would stay pinned.  An upstream
instance passed as ``other`` carries stores only and counts as empty load / evict tables.
"""
from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorWorkerMetadata
from vllm.v1.simple_kv_offload.metadata import (
    INVALID_JOB_ID,
    SimpleCPUOffloadMetadata,
    SimpleCPUOffloadWorkerMetadata,
)


@dataclass
class RamTierMetadata(SimpleCPUOffloadMetadata):
    # dsv41 KVOX: evict-time stores of a B2 P -- GPU blocks this P's build
    # reallocated (their cached content is copied to CPU before anything of the
    # P writes them).  INVALID_JOB_ID means none.
    evict_event: int = INVALID_JOB_ID
    evict_gpu_blocks: list[int] = field(default_factory=list)
    evict_cpu_blocks: list[int] = field(default_factory=list)

    # dsv41 KVOX2: a background RAM pre-copy of cached GPU blocks at the head of the free queue (pinned by the
    # scheduler until every rank copied them; never fenced).  Its completion reports as an evict event (one id space).
    precopy_event: int = INVALID_JOB_ID
    precopy_gpu_blocks: list[int] = field(default_factory=list)
    precopy_cpu_blocks: list[int] = field(default_factory=list)
    # dsv41 KVOX2: nothing decodes, so no hop to protect: issue the whole pre-copy at once
    precopy_flush: bool = False
    # dsv41 KVOX2: this P's sync load is issued at its entry (with the evict stores, before B0w) and fenced
    # with them, instead of in pre_forward.
    load_early: bool = False


@dataclass
class RamTierWorkerMetadata(SimpleCPUOffloadWorkerMetadata):
    # dsv41 KVO: sync-load completions, counted the same way.
    completed_load_events: dict[int, int] = field(default_factory=dict)
    # dsv41 KVOX: evict-time store completions, counted the same way.
    completed_evict_events: dict[int, int] = field(default_factory=dict)

    def aggregate(
        self, other: "KVConnectorWorkerMetadata"
    ) -> "RamTierWorkerMetadata":
        assert isinstance(other, SimpleCPUOffloadWorkerMetadata)
        merged = dict(self.completed_store_events)
        for k, v in other.completed_store_events.items():
            merged[k] = merged.get(k, 0) + v
        loads = dict(self.completed_load_events)
        evicts = dict(self.completed_evict_events)
        if isinstance(other, RamTierWorkerMetadata):  # an upstream instance has no load / evict tables
            for k, v in other.completed_load_events.items():
                loads[k] = loads.get(k, 0) + v
            for k, v in other.completed_evict_events.items():
                evicts[k] = evicts.get(k, 0) + v
        return RamTierWorkerMetadata(
            completed_store_events=merged,
            completed_load_events=loads,
            completed_evict_events=evicts,
        )
