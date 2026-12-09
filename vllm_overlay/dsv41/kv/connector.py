# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 kv: the RAM tier's KV connector.

Loaded through ``kv_connector_module_path = "vllm.dsv41.kv.connector"`` with ``kv_connector =
"SimpleCPUOffloadConnector"``: the class keeps upstream's name because upstream checks the connector by name
(``engine/core.py``'s worker block count, the factory) and the factory looks the name up in this module.  It is
upstream's connector with the two role classes swapped through the class attributes upstream's ``__init__`` uses
(``scheduler_manager_cls`` = ``RamTier``, ``worker_handler_cls`` = ``RamTierWorker``, imported lazily so that the
scheduler process never imports the worker module), plus the hooks the B2 scheduler and the worker's
``KVConnector`` wrapper call.  Being this class is the switch: the scheduler used to read three flags
(``dsv41_evict_store``, ``dsv41_precopy``, ``dsv41_early_load``) that are all true here.

``--kv-transfer-config``'s ``kv_connector_extra_config`` is ``{"num_cpu_blocks": <positive int>}`` (production
104,000; optionally ``"kv_offload_backend": "cpu"`` and upstream's byte keys, which the authoritative block count
makes moot); any ``dsv41_*`` key (the old switches) or ``lazy_offload`` refuses the boot.
"""
from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector as _Upstream,
)
from vllm.dsv41.kv.metadata import RamTierMetadata
from vllm.dsv41.kv.tier import RamTier

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.v1.kv_cache_interface import KVCacheConfig

REFUSED = "dsv41 v2 RAM tier refused: "


def check_extra_config(extra: dict[str, Any]) -> None:
    """The connector's extra config: ValueError names what is wrong."""
    num = extra.get("num_cpu_blocks")
    if type(num) is not int or num <= 0:
        raise ValueError(REFUSED + "kv_connector_extra_config num_cpu_blocks=%r must be a positive int "
                         "(see docs/ARCHITECTURE.md)" % (num,))
    backend = extra.get("kv_offload_backend", "cpu")
    if backend != "cpu":
        raise ValueError(REFUSED + "kv_offload_backend=%r: only the CPU backend is supported" % (backend,))
    bad = sorted(k for k in extra if str(k).startswith("dsv41_") or k == "lazy_offload")
    if bad:
        raise ValueError(REFUSED + "kv_connector_extra_config keys %s: the RAM tier's switches are folded into the "
                         "code, only num_cpu_blocks stays (see docs/ARCHITECTURE.md)" % (bad,))


class SimpleCPUOffloadConnector(_Upstream):
    """The B2 RAM tier: upstream's SimpleCPUOffloadConnector with the RAM tier's scheduler and worker classes."""

    is_dsv41_ram_tier = True
    scheduler_manager_cls = RamTier

    @property
    def worker_handler_cls(self):
        from vllm.dsv41.kv.worker import RamTierWorker

        return RamTierWorker

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        check_extra_config(vllm_config.kv_transfer_config.kv_connector_extra_config or {})
        super().__init__(vllm_config, role, kv_cache_config)

    # --- scheduler side ---
    def ram_build_begin(self, kind: int) -> None:
        """A B2 build starts (0 = P: capture its evictions; 1 = D: count them, skip filter)."""
        if self.scheduler_manager is not None:
            self.scheduler_manager.build_begin(kind)

    def ram_build_end(self) -> None:
        """The build ended (an unsent P build's captures go)."""
        if self.scheduler_manager is not None:
            self.scheduler_manager.build_end()

    def ram_precopy_wanted(self) -> bool:
        """A quiet P build: is a background pre-copy due?"""
        return self.scheduler_manager is not None and self.scheduler_manager.precopy_wanted()

    def ram_precopy_arm(self, quiet: bool, flush: bool = False) -> None:
        """This sent P's metadata may carry a pre-copy (and may it be issued at once?)."""
        if self.scheduler_manager is not None:
            self.scheduler_manager.precopy_arm(quiet, flush)

    def ram_precopy_pressure(self) -> None:
        """An allocation waits on pinned blocks: pause new pre-copies."""
        if self.scheduler_manager is not None:
            self.scheduler_manager.precopy_pressure()

    def ram_load_gpu_blocks(self, req_id: str) -> list[int]:
        """The GPU blocks this request's sync load will write (zeroing skip)."""
        if self.scheduler_manager is not None:
            return self.scheduler_manager.load_gpu_blocks(req_id)
        return []

    def ram_plan(self, req_id: str):
        """The request's pending stitched hit plan (``stitch.StitchedHitPlan``) or None."""
        if self.scheduler_manager is not None:
            return self.scheduler_manager.plan(req_id)
        return None

    def ram_drop_plan(self, req_id: str) -> None:
        """Drop the request's stitched plan (its RAM pins go)."""
        if self.scheduler_manager is not None:
            self.scheduler_manager.drop_plan(req_id)

    def has_pending_push_work(self) -> bool:
        # dsv41 KVO: unconfirmed sync loads too -- under B2 only a P
        # reply brings their completions back (and frees their pins).
        if self.scheduler_manager is not None:
            return self.scheduler_manager.has_pending_stores() or self.scheduler_manager.has_pending_loads()
        return False

    # --- worker side ---
    def ram_issue(self, metadata: KVConnectorMetadata) -> None:
        """A B2 P's entry: its captures, early sync load and pre-copy, before the P writes anything."""
        if self.worker_handler is not None:
            assert isinstance(metadata, RamTierMetadata)
            self.worker_handler.issue(metadata)

    def ram_fence(self) -> None:
        """After B0w: the compute stream waits for the issued captures and early loads."""
        if self.worker_handler is not None:
            self.worker_handler.fence()

    def ram_pump_fn(self) -> "Callable[[], None] | None":
        """The worker's chunk pump (the nester polls it), or None on the scheduler side (RamTierWorker's copies are
        always paced)."""
        w = self.worker_handler
        if w is not None:
            return w.pump
        return None
