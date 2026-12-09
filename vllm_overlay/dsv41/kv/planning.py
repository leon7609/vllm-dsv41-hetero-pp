# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 kv: the KV pool's planning-time line.

``log_kv_pool_binding`` is called by upstream's ``get_kv_cache_configs`` (``v1/core/kv_cache_planning.py``) once it has
taken the minimum block count over the workers: which worker binds the pool.  The promotion and window tools read the
line by its text.  This module imports only the logger: the planning
module imports it at the top.
"""
from typing import TYPE_CHECKING

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


def log_kv_pool_binding(kv_cache_configs: "list[KVCacheConfig]") -> None:
    """dsv41 KVX S2 / S3: which rank binds the pool (the line window tools read).

    v2: the rule itself did not move: each rank's memory budget comes from
    `Worker.requested_memory` (`DSV41_KVX_RANK_UTIL`), and `get_kv_cache_configs`
    takes the minimum block count over ranks. dsv41 v2: always printed.
    """
    bounds = [(w, cfg.num_blocks) for w, cfg in enumerate(kv_cache_configs)]
    pool = min(b for _, b in bounds)
    logger.info(
        "dsv41 1020 KVX pool: per-worker bound blocks %s, pool %d (binding worker %d)",
        [b for _, b in bounds],
        pool,
        next(w for w, b in bounds if b == pool),
    )
