# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 kv: the RAM tier's periodic counter lines.

Moved from legacy ``v1/simple_kv_offload/manager.py:_maybe_log_evict`` (1691-1750).  Seven lines, at most one set
every ``DSV41_KVO_EVICT_LOG_S`` seconds (0 = never), all cumulative over ``RamTier.evict_stats``:

  dsv41 KVOX evict-store:  captures (evict-time store) and their fate; K10's dropped_cap / dropped_d /
                                dropped_cpu
  dsv41 KVOX2 precopy:     background pre-copy (K13)
  dsv41 RAMLRU:            GPU evictions that refreshed the RAM copy's LRU place
  dsv41 KVOX3:             D builds' skip filter (d_*), lookups (lk_*), RAM hits (ram_hit_*)
  dsv41 neon-d-reserve:         RAM3: cushion blocks a P passed over, D fallbacks taken from window-tail blocks
                                (previous format, 1740-1744)
  dsv41 ram3:                   RAM3: pre-copy scans behind the cushion, the largest single build's capture event
                                and load event (K12 / K15)
  dsv41 neon-cross-tier:        stitched hits (neon_stitched_*)

The switches that guarded five of them are folded (all on in v2), so every line prints; the RPK line (off in
production) is gone.  The two RAM3 counter lines emit at the same periodic reporting boundaries,
between KVOX3 and neon-cross-tier; the other five keep their order and fields.
"""
import time

from vllm.dsv41 import config
from vllm.logger import init_logger

logger = init_logger(__name__)


def log_lines(tier) -> None:
    """The seven lines, when the period has passed since the last ones (``tier._evict_log_next``)."""
    period = config.get("DSV41_KVO_EVICT_LOG_S")
    if period <= 0:
        return
    now = time.monotonic()
    if now < tier._evict_log_next:
        return
    tier._evict_log_next = now + period
    st = tier.evict_stats
    pc = tier.precopy
    logger.info(
        "dsv41 1031 KVOX evict-store: captured %d stored %d dropped_cap %d "
        "dropped_d %d dropped_cpu %d skip_in_cpu %d skip_dup %d skip_group %d "
        "discarded %d late_dup %d abandoned %d events %d in_flight_events %d "
        "cpu_free %d/%d (cumulative; cap %d per P build)",
        st["captured"], st["stored"], st["dropped_cap"], st["dropped_d"],
        st["dropped_cpu"], st["skip_in_cpu"], st["skip_dup"], st["skip_group"],
        st["discarded"], st["late_dup"], st["abandoned_done"], st["events"],
        len(tier._evict_events), tier.cpu_block_pool.get_num_free_blocks(),
        tier.num_cpu_blocks, tier._evict_max,
    )
    logger.info(
        "dsv41 1101 KVOX2 precopy: issued %d stored %d evicted_p %d evicted_d %d hit %d cpu_gone %d "
        "lost %d low_free %d pressure %d reset_skip %d events %d pinned %d done %d (cumulative; window %d, "
        "event %d)",
        st["pc_issued"], st["pc_stored"], st["pc_evicted_p"], st["pc_evicted_d"], st["pc_hit"],
        st["pc_cpu_gone"], st["pc_lost"], st["pc_low_free"], st["pc_pressure"], st["pc_reset_skip"],
        st["pc_events"], pc._pc_pinned, len(pc._pc_done), pc._pc_window, pc._pc_max_pinned,
    )
    logger.info("dsv41 1110 RAMLRU: touched %d busy %d (cumulative)", st["ram_touch"], st["ram_touch_busy"])
    logger.info(
        "dsv41 1102 KVOX3: d_taken %d d_skipped %d d_fallback %d d_in_ram %d d_inflight %d | lookups %d "
        "zero %d hit_tokens %d fa_tokens %d swa_cut %d fa_full %d fa_next_on_gpu %d fa_next_nowhere %d | "
        "ram_hit_reqs %d ram_hit_tokens %d ram_hit_blocks %d (cumulative; d_alloc_skip %d, busy %s)",
        st["d_taken"], st["d_skipped"], st["d_fallback"], st["d_in_ram"], st["d_inflight"],
        st["lk_calls"], st["lk_zero"],
        st["lk_hit_tokens"], st["lk_fa_tokens"], st["lk_swa_cut"], st["lk_fa_full"],
        st["lk_fa_next_on_gpu"], st["lk_fa_next_nowhere"], st["ram_hit_reqs"], st["ram_hit_tokens"],
        st["ram_hit_blocks"], tier._d_skip, True,
    )
    logger.info(
        "dsv41 neon-d-reserve: p_reserved_skip %d d_fb_non_fa %d (cumulative; reserve %d, d_cursor %s)",
        st["neon_p_reserved_skip"], st["neon_d_fb_non_fa"], tier._d_cushion, True,
    )
    logger.info(
        "dsv41 ram3: scans %d scan_blocks %d max_build_captured %d max_load_blocks %d "
        "(cumulative; cushion %d, window %d, budget %d)",
        st["ram3_pc_scans"], st["ram3_pc_scan_blocks"], tier._max_build_captured, tier._max_load_blocks,
        tier._d_cushion, pc._pc_window, tier._evict_max,
    )
    logger.info(
        "dsv41 neon-cross-tier: stitched_reqs %d stitched_tokens %d gpu_reused_blocks %d ram_loaded_blocks %d (cumulative)",
        st["neon_stitched_reqs"], st["neon_stitched_tokens"],
        st["neon_stitched_gpu_blocks"], st["neon_stitched_ram_blocks"],
    )
