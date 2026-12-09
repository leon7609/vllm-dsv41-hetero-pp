# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 v2 model/moe_tiles: the routed-MoE tile edits of the humming MoE.

``HummingExpertsBase.init_humming_moe`` (``fused_humming_moe.py``) reads ``dsv41_hum.enabled("MOE")`` and calls
``moe_tiles`` once for the w13 table and once for the w2 one, before the tables are serialised for the kernel.  The
functions only edit the tuning tables (pure, a deep copy out); humming keys its kernels on the tables' JSON, so where
they live does not matter.  Moved from ``fused_humming_moe.py`` unchanged; the entry point lost its ``_dsv41_``
prefix (it is imported across modules), the three steps keep theirs.
"""

import copy  # dsv41 HUMT

from vllm.logger import init_logger

logger = init_logger(__name__)


def _dsv41_hum_tiles(tuning_config: list, enabled: bool) -> list:  # dsv41 v2 HUM
    """Where the humming MoE is on (``enabled``), the per-tile rules 1109b ran with (K-block <= 128, warp-N widened
    to 32 when block_n allows it), which upstream dropped from this file in #56685.  The sm8x / sm12x heuristics are
    byte-identical in humming 0.1.18 and 0.1.19, so these keep production's tiles on both device kinds.  Works on a
    deep copy (the heuristics table is lru-cached upstream); anything else is returned as is."""
    if not enabled:
        return tuning_config
    out = copy.deepcopy(tuning_config)
    for entry in out:
        config = entry[2]
        block_shape = config.get("block_shape")
        if not (block_shape and len(block_shape) == 3):
            continue
        block_m, block_n, block_k = block_shape
        if block_k > 128:
            config["block_shape"] = [block_m, block_n, 128]
        warp_shape = config.get("warp_shape")
        if warp_shape and warp_shape[1] < 32 and block_n % 32 == 0:
            config["warp_shape"] = [warp_shape[0], 32, warp_shape[2]]
    return out


def _dsv41_humt(tuning_config: list, layer_config) -> list:  # dsv41 HUMT
    """sm80 routed MoE with int8 activations and MXFP4 weights (fused e8m0 scales): stream-K off and 4 CTAs per SM
    for block_m <= 16 tiles, 3 for larger ones.  The main loop there is bound by the FP4 -> int8 dequant ALU, not by
    HBM; more resident CTAs and no stream-K fixup hide more of it.
    Returns a modified deep copy (the heuristics table is lru-cached upstream); anything else is returned as is."""
    if getattr(layer_config, "sm_version", None) != 80 or not getattr(layer_config, "use_fused_e8m0_scale", False):
        return tuning_config
    if getattr(getattr(layer_config, "a_dtype", None), "num_bits", None) != 8:
        return tuning_config
    out = copy.deepcopy(tuning_config)
    for entry in out:
        config = entry[2]
        block_shape = config.get("block_shape")
        if not (block_shape and len(block_shape) == 3):
            continue
        config["use_stream_k"] = False
        config["num_ctas_per_sm"] = 4 if block_shape[0] <= 16 else 3
    logger.info_once("dsv41 HUMT: sm80 routed-MoE tiles -> use_stream_k=False, num_ctas_per_sm 4 (block_m <= 16) / 3",
                     scope="process")  # every CMP rank, not only the local first rank (PP0, sm120)
    return out


def _dsv41_neon_humt(tuning_config: list, layer_config, is_w13: bool) -> list:  # dsv41 neon-moe
    """SM80 W4A8 routed MoE tile upgrades discovered in SM80 kernel tuning:
    - w13 decode (block_m <= 16): bk128_c4_s3 (-1.8% to -3.7% vs L10+HUMT, 1510 GB/s)
    - mid prefill (valid_shape_m <= 8192, e.g. M=1024 V1 co-prefill): bm32 (-14.7% to -15.3%)
    - w13 full prefill (valid_shape_m > 8192, M=2048): bm48_c3_s6 (-4.3% vs L10+HUMT)
    Keeps w13 and w2 block_m aligned across every range (0 extra moe_align_block_size launches)."""
    if getattr(layer_config, "sm_version", None) != 80 or not getattr(layer_config, "use_fused_e8m0_scale", False):
        return tuning_config
    if getattr(getattr(layer_config, "a_dtype", None), "num_bits", None) != 8:
        return tuning_config
    sn, sk = getattr(layer_config, "shape_n", 0), getattr(layer_config, "shape_k", 0)
    if is_w13 and not (sn == 4608 and sk == 5120):
        return tuning_config
    if (not is_w13) and not (sn == 5120 and sk == 2304):
        return tuning_config
    out = []
    for entry in copy.deepcopy(tuning_config):
        lo, hi, cfg = entry[0], entry[1], entry[2]
        bs = cfg.get("block_shape")
        if not (bs and len(bs) == 3):
            out.append([lo, hi, cfg])
            continue
        cfg["use_stream_k"] = False
        if bs[0] <= 16:
            if is_w13 and bs[1] == 128:
                cfg["block_shape"] = [16, 128, 128]
                cfg["warp_shape"] = [16, 32, 128]
                cfg["num_stages"] = 3
                cfg["num_ctas_per_sm"] = 4
            else:
                cfg["num_ctas_per_sm"] = 4
            out.append([lo, hi, cfg])
        elif bs[0] >= 32 and lo < 8192 < hi:
            # Split into mid-prefill (<= 8192 routed = M<=1365, e.g. M=1024 V1) and full prefill (> 8192, M=2048)
            c_mid = copy.deepcopy(cfg)
            if is_w13:
                c_mid["block_shape"] = [32, 256, 64]
                c_mid["warp_shape"] = [32, 64, 64]
                c_mid["num_stages"] = 4
                c_mid["num_ctas_per_sm"] = 2
            else:
                c_mid["block_shape"] = [32, 128, 64]
                c_mid["warp_shape"] = [32, 32, 64]
                c_mid["num_stages"] = 5
                c_mid["num_ctas_per_sm"] = 4
            out.append([lo, 8192, c_mid])
            c_big = copy.deepcopy(cfg)
            c_big["num_ctas_per_sm"] = 3
            if is_w13 and bs[0] == 48 and bs[1] == 128 and bs[2] == 64:
                c_big["num_stages"] = 6
            out.append([8192, hi, c_big])
        elif bs[0] in (32, 48) and hi <= 8192:
            if is_w13:
                cfg["block_shape"] = [32, 256, 64]
                cfg["warp_shape"] = [32, 64, 64]
                cfg["num_stages"] = 4
                cfg["num_ctas_per_sm"] = 2
            else:
                cfg["block_shape"] = [32, 128, 64]
                cfg["warp_shape"] = [32, 32, 64]
                cfg["num_stages"] = 5
                cfg["num_ctas_per_sm"] = 4
            out.append([lo, hi, cfg])
        else:
            cfg["num_ctas_per_sm"] = 3
            if is_w13 and bs[0] == 48 and bs[1] == 128 and bs[2] == 64:
                cfg["num_stages"] = 6
            out.append([lo, hi, cfg])
    logger.info_once(
        "dsv41 neon-moe: SM80 routed MoE tiles upgraded (w13=%s ranges=%s)",
        is_w13,
        str([(e[0], e[1], e[2].get("block_shape"), e[2].get("num_stages"), e[2].get("num_ctas_per_sm")) for e in out]),
        scope="process",
    )
    return out


def moe_tiles(tuning_config: list, layer_config, is_w13: bool, hum_moe: bool) -> list:  # dsv41 v2
    """dsv41 v2: the routed-MoE tile edit of one table (w13 or w2), the three steps in production's order: the per-tile rules of 1109b (``_dsv41_hum_tiles``, on with the humming MoE) -> HUMT (sm80 int8
    fused-e8m0: stream-K off, CTAs per SM) -> NEON (sm80, the trunk's two shapes: block shapes, the 8,192 split).
    Each step is a pure function of its input table (a deep copy out), so applying the three to w13 and then to w2 is
    the same as production's step-major order; every table goes through all three (the drafter's MoE has its own
    ranges, 1,840 / 3,680 on PP4 against the trunk's 5,504 / 11,008)."""
    tuning_config = _dsv41_hum_tiles(tuning_config, hum_moe)
    tuning_config = _dsv41_humt(tuning_config, layer_config)
    return _dsv41_neon_humt(tuning_config, layer_config, is_w13)
