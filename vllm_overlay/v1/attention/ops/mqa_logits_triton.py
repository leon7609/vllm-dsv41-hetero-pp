# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton fallback for DeepGEMM's fp8_mqa_logits / fp8_paged_mqa_logits."""

import torch

# dsv41 v2: the first shared-K launch still logs its selected configuration.
# The shared-K check import was removed; keep the kernel lines fixed.
from vllm.logger import init_logger  # dsv41 IDXQG
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.fp8_sm80 import get_e4m3fn_bf16_lut

_IS_SM80 = current_platform.is_cuda() and current_platform.get_device_capability() == (
    8,
    0,
)

# Paged decode: num_warps=4 dominated on A100/SM80 across {2,4,8}; the others
# were 1.5–1.7× slower at (num_heads=32, head_dim=128, block_size=64), so
# narrow the sweep to keep autotune from latching onto a bad pick under noise.
#
# Deliberately NOT carrying the `maxnreg=128` cap the prefill configs below do,
# measured on A100 at H=64 D=128 block_size=64 (benchmark_dsv4_sm80.py
# --kernel indexer-paged). Unconstrained the decode kernel takes 136 regs =
# 3 CTAs/SM; the cap reaches 4 CTAs/SM at 2 B of spill, and that trades one
# regime against another rather than winning outright:
#
#   CTAs (B x blocks)  |  15    64   209   418   3344   13376
#   vs uncapped        | +2.4% +1.7% +1.6% -3.7%  -3.4%  -3.5%
#
# The sign follows wave quantization, not latency hiding: 108 SMs hold 324
# concurrent CTAs at 3/SM and 432 at 4/SM, so the cap only pays past ~1.3
# waves (n_compressed >~ 20.7k at batch 1, i.e. >~83k context, or any batched
# decode), and below that the spill and the lost ILP cost ~2%. At the 107k
# batch-1 point that is 0.43 us on a 21-calls-per-step kernel = 0.009 ms/step
# against a ~10.9 ms step, so the win is not worth the mid-context loss. The
# autotune key carries no context length, so the choice cannot be made per
# call site without dropping @triton.autotune here.
_PAGED_AUTOTUNE_CONFIGS = [
    triton.Config({}, num_warps=4, num_stages=ns) for ns in (2, 4)
]

# Prefill: BLOCK_N=128 with num_warps=4 measured fastest at every shape
# swept (M 1..2048, N 2048..131072) -- BN=64 is 1.25-1.40x worse, BN=32 up to
# 2.41x. The autotune key is (num_heads, head_dim), both fixed for a model,
# so a wider sweep cannot adapt per request; it only adds cold-cache JIT.
#
# maxnreg=128: unconstrained the kernel takes 132 regs/thread, which caps it at
# 3 CTAs/SM with warps-in-flight at ~96% of that register ceiling (A100, DSv4
# shape H=64 D=128). 128 is exactly the 4th-CTA boundary (4 x 128 thr x 128
# regs = 65,536), measured 7.7-8.5% faster at every (M, N) from (8, 8192) to
# (2048, 28672) with no spill regression (benchmark_dsv4_sm80.py --kernel
# indexer-logits). Applied to every config rather than left for autotune to
# choose: at the small warmup shape the deltas are ~3% and the tuner latched
# onto the unconstrained variant on noise. A shape where the cap spilled would
# still run, and every current caller is a DeepSeek-family indexer at H=64
# D=128.
_PREFILL_AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=ns, maxnreg=128)
    for ns in (2, 4)
]

# KV_GROUP is selected by the wrapper from M and N, not autotuned: grouping 8
# tiles per CTA reuses the q/weights load 8x and measures 3.9% faster at the
# 128k prefill shape (7.11 -> 6.84 ms at M=2048, N=28672; G=16 turns back up),
# but only large SM80 prefill grids select it; smaller grids, short contexts,
# and other fallback devices keep the original ungrouped specialization.
_KV_GROUP = 8
_KV_GROUP_MIN_M = 512
_KV_GROUP_MIN_N = 16384

# Warmup shape mirrors the chunked-prefill regime (small M, long N) so
# autotune picks a tile sized for real serving rather than a launch-overhead-
# dominated dummy grid.
_PREFILL_WARMUP_M = 8
_PREFILL_WARMUP_N = 8192


# NaN bytes pin to +-480 so a NaN cache entry cannot poison the whole
# logits row through the dot product.
_INDEXER_LUT_NAN_VALUE = 480.0


def _get_e4m3fn_bf16_lut(device: torch.device) -> torch.Tensor:
    return get_e4m3fn_bf16_lut(device, nan_value=_INDEXER_LUT_NAN_VALUE)


@triton.jit
def _decode_e4m3fn_bf16_lut(u, lut_ptr):
    return tl.load(lut_ptr + u.to(tl.uint32))


@triton.autotune(
    configs=_PAGED_AUTOTUNE_CONFIGS,
    key=["num_heads", "head_dim", "block_size"],
)
@triton.jit
def _fp8_paged_mqa_logits_kernel(
    q_ptr,
    kv_fp8_ptr,
    kv_scale_ptr,
    weights_ptr,
    fp8_lut_ptr,
    context_lens_ptr,
    block_tables_ptr,
    logits_ptr,
    stride_q_b,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_kvf_block,
    stride_kvf_s,
    stride_kvf_d,
    stride_kvs_block,
    stride_kvs_s,
    stride_w_t,
    stride_w_h,
    stride_bt_b,
    stride_bt_k,
    stride_l_t,
    stride_l_n,
    next_n: tl.constexpr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_size: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    token_id = tl.program_id(0)
    block_rk = tl.program_id(1)

    batch_id = token_id // next_n
    next_n_id = token_id % next_n

    context_len = tl.load(context_lens_ptr + batch_id)
    if block_rk * block_size >= context_len:
        return

    q_offset = context_len - next_n + next_n_id

    # int64: unified-KV-pool layer views carry a large block stride (~1e6
    # elements), so int32 `block_idx * stride` wraps once a batch touches
    # roughly >2k pool blocks (long context or concurrent sequences).
    block_idx = tl.load(
        block_tables_ptr + batch_id * stride_bt_b + block_rk * stride_bt_k
    ).to(tl.int64)

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    mask_h = offs_h < num_heads
    mask_d = offs_d < head_dim
    mask_n = offs_n < block_size

    q_base = q_ptr + batch_id * stride_q_b + next_n_id * stride_q_n
    q_byte = tl.load(
        q_base + offs_h[:, None] * stride_q_h + offs_d[None, :] * stride_q_d,
        mask=mask_h[:, None] & mask_d[None, :],
        other=0,
    )
    q = _decode_e4m3fn_bf16_lut(q_byte, fp8_lut_ptr)

    kvf_base = kv_fp8_ptr + block_idx * stride_kvf_block
    k_byte = tl.load(
        kvf_base + offs_n[:, None] * stride_kvf_s + offs_d[None, :] * stride_kvf_d,
        mask=mask_n[:, None] & mask_d[None, :],
        other=0,
    )
    kvs_base = kv_scale_ptr + block_idx * stride_kvs_block
    k_scale = tl.load(
        kvs_base + offs_n * stride_kvs_s,
        mask=mask_n,
        other=0.0,
    )
    k = _decode_e4m3fn_bf16_lut(k_byte, fp8_lut_ptr)
    # Scale in fp32 after the dot to avoid an extra bf16 round-trip on K.
    s = tl.dot(q, tl.trans(k)) * k_scale[None, :]

    w = tl.load(
        weights_ptr + token_id * stride_w_t + offs_h * stride_w_h,
        mask=mask_h,
        other=0.0,
    )
    s = tl.where(s > 0, s, 0.0) * w[:, None]
    out = tl.sum(s, axis=0)

    k_offset = block_rk * block_size + offs_n
    # Store mask below covers mask_n and the context bound; -inf only has to
    # mask the causal tail inside the written region.
    out = tl.where(k_offset <= q_offset, out, float("-inf"))

    tl.store(
        logits_ptr + token_id * stride_l_t + k_offset * stride_l_n,
        out,
        mask=mask_n & (k_offset < context_len),
    )




@triton.jit
def _neon_paged_mqa_preq_exact_kernel(  # dsv41 neon-idx-dec
    q_bf16_ptr, kv_fp8_ptr, kv_scale_ptr, weights_ptr, fp8_lut_ptr,
    context_lens_ptr, block_tables_ptr, logits_ptr,
    stride_q_b, stride_q_n, stride_q_h, stride_q_d,
    stride_kvf_block, stride_kvf_s, stride_kvf_d,
    stride_kvs_block, stride_kvs_s,
    stride_w_t, stride_w_h, stride_bt_b, stride_bt_k, stride_l_t, stride_l_n,
    next_n: tl.constexpr, num_heads: tl.constexpr, head_dim: tl.constexpr,
    block_size: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
    FLATTENED: tl.constexpr,
):
    """Loads & FP8-decodes each K block ONCE and loops across all next_n verify tokens with pre-decoded bf16 Q.
    Supports both native (B, next_n) and SM80 flattened (B*next_n, 1) per-token context_lens.
    100.000% bitwise identical to _fp8_paged_mqa_logits_kernel (1.78-1.98x on BS=64, 1.35-1.67x on BS=128)."""
    batch_id = tl.program_id(0)
    block_rk = tl.program_id(1)
    if FLATTENED:
        _gi = tl.arange(0, 8)
        _cl_g = tl.load(context_lens_ptr + batch_id * next_n + _gi, mask=_gi < next_n, other=0)
        context_len = tl.max(_cl_g, axis=0)
    else:
        context_len = tl.load(context_lens_ptr + batch_id)
    if block_rk * block_size >= context_len:
        return
    block_idx = tl.load(
        block_tables_ptr + batch_id * stride_bt_b + block_rk * stride_bt_k
    ).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    mask_h = offs_h < num_heads
    mask_d = offs_d < head_dim
    mask_n = offs_n < block_size

    kvf_base = kv_fp8_ptr + block_idx * stride_kvf_block
    k_byte = tl.load(
        kvf_base + offs_n[:, None] * stride_kvf_s + offs_d[None, :] * stride_kvf_d,
        mask=mask_n[:, None] & mask_d[None, :],
        other=0,
    )
    k_scale = tl.load(
        kv_scale_ptr + block_idx * stride_kvs_block + offs_n * stride_kvs_s,
        mask=mask_n,
        other=0.0,
    )
    k = _decode_e4m3fn_bf16_lut(k_byte, fp8_lut_ptr)
    kt = tl.trans(k)
    k_offset = block_rk * block_size + offs_n

    for n_id in tl.static_range(0, next_n):
        q_base = q_bf16_ptr + batch_id * stride_q_b + n_id * stride_q_n
        q = tl.load(
            q_base + offs_h[:, None] * stride_q_h + offs_d[None, :] * stride_q_d,
            mask=mask_h[:, None] & mask_d[None, :],
            other=0.0,
        )
        token_id = batch_id * next_n + n_id
        w = tl.load(
            weights_ptr + token_id * stride_w_t + offs_h * stride_w_h,
            mask=mask_h,
            other=0.0,
        )
        s = tl.maximum(tl.dot(q, kt), 0.0) * w[:, None]
        out = tl.sum(s, axis=0) * k_scale
        if FLATTENED:
            cl_t = tl.load(context_lens_ptr + token_id)
            out = tl.where(k_offset < cl_t, out, float("-inf"))
            sm = mask_n & (k_offset < cl_t)
        else:
            q_offset = context_len - next_n + n_id
            out = tl.where(k_offset <= q_offset, out, float("-inf"))
            sm = mask_n & (k_offset < context_len)
        tl.store(
            logits_ptr + token_id * stride_l_t + k_offset * stride_l_n,
            out,
            mask=sm,
        )


@triton.jit
def _neon_paged_mqa_preq_qg2_kernel(  # dsv41 neon-idx-dec
    q_bf16_ptr, kv_fp8_ptr, kv_scale_ptr, weights_ptr, fp8_lut_ptr,
    context_lens_ptr, block_tables_ptr, logits_ptr, cand_scores_ptr,
    stride_q_b, stride_q_n, stride_q_h, stride_q_d,
    stride_kvf_block, stride_kvf_s, stride_kvf_d,
    stride_kvs_block, stride_kvs_s,
    stride_w_t, stride_w_h, stride_bt_b, stride_bt_k, stride_l_t, stride_l_n,
    stride_cs_t, num_block_cols, num_cand_blocks,
    next_n: tl.constexpr, num_heads: tl.constexpr, head_dim: tl.constexpr,
    block_size: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
    FLATTENED: tl.constexpr,
    WRITE_CAND_SCORES: tl.constexpr,
    CAND_BLOCK: tl.constexpr,
    KV_GROUP: tl.constexpr,
):
    """QG=2 paired shared-K with hoisted k_scale (BS=64 and BS=128) and optional
    fused candidate block-max scoring (eliminates _block_scores_kernel HBM sweep)."""
    batch_id = tl.program_id(0)
    block_rk_base = tl.program_id(1) * KV_GROUP
    if FLATTENED:
        _gi = tl.arange(0, 8)
        _cl_g = tl.load(context_lens_ptr + batch_id * next_n + _gi, mask=_gi < next_n, other=0)
        context_len = tl.max(_cl_g, axis=0)
    else:
        context_len = tl.load(context_lens_ptr + batch_id)
    offs_r = tl.arange(0, 2 * BLOCK_H)
    r_q = offs_r // BLOCK_H
    r_h = offs_r % BLOCK_H
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    mask_h = r_h < num_heads
    mask_d = offs_d < head_dim
    mask_n = offs_n < block_size
    n_pairs: tl.constexpr = next_n // 2
    c_per_blk: tl.constexpr = BLOCK_N // CAND_BLOCK

    for gi in range(0, KV_GROUP):
        block_rk = block_rk_base + gi
        if block_rk < num_block_cols:
            if block_rk * block_size >= context_len:
                if WRITE_CAND_SCORES:
                    blk_ids = block_rk * c_per_blk + tl.arange(0, c_per_blk)
                    blk_mask = blk_ids < num_cand_blocks
                    neg_inf = tl.full((c_per_blk,), float("-inf"), dtype=tl.float32)
                    for n_id in range(0, next_n):
                        tok_id = batch_id * next_n + n_id
                        tl.store(
                            cand_scores_ptr + tok_id * stride_cs_t + blk_ids,
                            neg_inf,
                            mask=blk_mask,
                        )
            else:
                block_idx = tl.load(
                    block_tables_ptr + batch_id * stride_bt_b + block_rk * stride_bt_k
                ).to(tl.int64)
                kvf_base = kv_fp8_ptr + block_idx * stride_kvf_block
                k_byte = tl.load(
                    kvf_base + offs_n[:, None] * stride_kvf_s + offs_d[None, :] * stride_kvf_d,
                    mask=mask_n[:, None] & mask_d[None, :],
                    other=0,
                )
                k_scale = tl.load(
                    kv_scale_ptr + block_idx * stride_kvs_block + offs_n * stride_kvs_s,
                    mask=mask_n,
                    other=0.0,
                )
                k = _decode_e4m3fn_bf16_lut(k_byte, fp8_lut_ptr)
                kt = tl.trans(k)
                k_offset = block_rk * block_size + offs_n
                for pair in range(0, n_pairs):
                    q_start = pair * 2
                    q_ids = q_start + r_q
                    tok_ids_r = batch_id * next_n + q_ids
                    q = tl.load(
                        q_bf16_ptr + batch_id * stride_q_b + q_ids[:, None] * stride_q_n
                        + r_h[:, None] * stride_q_h + offs_d[None, :] * stride_q_d,
                        mask=mask_h[:, None] & mask_d[None, :],
                        other=0.0,
                    )
                    w = tl.load(
                        weights_ptr + tok_ids_r * stride_w_t + r_h * stride_w_h,
                        mask=mask_h,
                        other=0.0,
                    )
                    s = tl.dot(q, kt)
                    s = tl.maximum(s, 0.0) * w[:, None]
                    out = tl.sum(tl.reshape(s, (2, BLOCK_H, BLOCK_N)), axis=1) * k_scale[None, :]
                    q_idxs = q_start + tl.arange(0, 2)
                    tok_ids = batch_id * next_n + q_idxs
                    if FLATTENED:
                        cl_pair = tl.load(context_lens_ptr + tok_ids)
                        valid = k_offset[None, :] < cl_pair[:, None]
                        out = tl.where(valid, out, float("-inf"))
                        sm = mask_n[None, :] & valid
                    else:
                        q_offsets = context_len - next_n + q_idxs
                        valid = (k_offset[None, :] <= q_offsets[:, None]) & (
                            k_offset[None, :] < context_len
                        )
                        out = tl.where(valid, out, float("-inf"))
                        sm = (mask_n & (k_offset < context_len))[None, :]
                    tl.store(
                        logits_ptr + tok_ids[:, None] * stride_l_t + k_offset[None, :] * stride_l_n,
                        out,
                        mask=sm,
                    )
                    if WRITE_CAND_SCORES:
                        blk_ids = block_rk * c_per_blk + tl.arange(0, c_per_blk)
                        blk_scores = tl.max(
                            tl.reshape(out, (2, c_per_blk, CAND_BLOCK)), axis=2
                        )
                        if FLATTENED:
                            newest = (cl_pair - 1) // CAND_BLOCK
                            has_tok = cl_pair > 0
                        else:
                            q_end = context_len - next_n + q_idxs
                            newest = q_end // CAND_BLOCK
                            has_tok = q_end >= 0
                        pinned = has_tok[:, None] & (blk_ids[None, :] == newest[:, None])
                        blk_scores = tl.where(pinned, float("inf"), blk_scores)
                        tl.store(
                            cand_scores_ptr
                            + tok_ids[:, None] * stride_cs_t
                            + blk_ids[None, :],
                            blk_scores,
                            mask=blk_ids[None, :] < num_cand_blocks,
                        )


def fp8_paged_mqa_logits_triton(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    clean_logits: bool = True,
    neon_group_n: int = 1,  # dsv41 neon-idx-dec: uniform flattened spec group size
    cand_block_size: int = 0,
    return_cand_scores: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """Triton implementation of DeepGEMM's fp8_paged_mqa_logits.

    Args:
        q:             [B, next_n, H, D] fp8_e4m3fn
        kv_cache:      [num_blocks, block_size, 1, D+4] uint8 (FP8 + fp32 scale)
        weights:       [B*next_n, H] float32
        context_lens:  [B] int32
        block_tables:  [B, max_blocks] int32
        max_model_len: output width. Caller passes the active batch max so
            the logits buffer and grid stay tight.
        clean_logits: when False, skip the -inf pre-fill of the output
            (indexer top-k reads only `[:context_len]` per row).
    Returns:
        logits:        [B*next_n, max_model_len] float32
    """
    B, next_n, num_heads, head_dim = q.shape
    _, block_size, one, d_plus_4 = kv_cache.shape
    assert one == 1
    assert d_plus_4 == head_dim + 4

    # Cache layout from `indexer_k_quant_and_cache`: per block, FP8 K bytes
    # (block_size * head_dim) followed by fp32 scales (block_size * 4). The
    # `[NB, block_size, 1, head_dim+4]` shape is a stride trick; re-slice flat.
    # Kernel decodes FP8 from uint8 via LUT (SM80 Triton can't load fp8e4nv).
    num_blocks = kv_cache.shape[0]
    kv_flat = kv_cache.view(num_blocks, -1)
    k_end = block_size * head_dim
    kv_byte = kv_flat[:, :k_end].as_strided(
        (num_blocks, block_size, head_dim),
        (kv_flat.stride(0), head_dim, 1),
    )
    kv_scale = kv_flat[:, k_end:].view(torch.float32)
    q_byte = q.view(torch.uint8)

    if clean_logits:
        logits = torch.full(
            (B * next_n, max_model_len),
            float("-inf"),
            dtype=torch.float32,
            device=q.device,
        )
    else:
        logits = torch.empty(
            (B * next_n, max_model_len), dtype=torch.float32, device=q.device
        )

    BLOCK_H = max(16, triton.next_power_of_2(num_heads))
    BLOCK_D = triton.next_power_of_2(head_dim)
    BLOCK_N = triton.next_power_of_2(block_size)

    fp8_lut = _get_e4m3fn_bf16_lut(q.device)
    # The block table is allocated at full max_model_len width and only
    # narrowed along dim 0, so sizing the grid by it launches a CTA per
    # possible block rather than per live one; each surplus CTA loads
    # context_lens and returns. max_model_len here is the active batch max.
    num_block_cols = min(block_tables.shape[1], triton.cdiv(max_model_len, block_size))
    _neon_flat = next_n == 1 and neon_group_n > 1 and (B % neon_group_n == 0)
    _eff_B = (B // neon_group_n) if _neon_flat else B
    _eff_next_n = neon_group_n if _neon_flat else next_n
    if (  # dsv41 neon-idx-dec: shared-K pre-decoded-Q decode indexer
        # dsv41 v2: DSV41_NEON_IDX_DEC=1 and _MODE=hybrid folded (always on, hybrid)
        _IS_SM80
        and _eff_next_n > 1
        and _eff_B * num_block_cols >= _NEON_IDX_DEC_MIN_CTAS
    ):
        global _NEON_IDX_DEC_LOGGED
        use_qg2 = block_size >= 64 and (_eff_next_n % 2 == 0)
        if not _NEON_IDX_DEC_LOGGED:
            _NEON_IDX_DEC_LOGGED = True
            logger.info(
                "dsv41 neon-idx-dec: active (mode=%s qg2=%s flat=%s B=%d next_n=%d cols=%d BS=%d)",
                "hybrid", use_qg2, _neon_flat, _eff_B, _eff_next_n, num_block_cols, block_size,
            )
        q_use_fp8 = q.view(_eff_B, _eff_next_n, num_heads, head_dim) if _neon_flat else q
        bt_use = block_tables[::_eff_next_n] if _neon_flat else block_tables
        cl_use = context_lens.reshape(-1)
        q_bf16 = q_use_fp8.to(torch.bfloat16)
        if use_qg2:
            write_cand = (
                return_cand_scores
                and cand_block_size > 0
                and block_size % cand_block_size == 0
                and max_model_len > 0
                and num_block_cols * block_size >= max_model_len
            )
            if write_cand:
                num_cand_blocks = triton.cdiv(max_model_len, cand_block_size)
                cand_scores = torch.empty(
                    (B * next_n, num_cand_blocks),
                    dtype=torch.float32,
                    device=q.device,
                )
            else:
                num_cand_blocks = 1
                cand_scores = None
            kv_group = 2 if num_block_cols >= 512 else 1
            grid_k = triton.cdiv(num_block_cols, kv_group)
            _neon_paged_mqa_preq_qg2_kernel[(_eff_B, grid_k)](
                q_bf16, kv_byte, kv_scale, weights, fp8_lut, cl_use, bt_use, logits,
                cand_scores if cand_scores is not None else logits,
                q_bf16.stride(0), q_bf16.stride(1), q_bf16.stride(2), q_bf16.stride(3),
                kv_byte.stride(0), kv_byte.stride(1), kv_byte.stride(2),
                kv_scale.stride(0), kv_scale.stride(1),
                weights.stride(0), weights.stride(1),
                bt_use.stride(0), bt_use.stride(1),
                logits.stride(0), logits.stride(1),
                cand_scores.stride(0) if cand_scores is not None else 0,
                num_block_cols,
                num_cand_blocks,
                next_n=_eff_next_n, num_heads=num_heads, head_dim=head_dim, block_size=block_size,
                BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
                FLATTENED=_neon_flat,
                WRITE_CAND_SCORES=write_cand,
                CAND_BLOCK=cand_block_size if write_cand else 8,
                KV_GROUP=kv_group,
                num_warps=8 if block_size >= 128 else 4, num_stages=2,
            )
            return (logits, cand_scores) if return_cand_scores else logits
        _neon_paged_mqa_preq_exact_kernel[(_eff_B, num_block_cols)](
            q_bf16, kv_byte, kv_scale, weights, fp8_lut, cl_use, bt_use, logits,
            q_bf16.stride(0), q_bf16.stride(1), q_bf16.stride(2), q_bf16.stride(3),
            kv_byte.stride(0), kv_byte.stride(1), kv_byte.stride(2),
            kv_scale.stride(0), kv_scale.stride(1),
            weights.stride(0), weights.stride(1),
            bt_use.stride(0), bt_use.stride(1),
            logits.stride(0), logits.stride(1),
            next_n=_eff_next_n, num_heads=num_heads, head_dim=head_dim, block_size=block_size,
            BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
            FLATTENED=_neon_flat,
            num_warps=4, num_stages=2,
        )
        return (logits, None) if return_cand_scores else logits
    grid = (B * next_n, num_block_cols)
    _fp8_paged_mqa_logits_kernel[grid](
        q_byte,
        kv_byte,
        kv_scale,
        weights,
        fp8_lut,
        context_lens,
        block_tables,
        logits,
        q_byte.stride(0),
        q_byte.stride(1),
        q_byte.stride(2),
        q_byte.stride(3),
        kv_byte.stride(0),
        kv_byte.stride(1),
        kv_byte.stride(2),
        kv_scale.stride(0),
        kv_scale.stride(1),
        weights.stride(0),
        weights.stride(1),
        block_tables.stride(0),
        block_tables.stride(1),
        logits.stride(0),
        logits.stride(1),
        next_n=next_n,
        num_heads=num_heads,
        head_dim=head_dim,
        block_size=block_size,
        BLOCK_H=BLOCK_H,
        BLOCK_D=BLOCK_D,
        BLOCK_N=BLOCK_N,
    )
    return (logits, None) if return_cand_scores else logits


# dsv41 v2: the reference-launch diagnostic was removed. Line padding preserves downstream Triton keys.

































@triton.autotune(
    configs=_PREFILL_AUTOTUNE_CONFIGS,
    # Per-program work is N-independent; key on (heads, dim) only so chunked
    # prefill with varying N doesn't re-tune on every new chunk size.
    key=["num_heads", "head_dim"],
)
@triton.jit
def _fp8_mqa_logits_kernel(
    q_ptr,
    k_ptr,
    k_scale_ptr,
    weights_ptr,
    ks_ptr,
    ke_ptr,
    logits_ptr,
    stride_q_m,
    stride_q_h,
    stride_q_d,
    stride_k_n,
    stride_k_d,
    stride_w_m,
    stride_w_h,
    stride_l_m,
    stride_l_n,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    N,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_GROUP: tl.constexpr,
):
    # bf16 q/k inputs: the wrapper pre-decodes FP8 → bf16. At compute-bound
    # prefill this is ~2× the in-kernel LUT (LUT lookups contend with the
    # matmul for ALU/regs). Paged-decode keeps the LUT path.
    #
    # Each CTA owns KV_GROUP consecutive BLOCK_N tiles for one query row, so
    # the q tile and weights load once per KV_GROUP tiles instead of once per
    # tile. gridY is huge at long context (N/BLOCK_N), so dividing it by
    # KV_GROUP costs no occupancy.
    m = tl.program_id(0)
    group = tl.program_id(1)

    group_start = group * (KV_GROUP * BLOCK_N)
    ks = tl.load(ks_ptr + m)
    ke = tl.load(ke_ptr + m)

    # Early-exit when this row's `[ks, ke)` range doesn't overlap the whole
    # group. Chunked prefill produces many such all-masked spans per row.
    if (group_start >= ke) | (group_start + KV_GROUP * BLOCK_N <= ks):
        # When `clean_logits=False` the caller skipped the -inf pre-fill, so
        # write -inf here for the early-exit span.
        offs_span = group_start + tl.arange(0, BLOCK_N)
        for _ in tl.static_range(KV_GROUP):
            tl.store(
                logits_ptr + m * stride_l_m + offs_span * stride_l_n,
                tl.full([BLOCK_N], float("-inf"), dtype=tl.float32),
                mask=offs_span < N,
            )
            offs_span += BLOCK_N
        return

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    mask_h = offs_h < num_heads
    mask_d = offs_d < head_dim

    q = tl.load(
        q_ptr
        + m * stride_q_m
        + offs_h[:, None] * stride_q_h
        + offs_d[None, :] * stride_q_d,
        mask=mask_h[:, None] & mask_d[None, :],
        other=0.0,
    )
    w = tl.load(
        weights_ptr + m * stride_w_m + offs_h * stride_w_h,
        mask=mask_h,
        other=0.0,
    )

    # The per-tile liveness branch is kept even though the tl.where below
    # would make a branch-free loop correct: without it Triton software-
    # pipelines the k tiles across the unrolled iterations, and the extra
    # live tiles blow the register budget (5x slower under maxnreg=128,
    # measured). At KV_GROUP=1 this body is exactly the ungrouped kernel.
    for g in tl.static_range(KV_GROUP):
        n_start = group_start + g * BLOCK_N
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        if (n_start >= ke) | (n_start + BLOCK_N <= ks):
            tl.store(
                logits_ptr + m * stride_l_m + offs_n * stride_l_n,
                tl.full([BLOCK_N], float("-inf"), dtype=tl.float32),
                mask=mask_n,
            )
        else:
            k = tl.load(
                k_ptr + offs_n[:, None] * stride_k_n + offs_d[None, :] * stride_k_d,
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            )
            k_scale = tl.load(k_scale_ptr + offs_n, mask=mask_n, other=0.0)
            s = tl.dot(q, tl.trans(k)) * k_scale[None, :]

            s = tl.where(s > 0, s, 0.0) * w[:, None]
            out = tl.sum(s, axis=0)

            # Store mask covers mask_n; -inf masks [ks, ke) only.
            out = tl.where((offs_n >= ks) & (offs_n < ke), out, float("-inf"))

            tl.store(
                logits_ptr + m * stride_l_m + offs_n * stride_l_n,
                out,
                mask=mask_n,
            )


def _select_prefill_kv_group(m: int, n: int) -> int:
    if _IS_SM80 and m >= _KV_GROUP_MIN_M and n >= _KV_GROUP_MIN_N:
        return _KV_GROUP
    return 1


def fp8_mqa_logits_triton(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    clean_logits: bool = True,
) -> torch.Tensor:
    """Triton implementation of DeepGEMM's fp8_mqa_logits.

    Args:
        q:            [M, H, D] fp8_e4m3fn
        kv:           (k_fp8 [N, D], k_scales [N]) — fp8_e4m3fn, float32
        weights:      [M, H] float32
        cu_seqlen_ks: [M] int32
        cu_seqlen_ke: [M] int32
        clean_logits: when False, skip the -inf pre-fill of the output
            (indexer top-k reads only `[ks, ke)` per row). Matches DeepGEMM.
    Returns:
        logits:       [M, N] float32
    """
    return _fp8_mqa_logits_triton_impl(
        q,
        kv,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        _select_prefill_kv_group(q.shape[0], kv[0].shape[0]),
    )


def _fp8_mqa_logits_triton_impl(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    kv_group: int,
) -> torch.Tensor:
    k_fp8, k_scales = kv
    k_scales = k_scales.reshape(-1)

    M, num_heads, head_dim = q.shape
    N = k_fp8.shape[0]

    # The grid covers every (m, n_block) and each tile stores its full row
    # span, so a -inf pre-fill would be entirely overwritten; `clean_logits`
    # is accepted for DeepGEMM signature parity only.
    logits = torch.empty((M, N), dtype=torch.float32, device=q.device)

    BLOCK_H = max(16, triton.next_power_of_2(num_heads))
    BLOCK_D = triton.next_power_of_2(head_dim)

    # Pre-decode FP8 → bf16; the kernel runs a straight `tl.dot`.
    q_bf16 = q.to(torch.bfloat16)
    k_bf16 = k_fp8.to(torch.bfloat16)

    # Grid depends on the autotuned BLOCK_N and the M/N-selected KV_GROUP.
    grid = lambda meta: (  # noqa: E731
        M,
        triton.cdiv(N, meta["BLOCK_N"] * meta["KV_GROUP"]),
    )
    _fp8_mqa_logits_kernel[grid](
        q_bf16,
        k_bf16,
        k_scales,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        logits,
        q_bf16.stride(0),
        q_bf16.stride(1),
        q_bf16.stride(2),
        k_bf16.stride(0),
        k_bf16.stride(1),
        weights.stride(0),
        weights.stride(1),
        logits.stride(0),
        logits.stride(1),
        num_heads=num_heads,
        head_dim=head_dim,
        N=N,
        BLOCK_H=BLOCK_H,
        BLOCK_D=BLOCK_D,
        KV_GROUP=kv_group,
    )
    return logits


# dsv41 v2: the switches are folded into the code at their production values:
#   DSV41_IDX_QG=2                      folded out of the QG gate in _qg_applies (the only query-group path);
#   DSV41_NEON_IDX_DEC=1, _MODE=hybrid  the dispatch in fp8_paged_mqa_logits_triton (210-CTA threshold below);
#   DSV41_NEON_IDX_PREFILL_INT8=1       the N >= 16384 gate in fp8_mqa_logits_triton_predecoded;
#   DSV41_NEON_IDX_PREFILL              never on: the hoist kernel and its branch are gone.
# dsv41: _IDX_QG folded (the query-group path is the only one); the line stays so no kernel start line moves
_NEON_IDX_DEC_MIN_CTAS = 64  # dsv41 neon-idx-dec: 1 wave on 70 SMs (covers c1 8K-26K)
_NEON_IDX_DEC_LOGGED = False  # log once, on the first shared-K launch
_NEON_IDX_PREFILL_LOGGED = False
_IDX_QG_LOGGED = False  # dsv41 IDXQG: first launch per process, for the window's mechanism check
logger = init_logger(__name__)  # dsv41 IDXQG


@triton.jit
def _qg_mqa_logits_kernel(  # dsv41 IDXQG
    q_ptr, k_ptr, k_scale_ptr, weights_ptr, ks_ptr, ke_ptr, logits_ptr,
    stride_q_m, stride_q_h, stride_q_d, stride_k_n, stride_k_d, stride_w_m, stride_w_h, stride_l_m, stride_l_n,
    M, N, num_heads: tl.constexpr, head_dim: tl.constexpr, QG: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """QG query rows per CTA share each K tile (MMA M = QG * num_heads); per (row, key) the same dot, ReLU, weights
    and head sum as _fp8_mqa_logits_kernel, so QG=2 gives the same logits bit for bit."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m0 = pid_m * QG
    n0 = pid_n * BLOCK_N
    qq = m0 + tl.arange(0, QG)
    mq = qq < M
    ksv = tl.load(ks_ptr + qq, mask=mq, other=0)
    kev = tl.load(ke_ptr + qq, mask=mq, other=0)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    lo = tl.min(tl.where(mq, ksv, 2147483647), axis=0)
    hi = tl.max(tl.where(mq, kev, 0), axis=0)
    out_ptrs = logits_ptr + qq[:, None] * stride_l_m + offs_n[None, :] * stride_l_n
    if (n0 >= hi) | (n0 + BLOCK_N <= lo):
        tl.store(out_ptrs, tl.full([QG, BLOCK_N], float("-inf"), tl.float32), mask=mq[:, None] & mask_n[None, :])
        return
    offs_r = tl.arange(0, QG * num_heads)
    q_row = m0 + offs_r // num_heads
    h = offs_r % num_heads
    mr = q_row < M
    offs_d = tl.arange(0, head_dim)
    q = tl.load(q_ptr + q_row[:, None] * stride_q_m + h[:, None] * stride_q_h + offs_d[None, :] * stride_q_d,
                mask=mr[:, None], other=0.0)
    w = tl.load(weights_ptr + q_row * stride_w_m + h * stride_w_h, mask=mr, other=0.0)
    k = tl.load(k_ptr + offs_n[:, None] * stride_k_n + offs_d[None, :] * stride_k_d, mask=mask_n[:, None], other=0.0)
    k_scale = tl.load(k_scale_ptr + offs_n, mask=mask_n, other=0.0)
    s = tl.dot(q, tl.trans(k)) * k_scale[None, :]
    s = tl.where(s > 0, s, 0.0) * w[:, None]
    out = tl.sum(tl.reshape(s, (QG, num_heads, BLOCK_N)), axis=1)
    valid = (offs_n[None, :] >= ksv[:, None]) & (offs_n[None, :] < kev[:, None])
    out = tl.where(valid, out, float("-inf"))
    tl.store(out_ptrs, out, mask=mq[:, None] & mask_n[None, :])


@triton.jit
def _neon_quant_int8_rows_kernel(  # dsv41 neon-idx-prefill (INT8 IMMA helper)
    x_ptr, out_ptr, scale_ptr, stride_x, stride_o, N_ROWS,
    D: tl.constexpr, BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    mr = r < N_ROWS
    d = tl.arange(0, D)
    x = tl.load(x_ptr + r[:, None] * stride_x + d[None, :], mask=mr[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    sc = tl.where(amax > 0.0, amax / 127.0, 1.0)
    inv_sc = tl.where(amax > 0.0, 127.0 / amax, 0.0)
    q = tl.floor(x * inv_sc[:, None] + 0.5)
    q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
    tl.store(out_ptr + r[:, None] * stride_o + d[None, :], q, mask=mr[:, None])
    tl.store(scale_ptr + r, sc, mask=mr)


@triton.jit
def _neon_qg_mqa_logits_int8_kernel(  # dsv41 neon-idx-prefill (INT8 IMMA 1.81-1.85x)
    q_i8_ptr, q_sc_ptr, k_i8_ptr, k_sc_ptr, weights_ptr, ks_ptr, ke_ptr, logits_ptr,
    stride_q_m, stride_q_h, stride_q_d, stride_qs_m, stride_qs_h,
    stride_k_n, stride_k_d, stride_w_m, stride_w_h, stride_l_m, stride_l_n,
    M, N, num_heads: tl.constexpr, head_dim: tl.constexpr,
    QG: tl.constexpr, BLOCK_N: tl.constexpr, KV_GROUP: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    m0 = pid_m * QG
    g0 = pid_g * (KV_GROUP * BLOCK_N)
    qq = m0 + tl.arange(0, QG)
    mq = qq < M
    ksv = tl.load(ks_ptr + qq, mask=mq, other=0)
    kev = tl.load(ke_ptr + qq, mask=mq, other=0)
    lo = tl.min(tl.where(mq, ksv, 2147483647), axis=0)
    hi = tl.max(tl.where(mq, kev, 0), axis=0)
    if (g0 >= hi) | (g0 + KV_GROUP * BLOCK_N <= lo):
        for gi in tl.static_range(0, KV_GROUP):
            offs_n = g0 + gi * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            tl.store(
                logits_ptr + qq[:, None] * stride_l_m + offs_n[None, :] * stride_l_n,
                tl.full([QG, BLOCK_N], float("-inf"), tl.float32),
                mask=mq[:, None] & mask_n[None, :],
            )
        return
    offs_r = tl.arange(0, QG * num_heads)
    q_row = m0 + offs_r // num_heads
    h = offs_r % num_heads
    mr = q_row < M
    offs_d = tl.arange(0, head_dim)
    q = tl.load(q_i8_ptr + q_row[:, None] * stride_q_m + h[:, None] * stride_q_h + offs_d[None, :] * stride_q_d,
                mask=mr[:, None], other=0)
    q_sc = tl.load(q_sc_ptr + q_row * stride_qs_m + h * stride_qs_h, mask=mr, other=0.0)
    w = tl.load(weights_ptr + q_row * stride_w_m + h * stride_w_h, mask=mr, other=0.0)
    wq = w * q_sc  # fuse q_scale into per-head weight (0 extra muls inside K loop!)
    for gi in tl.static_range(0, KV_GROUP):
        n0 = g0 + gi * BLOCK_N
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        out_ptrs = logits_ptr + qq[:, None] * stride_l_m + offs_n[None, :] * stride_l_n
        if (n0 >= hi) | (n0 + BLOCK_N <= lo):
            tl.store(out_ptrs, tl.full([QG, BLOCK_N], float("-inf"), tl.float32), mask=mq[:, None] & mask_n[None, :])
        else:
            k = tl.load(k_i8_ptr + offs_n[:, None] * stride_k_n + offs_d[None, :] * stride_k_d,
                        mask=mask_n[:, None], other=0)
            k_sc = tl.load(k_sc_ptr + offs_n, mask=mask_n, other=0.0)
            acc = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
            s = tl.maximum(acc, 0.0) * wq[:, None]
            out = tl.sum(tl.reshape(s, (QG, num_heads, BLOCK_N)), axis=1) * k_sc[None, :]
            valid = (offs_n[None, :] >= ksv[:, None]) & (offs_n[None, :] < kev[:, None])
            out = tl.where(valid, out, float("-inf"))
            tl.store(out_ptrs, out, mask=mq[:, None] & mask_n[None, :])


_NEON_INT8_K_BUF: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def neon_quantize_int8_k(k_bf16: torch.Tensor, k_scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize K [N, D] bf16 -> int8 once per prefill chunk into a fixed per-device buffer (no allocator ratchet)."""
    N, D = k_bf16.shape
    dev = k_bf16.device
    idx = dev.index if dev.index is not None else 0
    buf = _NEON_INT8_K_BUF.get(idx)
    if buf is None or buf[0].shape[0] < N or buf[0].shape[1] != D:
        _NEON_INT8_K_BUF.pop(idx, None)
        del buf
        cap = max(N, 131072)
        buf = (
            torch.empty((cap, D), dtype=torch.int8, device=dev),
            torch.empty((cap,), dtype=torch.float32, device=dev),
        )
        _NEON_INT8_K_BUF[idx] = buf
    k_i8 = buf[0][:N]
    k_sc = buf[1][:N]
    _neon_quant_int8_rows_kernel[(triton.cdiv(N, 32),)](
        k_bf16, k_i8, k_sc, k_bf16.stride(0), k_i8.stride(0), N, D=D, BLOCK_R=32, num_warps=4,
    )
    k_sc.mul_(k_scales)
    return k_i8, k_sc


def _qg_log_once(M: int, N: int) -> None:  # dsv41 IDXQG
    global _IDX_QG_LOGGED
    if not _IDX_QG_LOGGED:
        _IDX_QG_LOGGED = True
        logger.info("dsv41 IDXQG: prefill indexer logits with 2 query rows per CTA (first launch M=%d N=%d)", M, N)


def _qg_applies(M: int, num_heads: int, head_dim: int) -> bool:  # dsv41 IDXQG
    pow2 = lambda x: x > 0 and x & (x - 1) == 0  # noqa: E731
    return _IS_SM80 and M >= 2 and pow2(num_heads) and 16 <= num_heads <= 64 and pow2(head_dim)  # dsv41 v2: QG folded


def fp8_mqa_logits_triton_predecoded(  # dsv41 KVX
    q_bf16: torch.Tensor,
    k_bf16: torch.Tensor,
    k_scales: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    out: torch.Tensor,
    neon_k_int8: tuple[torch.Tensor, torch.Tensor] | None = None,  # dsv41 neon-idx-prefill
) -> torch.Tensor:
    """dsv41 KVX S1: ``fp8_mqa_logits_triton`` with Q / K already decoded.

    ``q_bf16`` / ``k_bf16`` hold what ``_fp8_mqa_logits_triton_impl`` computes as
    ``q.to(torch.bfloat16)`` / ``k_fp8.to(torch.bfloat16)``; the logits go into
    ``out`` (a contiguous [M, N] float32 view of the post-KV scratch). Same kernel,
    same M/N-selected KV_GROUP, same arguments: the same logits.
    """
    k_scales = k_scales.reshape(-1)
    M, num_heads, head_dim = q_bf16.shape
    N = k_bf16.shape[0]
    assert q_bf16.dtype == torch.bfloat16 and k_bf16.dtype == torch.bfloat16
    assert out.shape == (M, N) and out.dtype == torch.float32 and out.is_contiguous()
    if _qg_applies(M, num_heads, head_dim):  # dsv41 IDXQG: 2 query rows per CTA (1.26-1.31x on a CMP)
        global _NEON_IDX_PREFILL_LOGGED
        if N >= 16384:  # dsv41 neon-idx-prefill: INT8 IMMA (1.81-1.85x); dsv41 v2: the switch folded (always on)
            if not _NEON_IDX_PREFILL_LOGGED:
                _NEON_IDX_PREFILL_LOGGED = True
                logger.info("dsv41 neon-idx-prefill: INT8 IMMA active (first M=%d N=%d)", M, N)
            q_flat = q_bf16.reshape(M * num_heads, head_dim)
            q_i8 = torch.empty_like(q_flat, dtype=torch.int8)
            q_sc = torch.empty((M * num_heads,), dtype=torch.float32, device=q_bf16.device)
            _neon_quant_int8_rows_kernel[(triton.cdiv(M * num_heads, 32),)](
                q_flat, q_i8, q_sc, q_flat.stride(0), q_i8.stride(0), M * num_heads, D=head_dim, BLOCK_R=32, num_warps=4,
            )
            q_i8 = q_i8.view(M, num_heads, head_dim)
            q_sc = q_sc.view(M, num_heads)
            k_i8, k_sc = neon_k_int8 if neon_k_int8 is not None else neon_quantize_int8_k(k_bf16, k_scales)
            kvg = 8
            _neon_qg_mqa_logits_int8_kernel[(triton.cdiv(M, 2), triton.cdiv(N, 128 * kvg))](
                q_i8, q_sc, k_i8, k_sc, weights, cu_seqlen_ks, cu_seqlen_ke, out,
                q_i8.stride(0), q_i8.stride(1), q_i8.stride(2), q_sc.stride(0), q_sc.stride(1),
                k_i8.stride(0), k_i8.stride(1), weights.stride(0), weights.stride(1), out.stride(0), out.stride(1),
                M, N, num_heads=num_heads, head_dim=head_dim, QG=2, BLOCK_N=128, KV_GROUP=kvg,
                num_warps=4, num_stages=3,
            )
            return out
        _qg_log_once(M, N)
        _qg_mqa_logits_kernel[(triton.cdiv(M, 2), triton.cdiv(N, 128))](
            q_bf16, k_bf16, k_scales, weights, cu_seqlen_ks, cu_seqlen_ke, out,
            q_bf16.stride(0), q_bf16.stride(1), q_bf16.stride(2), k_bf16.stride(0), k_bf16.stride(1),
            weights.stride(0), weights.stride(1), out.stride(0), out.stride(1),
            M, N, num_heads=num_heads, head_dim=head_dim, QG=2, BLOCK_N=128, num_warps=4, num_stages=2,
        )
        return out
    kv_group = _select_prefill_kv_group(M, N)

    BLOCK_H = max(16, triton.next_power_of_2(num_heads))
    BLOCK_D = triton.next_power_of_2(head_dim)

    grid = lambda meta: (  # noqa: E731
        M,
        triton.cdiv(N, meta["BLOCK_N"] * meta["KV_GROUP"]),
    )
    _fp8_mqa_logits_kernel[grid](
        q_bf16,
        k_bf16,
        k_scales,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        out,
        q_bf16.stride(0),
        q_bf16.stride(1),
        q_bf16.stride(2),
        k_bf16.stride(0),
        k_bf16.stride(1),
        weights.stride(0),
        weights.stride(1),
        out.stride(0),
        out.stride(1),
        num_heads=num_heads,
        head_dim=head_dim,
        N=N,
        BLOCK_H=BLOCK_H,
        BLOCK_D=BLOCK_D,
        KV_GROUP=kv_group,
    )
    return out


def warmup_fp8_mqa_logits_triton(
    num_heads: int,
    head_dim: int,
    device: torch.device,
) -> None:
    """Prime the prefill `@triton.autotune` cache so first-call doesn't pay
    the inline sweep (~5–8 s on A100 SM80). KV_GROUP is an M/N-selected
    constexpr, so on SM80 warm both specializations at the small warmup shape:
    the short-N shape runs the tuner sweep, then the forced grouped launch just
    JIT-compiles against the cached best config. Other devices need only the
    ungrouped specialization."""
    _warmup_fp8_mqa_logits_shape(
        num_heads, head_dim, _PREFILL_WARMUP_M, _PREFILL_WARMUP_N, device
    )
    if _IS_SM80:
        _warmup_fp8_mqa_logits_shape(
            num_heads,
            head_dim,
            _PREFILL_WARMUP_M,
            _KV_GROUP_MIN_N,
            device,
            kv_group_override=_KV_GROUP,
        )
        # dsv41 neon-idx-prefill: JIT-warm INT8 kernels at boot (dsv41 v2: the switch folded, always on)
        _wq = torch.zeros((4, num_heads, head_dim), dtype=torch.bfloat16, device=device)
        _wk = torch.zeros((16384, head_dim), dtype=torch.bfloat16, device=device)
        _ws = torch.ones((16384,), dtype=torch.float32, device=device)
        _ww = torch.zeros((4, num_heads), dtype=torch.float32, device=device)
        _wks = torch.zeros((4,), dtype=torch.int32, device=device)
        _wke = torch.full((4,), 16384, dtype=torch.int32, device=device)
        _wo = torch.empty((4, 16384), dtype=torch.float32, device=device)
        fp8_mqa_logits_triton_predecoded(_wq, _wk, _ws, _ww, _wks, _wke, _wo)
        _NEON_INT8_K_BUF.clear()
        del _wq, _wk, _ws, _ww, _wks, _wke, _wo


def _warmup_fp8_mqa_logits_shape(
    num_heads: int,
    head_dim: int,
    m: int,
    n: int,
    device: torch.device,
    kv_group_override: int | None = None,
) -> None:
    q = torch.empty(m, num_heads, head_dim, dtype=torch.float8_e4m3fn, device=device)
    k = torch.empty(n, head_dim, dtype=torch.float8_e4m3fn, device=device)
    scales = torch.zeros(n, dtype=torch.float32, device=device)
    weights = torch.zeros(m, num_heads, dtype=torch.float32, device=device)
    ks = torch.zeros(m, dtype=torch.int32, device=device)
    ke = torch.full((m,), n, dtype=torch.int32, device=device)
    kv_group = (
        _select_prefill_kv_group(m, n)
        if kv_group_override is None
        else kv_group_override
    )
    _fp8_mqa_logits_triton_impl(q, (k, scales), weights, ks, ke, kv_group)


def warmup_fp8_paged_mqa_logits_triton(
    num_heads: int,
    head_dim: int,
    block_size: int,
    device: torch.device,
) -> None:
    """Prime the paged-decode `@triton.autotune` cache for the indexer's
    logits kernel (see `warmup_fp8_mqa_logits_triton` for rationale).
    """
    num_blocks = 2
    q = torch.empty(1, 1, num_heads, head_dim, dtype=torch.float8_e4m3fn, device=device)
    kv_cache = torch.zeros(
        num_blocks, block_size, 1, head_dim + 4, dtype=torch.uint8, device=device
    )
    weights = torch.zeros(1, num_heads, dtype=torch.float32, device=device)
    context_lens = torch.tensor([block_size], dtype=torch.int32, device=device)
    block_tables = torch.zeros(1, 1, dtype=torch.int32, device=device)
    fp8_paged_mqa_logits_triton(
        q, kv_cache, weights, context_lens, block_tables, max_model_len=block_size
    )
