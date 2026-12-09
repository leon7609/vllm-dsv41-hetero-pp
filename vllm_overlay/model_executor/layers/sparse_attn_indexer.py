# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by vllm-dsv41-hetero-pp contributors (Apache-2.0).
"""Custom Sparse Attention Indexer layers."""

import math

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm import _cpu_ops as cpu_ops
from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import (
    CUDAGraphMode,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.distributed import (
    get_dcp_group,
    get_pcp_group,
)
# dsv41 v2: DSV4_LOGITS_ROW_CHUNK now lives in dsv41_kvx; keep the kernel lines fixed.
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    apply_candidate_mask as _apply_candidate_mask,
)
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    select_candidate_blocks as _select_candidate_blocks,
    select_candidate_blocks_from_scores as _select_candidate_blocks_from_scores,
)
from vllm.model_executor.kernels.attention.dsa.fused_mqa_topk import (
    fused_mqa_topk_chunk,
    fused_mqa_topk_key_scales,
    fused_mqa_topk_prefill,
    get_fused_mqa_topk_workspaces,
    use_fused_mqa_topk,
)
from vllm.model_executor.layers import dsv41_idx_topk_blocks as _g12b  # dsv41 G12b
from vllm.model_executor.layers.indexer_topk import (
    RADIX_TOPK_WORKSPACE_SIZE,
    deep_select_topk,
    get_indexer_topk,
    is_deep_select_supported,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import (
    fp8_fp4_mqa_logits,
    fp8_fp4_paged_mqa_logits,
    get_paged_mqa_logits_metadata,
    has_deep_gemm,
    is_deep_gemm_supported,
    mqa_logits_mx_inputs,
    mqa_logits_use_mx_scales,
)
from vllm.utils.import_utils import has_cutedsl
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import (
    STR_DTYPE_TO_TORCH_DTYPE,
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
    dense_logits_rows,
)
from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton
from vllm.v1.attention.ops.mqa_logits_candidates_triton import (
    candidate_topk_decode,
    candidate_topk_prefill,
    topk_from_full_logits_via_candidates,
    use_candidate_logits,
)
from vllm.v1.attention.ops.mqa_logits_triton import (
    fp8_mqa_logits_triton,
    fp8_mqa_logits_triton_predecoded,  # dsv41 KVX
    neon_quantize_int8_k,  # dsv41 neon-idx-prefill
    fp8_paged_mqa_logits_triton,
)
from vllm.v1.attention.ops.pcp import maybe_gather_indexer_k
from vllm.v1.worker.gpu import dsv41_kvx as _kvx  # dsv41 KVX: S1 scratch (post-KV)
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

# MXFP4 layout: 2 values packed per byte, ue8m0 (1-byte) scale per block of 32.
MXFP4_BLOCK_SIZE = 32

# dsv41: rows per dense call of the SM8x Triton prefill logits (production 64).
# The [rows, N] logits and the top-k scratch scale with the context and are
# invisible to the memory profile; a row's top-k only reads its own [ks, ke),
# so blocking over rows is exact. Use the row chunk from dsv41_kvx for the
# SM8x Triton prefill that can take the row-chunked path.
# The former configuration cache was removed; keep the kernel lines fixed.


def _top_k_per_row_prefill_torch(
    logits: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    candidates: torch.Tensor | None = None,  # dsv41 G12b
    candidate_block_size: int = 0,  # dsv41 G12b
    premasked: bool = False,  # dsv41 KVX
) -> None:
    """torch.topk with ``top_k_per_row_prefill``'s output contract.

    On SM8x the CUDA kernel's histogram path, taken by rows with more than
    ``topk_tokens`` candidates, reproduces as an ``Xid 31 MMU Fault`` on long
    prefills. Selects the top ``topk_tokens`` positions of ``logits[i, ks:ke)``
    per row, emits them relative to ``ks`` in ascending position order, and
    pads short rows with ``-1``. Candidate masks were already applied in place.

    dsv41 G12b: a wide enough block takes the block-max prefilter instead (same
    selected set, same output contract; ``candidates`` = the layer's
    just-written candidate blocks, reused at L20).

    dsv41 KVX: ``premasked=True`` skips the bool-mask fill. Only for logits
    from the Triton prefill kernel, which already stores ``-inf`` at every column
    outside ``[ks, ke)``, so the fill would rewrite ``-inf`` with ``-inf``.
    """
    if _g12b.prefill_topk_blocks(  # dsv41 G12b; dsv41 v2: always on
        logits,
        cu_seqlen_ks,
        cu_seqlen_ke,
        topk_indices,
        topk_tokens,
        candidates,
        candidate_block_size,
    ):
        return
    # dsv41 R6: zero-alloc in-place causal mask + row-chunked top-k (<= 16 MiB
    # scratch per call) live below sparse_attn_indexer to keep earlier Triton
    # kernel line numbers fixed.
    _top_k_per_row_prefill_torch_tail(
        logits,
        cu_seqlen_ks,
        cu_seqlen_ke,
        topk_indices,
        topk_tokens,
        premasked=premasked,
    )
    #
    #
    #
    #
    #
    #
    #
    #
    #
    #
    #
    #


def _prefill_topk_needs_torch_fallback() -> bool:
    """SM12x per PR #49897 (the CUDA kernel faults there; never merged upstream) and
    SM8x (see _top_k_per_row_prefill_torch). dsv41 v2: the VLLM_DSV4_PREFILL_TOPK_TORCH
    override is gone (config refuses the name at boot).
    """
    if not current_platform.is_cuda():
        return False
    return current_platform.is_device_capability_family(
        120
    ) or not current_platform.has_device_capability(90)


def _assert_cutedsl_dcp_merge_supported(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    k: int,
) -> None:
    # The DCP merge only supports the CuteDSL path (Triton pack kernel + CuteDSL
    # stable-topk selector); there is no PyTorch fallback. The first cut targets
    # Blackwell/Hopper with index_topk in (512, 1024, 2048) (the selector's radix
    # sizing); the Triton pack itself has no shape/topk constraints.
    if not has_cutedsl():
        raise RuntimeError(
            "DCP sparse-indexer merge requires CuteDSL; install it or disable DCP."
        )
    if logits.device.type != "cuda":
        raise RuntimeError("DCP sparse-indexer merge requires CUDA tensors.")
    if logits.dtype != torch.float32 or topk_indices.dtype != torch.int32:
        raise RuntimeError(
            "DCP sparse-indexer merge requires fp32 logits and int32 indices."
        )
    if k not in (512, 1024, 2048):
        raise RuntimeError(
            f"DCP sparse-indexer merge requires index_topk in (512, 1024, 2048); "
            f"got {k}."
        )


def _merge_dcp_topk_global(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None = None,
    logits_dtype: torch.dtype = torch.float32,
    num_positions: int | None = None,
) -> None:
    """Merge each DCP rank's local top-K into the global top-K.

    ``topk_indices`` are this rank's local top-K positions into its 1/N KV
    shard. A token in the global top-K must also be in its owning rank's local
    top-K (at most ``topk_tokens - 1`` tokens rank globally above it, hence at
    most that many on its own rank), so exchanging only the per-rank local
    candidates is exact -- equivalent to all-gathering the full logit matrix,
    but it ships ``dcp_world_size * topk_tokens`` candidates instead of the whole
    score row. Overwrites ``topk_indices`` with global token ids (``-1`` for
    padding); the attention backend localizes them back to physical slots per
    rank.
    The selector keys only the score bits that ``logits_dtype`` (the dtype the
    MQA logits were computed in, before the FP32 upcast) carries and the id
    bits that positions below ``num_positions`` use.
    """
    if dcp_world_size <= 1:
        return

    # CuteDSL-only path (no PyTorch fallback): Triton-pack each rank's
    # (score, global_id) candidates on-device, all-gather, then the CuteDSL
    # stable-topk selector.
    _assert_cutedsl_dcp_merge_supported(logits, topk_indices, topk_tokens)
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        dcp_topk_id_bits,
        dcp_topk_score_bits,
        pack_dcp_topk_candidates_cutedsl,
        stable_topk_from_gathered_candidates_cutedsl,
    )

    packed = torch.empty(
        (*topk_indices.shape, 2),
        dtype=torch.float32,
        device=topk_indices.device,
    )
    pack_dcp_topk_candidates_cutedsl(
        logits,
        topk_indices,
        packed,
        dcp_rank,
        dcp_world_size,
        cp_interleave,
        row_starts,
    )
    # Gather along dim 0 and let the selector read the rank-major
    # [world_size, rows, topk, 2] result: a dim-1 gather would reorder it into
    # [rows, world_size * topk, 2] with a full extra copy.
    gathered = get_dcp_group().all_gather(packed, dim=0)
    stable_topk_from_gathered_candidates_cutedsl(
        gathered.view(dcp_world_size, *packed.shape),
        topk_tokens,
        out=topk_indices,
        score_bits=dcp_topk_score_bits(logits_dtype),
        id_bits=32 if num_positions is None else dcp_topk_id_bits(num_positions),
    )


def dcp_gather_kv_rows(
    local_padded: torch.Tensor,
    deinterleave_idx: torch.Tensor,
    gathered_buf: torch.Tensor,
    out_buf: torch.Tensor,
) -> torch.Tensor:
    """All-gather this rank's KV shard and return it in global token order."""
    gathered = gathered_buf[: get_dcp_group().world_size * local_padded.shape[0]]
    dist.all_gather_into_tensor(
        gathered, local_padded.contiguous(), group=get_dcp_group().device_group
    )
    return torch.index_select(
        gathered, 0, deinterleave_idx, out=out_buf[: deinterleave_idx.shape[0]]
    )


@triton.jit
def _fused_indexer_q_rope_quant_kernel(
    positions,
    q,
    q_s0,
    q_s1,
    cos_sin_cache,
    cos_sin_s0,
    q_fp8,
    q_fp8_s0,
    q_fp8_s1,
    weights,
    weights_s0,
    weights_s1,
    weights_out,
    weights_out_s0,
    weights_out_s1,
    softmax_scale,
    head_scale,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    is_neox: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    offs32 = tl.arange(0, 32)
    offs64 = tl.arange(0, 64)

    pos = tl.load(positions + token)
    cos = tl.load(cos_sin_cache + pos * cos_sin_s0 + offs32).to(tl.float32)
    sin = tl.load(cos_sin_cache + pos * cos_sin_s0 + 32 + offs32).to(tl.float32)
    q_base = q + token * q_s0 + head * q_s1
    out_base = q_fp8 + token * q_fp8_s0 + head * q_fp8_s1

    if is_neox:
        # NeoX layout, x0 = q[0:32], x1 = q[32:64]
        x0 = tl.load(q_base + offs32).to(tl.float32)
        x1 = tl.load(q_base + 32 + offs32).to(tl.float32)
    else:
        # interleaved layout
        # x0 = q[0, 2, 4, ...], x1 = q[1, 3, 5, ...]
        x0 = tl.load(q_base + offs32 * 2).to(tl.float32)
        x1 = tl.load(q_base + offs32 * 2 + 1).to(tl.float32)
    r0 = (x0 * cos - x1 * sin).to(tl.bfloat16).to(tl.float32)
    r1 = (x1 * cos + x0 * sin).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(r0)), tl.max(tl.abs(r1)))

    q_nope = tl.load(q_base + 64 + offs64).to(tl.float32)
    amax = tl.maximum(amax, tl.max(tl.abs(q_nope)))
    scale_raw = tl.maximum(amax, 1e-10) * (1.0 / fp8_max)
    # e8m0 format
    q_scale = tl.math.exp2(tl.ceil(tl.log2(scale_raw)))

    if is_neox:
        tl.store(
            out_base + offs32,
            tl.clamp(r0 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
        tl.store(
            out_base + 32 + offs32,
            tl.clamp(r1 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
    else:
        tl.store(
            out_base + offs32 * 2,
            tl.clamp(r0 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
        tl.store(
            out_base + offs32 * 2 + 1,
            tl.clamp(r1 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
    tl.store(
        out_base + 64 + offs64,
        tl.clamp(q_nope / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
    )

    weight = tl.load(weights + token * weights_s0 + head * weights_s1).to(tl.float32)
    tl.store(
        weights_out + token * weights_out_s0 + head * weights_out_s1,
        weight * q_scale * softmax_scale * head_scale,
    )


def fused_indexer_q_rope_quant(
    positions: torch.Tensor,
    q: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    weights: torch.Tensor,
    softmax_scale: float,
    head_scale: float,
    is_neox: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert current_platform.is_cuda()
    assert q.dtype == torch.bfloat16
    assert q.shape[-1] == 128
    assert cos_sin_cache.shape[-1] == 64
    assert weights.shape == q.shape[:2]

    q_fp8 = torch.empty_like(q, dtype=current_platform.fp8_dtype())
    weights_out = torch.empty_like(weights, dtype=torch.float32)
    fp8_min, fp8_max = get_fp8_min_max()
    _fused_indexer_q_rope_quant_kernel[(q.shape[0], q.shape[1])](
        positions,
        q,
        q.stride(0),
        q.stride(1),
        cos_sin_cache,
        cos_sin_cache.stride(0),
        q_fp8,
        q_fp8.stride(0),
        q_fp8.stride(1),
        weights,
        weights.stride(0),
        weights.stride(1),
        weights_out,
        weights_out.stride(0),
        weights_out.stride(1),
        softmax_scale,
        head_scale,
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        is_neox=is_neox,
        num_warps=1,
    )
    return q_fp8, weights_out


@triton.jit
def _upcast_logits_kernel(src_ptr, dst_ptr, row_ends_ptr, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    end = tl.load(row_ends_ptr + row)
    src_ptr += row.to(tl.int64) * stride
    dst_ptr += row.to(tl.int64) * stride
    for start in range(tl.program_id(1) * BLOCK, end, tl.num_programs(1) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < end
        vals = tl.load(src_ptr + offs, mask=mask)
        tl.store(dst_ptr + offs, vals.to(tl.float32), mask=mask)


def as_fp32_logits(logits: torch.Tensor, row_ends: torch.Tensor) -> torch.Tensor:
    """Upcast BF16 MQA logits for the FP32 top-k kernels.

    Only columns below ``row_ends`` (int32, one per row) are converted, the
    span the consumers read; DeepGEMM's aligned row stride is kept.
    """
    if logits.dtype == torch.float32:
        return logits
    out = torch.empty_strided(
        logits.shape, logits.stride(), dtype=torch.float32, device=logits.device
    )
    num_rows, width = logits.shape
    if num_rows == 0 or width == 0:
        return out
    assert row_ends.numel() == num_rows and row_ends.dtype == torch.int32
    block = 1024
    splits = min(triton.cdiv(width, block), max(1, 1024 // num_rows))
    _upcast_logits_kernel[(num_rows, splits)](
        logits, out, row_ends.contiguous(), logits.stride(0), BLOCK=block
    )
    return out


def _decode_chunk_ranges(
    rows: int, width: int, budget: int, itemsize: int
) -> list[tuple[int, int]]:
    """Partition independent Q rows under a payload budget of logits whose
    elements take ``itemsize`` bytes."""
    if budget < 0:
        raise ValueError("Decode logits budget must be nonnegative")
    if not rows or not budget or rows * width * itemsize <= budget:
        return []
    limit = budget // (itemsize * width) // 16 * 16
    if limit < 16:
        raise ValueError("Decode logits budget must fit at least 16 logits rows")
    units = (rows + 15) // 16
    count = (units + limit // 16 - 1) // (limit // 16)
    base, extra = divmod(units, count)
    ranges = []
    start = 0
    # Allocate the largest scratch first so later graph nodes can reuse it.
    for i in range(count):
        end = min(rows, start + 16 * (base + (i < extra)))
        ranges.append((start, end))
        start = end
    return ranges


def _varlen_decode_rows(
    q: torch.Tensor,
    q_scale: torch.Tensor | None,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    decode: DeepSeekV32IndexerDecodeMetadata,
    max_model_len: int,
    max_seq_len: int,
    topk_backend: str,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
    logits_dtype: torch.dtype,
    start: int,
    end: int,
) -> None:
    """The varlen (SM100) decode logits, candidate selection and top-k of rows
    ``[start, end)``, with the slice's own DeepGEMM schedule."""
    assert decode.indices is not None
    seq_lens = decode.seq_lens[start:end]
    indices = decode.indices[start:end]
    schedule = decode.schedule_metadata
    if end - start < decode.seq_lens.shape[0]:
        schedule = get_paged_mqa_logits_metadata(
            seq_lens, kv_cache.shape[1], schedule.shape[0] - 1, indices=indices
        )
    logits = fp8_fp4_paged_mqa_logits(
        (q[start:end], q_scale[start:end] if q_scale is not None else None),
        kv_cache,
        weights[start:end],
        seq_lens,
        decode.block_table[start:end],
        schedule,
        max_model_len=max_model_len,
        logits_dtype=logits_dtype,
        indices=indices,
    )
    row_ends = seq_lens.view(-1)
    selector = get_indexer_topk(topk_backend)
    if not selector.takes_bf16_logits(logits, topk_tokens, end - start):
        logits = as_fp32_logits(logits, row_ends)
    if candidate_blocks is not None:
        candidates = candidate_blocks[start:end]
        if candidate_write:
            _select_candidate_blocks(
                logits,
                None,
                row_ends,
                candidates.shape[1],
                candidate_block_size,
                candidates,
                1,
                score_dtype=(
                    torch.float32 if topk_backend in ("auto", "persistent") else None
                ),
            )
        else:
            _apply_candidate_mask(
                logits, None, row_ends, candidates, candidate_block_size, 1
            )
    selector(
        logits,
        seq_lens,
        1,
        topk_indices_buffer[start:end, :topk_tokens],
        topk_tokens,
        max_seq_len,
    )


def _gather_workspace_shapes(
    total_seq_lens: int,
    head_dim: int,
    fp8_dtype: torch.dtype,
    use_fp4_cache: bool,
) -> tuple[tuple[tuple[int, int], torch.dtype], tuple[tuple[int, int], torch.dtype]]:
    """Return ((values_shape, values_dtype), (scales_shape, scales_dtype)) for
    the K-gather workspace. FP8 path: (T, head_dim) fp8 + (T, 4) uint8 fp32
    scales. MXFP4 path: (T, head_dim // 2) uint8 packed mxfp4 +
    (T, head_dim // MXFP4_BLOCK_SIZE) uint8 ue8m0 scales."""
    if use_fp4_cache:
        return (
            ((total_seq_lens, head_dim // 2), torch.uint8),
            ((total_seq_lens, head_dim // MXFP4_BLOCK_SIZE), torch.uint8),
        )
    return (
        ((total_seq_lens, head_dim), fp8_dtype),
        ((total_seq_lens, 4), torch.uint8),
    )


def kv_cache_as_quant_view(
    kv_cache: torch.Tensor,
    head_dim: int,
    use_fp4_cache: bool,
) -> torch.Tensor:
    """4D ``[num_blocks, block_size, 1, head_width]`` view expected by
    DeepGEMM, from the 3D indexer kv-cache allocation."""
    if use_fp4_cache:
        assert kv_cache.ndim == 3 and kv_cache.dtype == torch.uint8
        num_blocks, block_size, _ = kv_cache.shape
        page_bytes = int(kv_cache.stride(0))
        fp4_bytes = head_dim // 2 + head_dim // MXFP4_BLOCK_SIZE
        return torch.as_strided(
            kv_cache,
            size=(num_blocks, block_size, 1, fp4_bytes),
            stride=(page_bytes, fp4_bytes, fp4_bytes, 1),
        )
    return kv_cache.unsqueeze(-2)


@eager_break_during_capture
def sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool,
    use_pcp: bool,
    pcp_shard_decode_requests: bool,
    dense_mha_metadata_layer_name: LayerNameType,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = False,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    topk_backend: str = "auto",
    logits_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    # careful! this will be None in dummy run
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    fp8_dtype = current_platform.fp8_dtype()
    k_cache_prefix = _resolve_layer_name(k_cache_prefix)
    # SM8x has no DeepGEMM: score with the Triton kernels instead.
    use_deep_gemm = (
        not current_platform.is_cuda() or current_platform.has_device_capability(90)
    )
    if not use_deep_gemm:
        assert not use_fp4_cache, "The SM8x Triton indexer does not support FP4 KV"

    if candidate_blocks is not None:
        # Candidate blocks are request-local; the DCP-sharded logits layout
        # would need per-rank translation that is not implemented.
        assert dcp_world_size == 1, (
            "v4.1 two-level candidate filtering is not supported with DCP."
        )
        assert candidate_block_size > 0

    fused_mqa_topk = use_fused_mqa_topk(
        query_shape=q_quant.shape[1:],
        topk=topk_tokens,
        fp4_cache=use_fp4_cache,
        full_context=use_pcp or dcp_world_size == 1,
        candidate_selection=candidate_blocks is not None,
    )

    # DeepSelect ranks BF16 decode logits directly; other top-k backends and
    # the DCP merge read an FP32 copy.
    fp32_decode_logits = topk_backend != "deep_select" or dcp_world_size != 1

    decode_budget = envs.VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB * 1024 * 1024
    chunk_decode = (
        decode_budget > 0
        and current_platform.is_device_capability_family(100)
        and not use_pcp
        and dcp_world_size == 1
        and topk_backend in ("auto", "persistent")
        and topk_tokens in (512, 1024, 2048)
    )

    # assert isinstance(attn_metadata, dict)
    if not isinstance(attn_metadata, dict):
        # Reserve workspace for indexer during profiling run
        values_spec, scales_spec = _gather_workspace_shapes(
            total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
        )
        profile_specs: list[tuple[tuple[int, ...], torch.dtype]] = [
            values_spec,
            scales_spec,
            ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
        ]
        if use_pcp and dcp_world_size > 1:
            # The PCP+DCP path takes an all-gather destination and a
            # de-interleaved result.
            gather_spec = _gather_workspace_shapes(
                total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
            )
            profile_specs.extend(gather_spec * 2)
        current_workspace_manager().get_simultaneous(*profile_specs)
        if fused_mqa_topk:
            # Allocate the largest fused_mqa_topk workspaces so they are
            # accounted for (freed again, they overlap the dense logits below).
            get_fused_mqa_topk_workspaces(q_quant.device, q_quant.shape[0])

        # Decode rows per step: each decode is padded to 1 + speculative tokens.
        # The profiling run sets the vLLM config; other dummy runs may not.
        max_decode_tokens = 0
        if (cfg := get_current_vllm_config_or_none()) is not None:
            max_decode_tokens = min(
                cfg.scheduler_config.max_num_seqs,
                cfg.scheduler_config.max_num_batched_tokens,
            ) * (1 + cfg.num_speculative_tokens)

        # Needed with the fused kernel too: chunks fused_mqa_topk_chunk keeps
        # dense take this path (row-split to stay within the budget).
        # Dummy allocation for the peak logits memory during inference: a
        # prefill chunk's, or the decode logits, which eager and piecewise
        # steps allocate outside the CUDA graph pools. DeepGEMM emits them in
        # `logits_dtype`, each row holding whole KV splits at a 1024-byte
        # stride; an FP32 copy of BF16 logits keeps that stride. Prefill always
        # reads FP32 logits, and the chunk splitter caps them at the budget.
        split_kv = 384 if current_platform.is_device_capability_family(100) else 256
        row_align = math.lcm(split_kv, 1024 // logits_dtype.itemsize)
        copy_bytes = 0 if logits_dtype == torch.float32 else torch.float32.itemsize
        decode_copy_bytes = copy_bytes if fp32_decode_logits else 0
        if chunk_decode:
            # A decode chunk holds at most the budget, read in place by top-k.
            max_decode_tokens = min(
                max_decode_tokens,
                decode_budget // (logits_dtype.itemsize * max_model_len),
            )
            decode_copy_bytes = 0
        prefill_budget = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
        max_logits_bytes = max(
            prefill_budget
            // torch.float32.itemsize
            * (logits_dtype.itemsize + copy_bytes),
            max_decode_tokens
            * round_up(max_model_len, row_align)
            * (logits_dtype.itemsize + decode_copy_bytes),
        )
        _ = torch.empty(
            max_logits_bytes, dtype=torch.uint8, device=hidden_states.device
        )

        return sparse_attn_indexer_fake(
            hidden_states,
            k_cache_prefix,
            kv_cache,
            q_quant,
            q_scale,
            k,
            weights,
            quant_block_size,
            scale_fmt,
            topk_tokens,
            head_dim,
            max_model_len,
            total_seq_lens,
            topk_indices_buffer,
            skip_k_cache_insert,
            use_pcp,
            pcp_shard_decode_requests,
            dense_mha_metadata_layer_name,
            use_fp4_cache,
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
            candidate_write=candidate_write,
        )
    attn_metadata_narrowed = attn_metadata[k_cache_prefix]
    assert isinstance(attn_metadata_narrowed, DeepseekV32IndexerMetadata)
    slot_mapping = attn_metadata_narrowed.slot_mapping
    has_decode = attn_metadata_narrowed.num_decodes > 0
    prefill_metadata = attn_metadata_narrowed.prefill
    # If all prefills are shorter than the compression ratio, chunks are empty:
    # there are no compressed KV entries to score or select with top-k.
    # Skip prefill workspace setup, which calls max() on the chunks and would
    # raise ValueError for an empty list.
    has_prefill = prefill_metadata is not None and bool(prefill_metadata.chunks)
    num_decode_tokens = attn_metadata_narrowed.num_decode_tokens

    # q_scale is required iff the FP4 cache path is enabled; the FP8 path
    # folds the Q scale into `weights` inside fused_indexer_q_rope_quant.
    if use_fp4_cache:
        assert q_scale is not None, "use_fp4_cache=True requires q_scale"
    else:
        assert q_scale is None, "q_scale must be None when use_fp4_cache=False"

    # During speculative decoding, k may be padded to the CUDA graph batch
    # size while slot_mapping only covers actual tokens. Truncate k to avoid
    # out-of-bounds reads in the kernel.
    # Keep PCP padding so every rank contributes the same all-gather shape.
    num_tokens = slot_mapping.shape[0]
    if k is not None:
        # MTP draft decodes are replicated and use an unexpanded slot mapping.
        if use_pcp and num_tokens > k.shape[0]:
            num_tokens //= get_pcp_group().world_size
        k = k[:num_tokens]

    if not skip_k_cache_insert:
        assert k is not None
        k, slot_mapping_for_cache = maybe_gather_indexer_k(
            k,
            slot_mapping,
            num_decode_tokens,
            use_pcp,
            pcp_shard_decode_requests=pcp_shard_decode_requests,
        )
        # scale_fmt can be None, but the function expects str
        assert scale_fmt is not None
        assert not use_fp4_cache, "Unfused FP4 Insert is not supported yet"
        ops.indexer_k_quant_and_cache(
            k,
            kv_cache,
            slot_mapping_for_cache,
            quant_block_size,
            "mxfp8" if mqa_logits_use_mx_scales() else scale_fmt,
        )
    # The indexer and main MLA may classify the same short extend differently
    # because they use independent decode thresholds. Only the main MLA route
    # can determine whether the top-k indices will be consumed.
    if forward_context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
        dense_mha_layer = _resolve_layer_name(dense_mha_metadata_layer_name)
        if dense_mha_layer:
            mla_metadata = attn_metadata.get(dense_mha_layer)
            prefill_metadata = getattr(mla_metadata, "prefill", None)
            if (
                getattr(prefill_metadata, "use_dense_mha", False)
                and getattr(mla_metadata, "num_decode_tokens", -1) == 0
                and not torch.cuda.is_current_stream_capturing()
            ):
                # Deliberately leave the buffer untouched. Dense MHA does not
                # consume top-k indices for this batch; clearing it would be
                # unnecessary work.
                return topk_indices_buffer

    # The buffer must be pre-filled with -1 (the "no token" sentinel) before the
    # top-k kernels scatter valid indices into it. On the fused deepseek_v32
    # nvidia path, _fused_norm_rope_kernel already cleared the same
    # [:num_tokens, :topk] region earlier in this forward, so skip the redundant
    # fill.
    if not skip_topk_buffer_clear:
        topk_indices_buffer[: hidden_states.shape[0]] = -1
    if has_prefill:
        prefill_metadata = attn_metadata_narrowed.prefill
        assert prefill_metadata is not None
        row_chunk = _kvx.LOGITS_ROW_CHUNK if not use_deep_gemm and dcp_world_size <= 1 else 0

        # Get the shared workspace buffers once, sized for this batch's largest
        # chunk rather than the profiled bound (total_seq_lens), so the scratch
        # stays at the workspace head and leaves retained tail spans intact.
        # Layout switches between FP8 (head_dim bytes + 4-byte fp32 scale) and
        # MXFP4 (head_dim/2 bytes packed + head_dim/MXFP4_BLOCK_SIZE ue8m0
        # scales) based on use_fp4_cache.
        workspace_manager = current_workspace_manager()
        values_spec, scales_spec = _gather_workspace_shapes(
            max(c.max_local_total_seq_lens for c in prefill_metadata.chunks),
            head_dim,
            fp8_dtype,
            use_fp4_cache,
        )
        # PCP + DCP needs two more pairs: the rank-major all-gather destination
        # and the de-interleaved result.
        pcp_chunks = [
            (c, c.pcp_deinterleave_idx)
            for c in prefill_metadata.chunks
            if c.pcp_deinterleave_idx is not None
        ]
        gather_specs: list[tuple[tuple[int, int], torch.dtype]] = []
        if pcp_chunks:
            gathered_rows = max(
                dcp_world_size * c.local_total_seq_lens for c, _ in pcp_chunks
            )
            deinterleaved_rows = max(idx.shape[0] for _, idx in pcp_chunks)
            for rows in (gathered_rows, deinterleaved_rows):
                gather_specs.extend(
                    _gather_workspace_shapes(rows, head_dim, fp8_dtype, use_fp4_cache)
                )
        k_quant_full, k_scale_full, *gather_bufs = workspace_manager.get_simultaneous(
            values_spec,
            scales_spec,
            *gather_specs,
        )
        # Under ShardQ the chunks index the shardq_gather_indices tokens.
        prefill_q, prefill_q_scale, prefill_weights = q_quant, q_scale, weights
        if (indices := prefill_metadata.shardq_gather_indices) is not None:
            assert candidate_blocks is None
            prefill_q, prefill_weights = q_quant[indices], weights[indices]
            if q_scale is not None:
                prefill_q_scale = q_scale[indices]
        for chunk in prefill_metadata.chunks:
            cu_seqlen_ks = chunk.cu_seqlen_ks
            cu_seqlen_ke = chunk.cu_seqlen_ke
            assert chunk.local_cu_seq_lens is not None
            k_quant = k_quant_full[: chunk.max_local_total_seq_lens]
            k_scale = k_scale_full[: chunk.max_local_total_seq_lens]
            if not chunk.skip_kv_gather and chunk.local_total_seq_lens > 0:
                ops.cp_gather_indexer_k_quant_cache(
                    kv_cache,
                    k_quant,
                    k_scale,
                    chunk.block_table,
                    chunk.local_cu_seq_lens,
                )

            row_start, row_end = chunk.token_start, chunk.token_end

            # PCP + DCP KV all-gather.
            deinterleave_idx = chunk.pcp_deinterleave_idx
            if deinterleave_idx is not None:
                # local_total_seq_lens is the PCP-padded extent here, so every
                # rank contributes an identically shaped shard.
                gathered_values, gathered_scales, out_values, out_scales = gather_bufs
                shard = k_quant[: chunk.local_total_seq_lens]
                k_quant = dcp_gather_kv_rows(
                    shard, deinterleave_idx, gathered_values, out_values
                )
                k_scale = dcp_gather_kv_rows(
                    k_scale[: chunk.local_total_seq_lens],
                    deinterleave_idx,
                    gathered_scales,
                    out_scales,
                )

            q_slice = prefill_q[row_start:row_end]
            q_scale_slice = (
                prefill_q_scale[row_start:row_end]
                if prefill_q_scale is not None
                else None
            )
            topk_indices = topk_indices_buffer[row_start:row_end, :topk_tokens]

            # DeepGEMM returns compressed logits: row i starts at K position
            # cu_seqlen_ks[i]. None means every row starts at column zero.
            row_starts: torch.Tensor | None = None
            # Rows per dense logits call under the logits budget.
            dense_rows = dense_logits_rows(chunk.max_seqlen_k)
            use_deep_select = False
            if chunk.local_total_seq_lens == 0 or q_slice.shape[0] == 0:
                logits = q_slice.new_empty((q_slice.shape[0], 0), dtype=torch.float32)
                topk_indices.fill_(-1)
            elif fused_mqa_topk and fused_mqa_topk_chunk(
                chunk.max_seqlen_k,
                k_quant.shape[0],
                topk_tokens,
                q_slice.shape[0],
                dense_rows,
            ):
                fused_mqa_topk_prefill(
                    q_slice,
                    k_quant,
                    fused_mqa_topk_key_scales(k_scale),
                    prefill_weights[row_start:row_end],
                    cu_seqlen_ks,
                    cu_seqlen_ke,
                    topk_indices,
                )
                logits = q_slice.new_empty((q_slice.shape[0], 0), dtype=torch.float32)
            elif (
                _kvx.SCRATCH is not None
                and row_chunk > 0
                and not use_fp4_cache
                and not use_candidate_logits(
                    candidate_blocks,
                    candidate_write,
                    candidate_block_size,
                    k_quant.shape[0],
                )
                and _kvx.SCRATCH.fits(k_quant.shape[0], q_slice)
            ):
                # dsv41 KVX S1: the row-chunked SM80 path below on this rank's
                # fixed post-KV scratch (dsv41_kvx.SCRATCH). Q / K go to bf16 once
                # per chunk (the bytes the per-block `.to(bf16)` produces), logits
                # and candidate scores land in fixed buffers, the torch top-k skips
                # its bool masks (premasked). Same row blocks, same kernel launches,
                # same top-k; nothing scales with the context, so the caching
                # allocator cannot ratchet.
                sc = _kvx.SCRATCH
                num_k = k_quant.shape[0]
                total_rows = q_slice.shape[0]
                step = sc.rows(num_k, row_chunk)
                k_scale_view = k_scale.view(torch.float32).squeeze(-1)
                q_bf16, k_bf16 = sc.decode(q_slice, k_quant)
                _neon_k_i8 = (  # dsv41 neon-idx-prefill: quantize K once per chunk, not per row-block
                    neon_quantize_int8_k(k_bf16, k_scale_view)
                    if num_k >= 16384  # dsv41 v2: DSV41_NEON_IDX_PREFILL_INT8 folded (always on)
                    else None
                )
                sc_candidates = (
                    candidate_blocks[row_start:row_end]
                    if candidate_blocks is not None
                    else None
                )
                for r0 in range(0, total_rows, step):
                    r1 = min(r0 + step, total_rows)
                    logits = fp8_mqa_logits_triton_predecoded(
                        q_bf16[r0:r1],
                        k_bf16,
                        k_scale_view,
                        prefill_weights[row_start + r0 : row_start + r1],
                        cu_seqlen_ks[r0:r1],
                        cu_seqlen_ke[r0:r1],
                        sc.logits(r1 - r0, num_k),
                        neon_k_int8=_neon_k_i8,
                    )
                    if sc_candidates is not None:
                        if candidate_write:
                            _select_candidate_blocks(
                                logits,
                                cu_seqlen_ks[r0:r1],
                                cu_seqlen_ke[r0:r1],
                                sc_candidates.shape[1],
                                candidate_block_size,
                                sc_candidates[r0:r1],
                                scores_out=sc.scores,
                            )
                        else:
                            _apply_candidate_mask(
                                logits,
                                cu_seqlen_ks[r0:r1],
                                cu_seqlen_ke[r0:r1],
                                sc_candidates[r0:r1],
                                candidate_block_size,
                            )
                    # dsv41 v2: always the torch top-k here. This branch needs
                    # `not use_deep_gemm` = CUDA below SM90, where
                    # _prefill_topk_needs_torch_fallback() is True; the
                    # ops.top_k_per_row_prefill branch was unreachable.
                    _top_k_per_row_prefill_torch(
                        logits,
                        cu_seqlen_ks[r0:r1],
                        cu_seqlen_ke[r0:r1],
                        topk_indices[r0:r1],
                        topk_tokens,
                        # dsv41 G12b: L20's candidates, written just above.
                        candidates=sc_candidates[r0:r1]
                        if sc_candidates is not None and candidate_write
                        else None,
                        candidate_block_size=candidate_block_size,
                        premasked=True,
                    )
                    del logits
                logits = q_slice.new_empty((0, 0), dtype=torch.float32)
            else:
                # DeepGEMM scalar-type tags (zero-copy): MXFP4 values → int8
                # (kPackedFP4), scales → int32 squeezed to 1-D kv_sf / 2-D q_sf.
                if use_fp4_cache:
                    q_slice_cast = q_slice.view(torch.int8)
                    k_quant_cast = k_quant.view(torch.int8)
                    k_scale_cast = k_scale.view(torch.int32).squeeze(-1)
                else:
                    q_slice_cast = q_slice
                    k_quant_cast = k_quant
                    k_scale_cast = k_scale.view(
                        torch.int32 if mqa_logits_use_mx_scales() else torch.float32
                    ).squeeze(-1)
                if (
                    row_chunk > 0
                    and not use_candidate_logits(
                        candidate_blocks,
                        candidate_write,
                        candidate_block_size,
                        k_quant_cast.shape[0],
                    )
                ):
                    # dsv41: the SM8x Triton row block; candidate consumers
                    # (their own compact kernel) keep the single launch.
                    dense_rows = row_chunk
                elif (
                    use_deep_gemm
                    and dcp_world_size == 1
                    and _prefill_topk_needs_torch_fallback()
                ):
                    # dsv41 R6: bound SM120 DeepGEMM prefill logits to 64 MiB per
                    # sub-chunk so logits + topk stays <= 88 MiB (vs 1,408 MiB)
                    # and caching-allocator segments stay <= 64 MiB across contexts.
                    dense_rows = min(
                        dense_rows, _sm120_prefill_dense_rows(chunk.max_seqlen_k)
                    )
                # Chunks planned for fused_mqa_topk are not bounded by the logits
                # budget: split their rows (budget-planned chunks, the only ones
                # under DCP, are one window, so the merge below sees all the
                # rows).
                logits = q_slice_cast.new_empty((0, 0), dtype=torch.float32)
                for sub in range(0, q_slice.shape[0], dense_rows):
                    rows = slice(sub, min(sub + dense_rows, q_slice.shape[0]))
                    tokens = slice(row_start + rows.start, row_start + rows.stop)
                    if current_platform.is_xpu():
                        if q_scale_slice is not None:
                            raise RuntimeError(
                                "XPU fp8_mqa_logits does not support FP4 Q"
                            )
                        logits = torch.ops.vllm.xpu_fp8_mqa_logits(
                            q_slice_cast[rows],
                            k_quant_cast,
                            k_scale_cast,
                            prefill_weights[tokens],
                            cu_seqlen_ks[rows],
                            cu_seqlen_ke[rows],
                        )
                        row_starts = cu_seqlen_ks[rows]
                        row_ends = cu_seqlen_ke[rows]
                    elif not use_deep_gemm:
                        # SM8x Triton fallback; logits columns are absolute
                        # positions in the gathered K, as on XPU.
                        row_starts = cu_seqlen_ks[rows]
                        row_ends = cu_seqlen_ke[rows]
                        if dcp_world_size <= 1 and use_candidate_logits(
                            candidate_blocks,
                            candidate_write,
                            candidate_block_size,
                            k_quant_cast.shape[0],
                        ):
                            # V4.1 candidate consumer: score only the blocks
                            # layer 20 published instead of masking full rows;
                            # writes topk_indices itself.
                            assert candidate_blocks is not None
                            candidate_topk_prefill(
                                q_slice_cast[rows],
                                (k_quant_cast, k_scale_cast),
                                prefill_weights[tokens],
                                row_starts,
                                row_ends,
                                candidate_blocks[tokens],
                                candidate_block_size,
                                topk_indices[rows],
                                topk_tokens,
                            )
                            logits = q_slice_cast.new_empty(
                                (0, 0), dtype=torch.float32
                            )
                        else:
                            logits = fp8_mqa_logits_triton(
                                q_slice_cast[rows],
                                (k_quant_cast, k_scale_cast),
                                prefill_weights[tokens],
                                row_starts,
                                row_ends,
                                clean_logits=False,
                            )
                    else:
                        q_scale_rows, chunk_weights = mqa_logits_mx_inputs(
                            q_slice_cast[rows],
                            q_scale_slice[rows] if q_scale_slice is not None else None,
                            prefill_weights[tokens],
                            logits_dtype,
                        )
                        row_ends = cu_seqlen_ke[rows] - cu_seqlen_ks[rows]
                        logits = fp8_fp4_mqa_logits(
                            (q_slice_cast[rows], q_scale_rows),
                            (k_quant_cast, k_scale_cast),
                            chunk_weights,
                            cu_seqlen_ks[rows],
                            cu_seqlen_ke[rows],
                            chunk.max_seqlen_k,
                            logits_dtype=logits_dtype,
                        )
                        # DeepSelect ranks the bf16 logits in place of their exact
                        # fp32 copy; fp32 logits keep the per-row top-k.
                        use_deep_select = (
                            topk_backend == "deep_select"
                            and logits.dtype == torch.bfloat16
                            and dcp_world_size == 1
                            and is_deep_select_supported(logits, topk_tokens)
                        )
                        if not use_deep_select:
                            logits = as_fp32_logits(logits, row_ends)
                    num_rows = logits.shape[0]
                    if num_rows == 0:
                        # The candidate path above already wrote topk_indices.
                        continue
                    if candidate_blocks is not None:
                        # Two-level selection (v4.1): the candidate source
                        # publishes its top blocks; later indexers mask their
                        # scores to them. Both before the row top-k.
                        chunk_candidates = candidate_blocks[tokens]
                        if candidate_write:
                            _select_candidate_blocks(
                                logits,
                                row_starts,
                                row_ends,
                                chunk_candidates.shape[1],
                                candidate_block_size,
                                chunk_candidates,
                            )
                        else:
                            _apply_candidate_mask(
                                logits,
                                row_starts,
                                row_ends,
                                chunk_candidates,
                                candidate_block_size,
                            )
                    if use_deep_select:
                        deep_select_topk(
                            logits,
                            topk_tokens,
                            end=row_ends,
                            output_idx=topk_indices[rows],
                        )
                    elif _prefill_topk_needs_torch_fallback() or _g12b.applies(
                        logits.shape[1], topk_tokens
                    ):
                        _top_k_per_row_prefill_torch(
                            logits,
                            torch.zeros_like(row_ends)
                            if row_starts is None
                            else row_starts,
                            row_ends,
                            topk_indices[rows],
                            topk_tokens,
                            # dsv41 G12b: L20's candidates, written just above
                            # (locals of this row block).
                            candidates=chunk_candidates
                            if candidate_blocks is not None and candidate_write
                            else None,
                            candidate_block_size=candidate_block_size,
                        )
                    else:
                        ops.top_k_per_row_prefill(
                            logits,
                            torch.zeros_like(row_ends)
                            if row_starts is None
                            else row_starts,
                            row_ends,
                            topk_indices[rows],
                            num_rows,
                            logits.stride(0),
                            logits.stride(1),
                            topk_tokens,
                        )
                    if dcp_world_size == 1:
                        # Release this sub-chunk's logits before the next iteration
                        # allocates so the caching allocator reuses the same block.
                        logits = q_slice_cast.new_empty((0, 0), dtype=torch.float32)

            if deinterleave_idx is None:
                # Under the PCP path the top-k already ran over the whole
                # context.
                _merge_dcp_topk_global(
                    logits,
                    topk_indices,
                    topk_tokens,
                    dcp_rank,
                    dcp_world_size,
                    cp_kv_cache_interleave_size,
                    row_starts=row_starts,
                    logits_dtype=logits_dtype,
                    num_positions=max_model_len,
                )
            # Free this chunk's logits before the next chunk allocates its own.
            del logits

    if has_decode:
        decode_metadata = attn_metadata_narrowed.decode
        assert decode_metadata is not None
        kv_cache = kv_cache_as_quant_view(kv_cache, head_dim, use_fp4_cache)
        decode_lens = decode_metadata.decode_lens
        # requires_padding can be computed False for ragged warmup/mixed
        # batches (seen on SM120 TP=2: 8 tokens over 6 seqs -> uniform
        # reshape below would crash). The token-count/batch-size divisibility
        # check is a necessary-but-not-sufficient proxy for "uniform batch"
        # (e.g. decode_lens=[1, 2, 3] divides evenly by 3 but isn't uniform);
        # it catches the specific case seen in practice without requiring a
        # device sync to inspect decode_lens directly, which would break
        # CUDA-graph-capture safety on this path. Shared by both the pack
        # branch below and the matching unpack branch further down — they
        # must agree on which path was taken.
        needs_padded_path = decode_metadata.requires_padding or (
            num_decode_tokens % decode_lens.shape[0] != 0
        )
        if num_decode_tokens == 0:
            padded_q_quant_decode_tokens = q_quant[:1].reshape(1, 1, *q_quant.shape[1:])
            padded_q_scale = (
                q_scale[:1].reshape(1, 1, *q_scale.shape[1:])
                if q_scale is not None
                else None
            )
        elif needs_padded_path:
            # pad in edge case where we have short chunked prefill length <
            # decode_threshold since we unstrictly split
            # prefill and decode by decode_threshold
            # (currently set to 1 + speculative tokens).
            # FP8 Q is float8_e4m3fn (pack_seq_triton's fp32 pad path is OK —
            # downstream context_lens masks stale slots). MXFP4 Q is two
            # uint8 tensors (values + ue8m0 scales) — use the dedicated uint8
            # packer with pad_byte=0 so padded slots dequantize to 0 and
            # can't produce NaN/Inf in the logits kernel.
            if q_scale is not None:
                padded_q_quant_decode_tokens = pack_seq_triton(
                    q_quant[:num_decode_tokens], decode_lens, pad_value=0
                )
                padded_q_scale = pack_seq_triton(
                    q_scale[:num_decode_tokens], decode_lens, pad_value=0
                )
            else:
                padded_q_quant_decode_tokens = pack_seq_triton(
                    q_quant[:num_decode_tokens], decode_lens
                )
                padded_q_scale = None
        else:
            padded_q_quant_decode_tokens = q_quant[:num_decode_tokens].reshape(
                decode_lens.shape[0], -1, *q_quant.shape[1:]
            )
            if q_scale is not None:
                padded_q_scale = q_scale[:num_decode_tokens].reshape(
                    decode_lens.shape[0], -1, *q_scale.shape[1:]
                )
            else:
                padded_q_scale = None
        # TODO: move and optimize below logic with triton kernels
        batch_size = padded_q_quant_decode_tokens.shape[0]
        next_n = padded_q_quant_decode_tokens.shape[1]
        num_padded_tokens = batch_size * next_n
        seq_lens = decode_metadata.seq_lens[:batch_size]
        # seq_lens is always 2D: (B, next_n) for native spec decode, (B, 1)
        # otherwise. deep_gemm fp8_fp4_paged_mqa_logits requires 2D context_lens;
        # the downstream topk kernels accept both 1D and 2D.
        padded_q_quant_cast = (
            padded_q_quant_decode_tokens.view(torch.int8)
            if use_fp4_cache
            else padded_q_quant_decode_tokens
        )
        if chunk_decode:
            assert decode_metadata.indices is not None
            assert decode_metadata.global_seq_lens is None
            assert not needs_padded_path
            ranges = _decode_chunk_ranges(
                num_padded_tokens,
                max_model_len,
                decode_budget,
                logits_dtype.itemsize,
            )
            if ranges:
                padded_q_scale, decode_weights = mqa_logits_mx_inputs(
                    padded_q_quant_cast,
                    padded_q_scale,
                    weights[:num_padded_tokens],
                    logits_dtype,
                )
                for start, end in ranges:
                    _varlen_decode_rows(
                        padded_q_quant_cast,
                        padded_q_scale,
                        decode_weights,
                        kv_cache,
                        decode_metadata,
                        max_model_len,
                        attn_metadata_narrowed.max_seq_len,
                        topk_backend,
                        topk_tokens,
                        topk_indices_buffer,
                        candidate_blocks,
                        candidate_block_size,
                        candidate_write,
                        logits_dtype,
                        start,
                        end,
                    )
                return topk_indices_buffer
        fused_cand_scores: torch.Tensor | None = None
        if current_platform.is_xpu():
            if padded_q_scale is not None:
                raise RuntimeError("XPU fp8_paged_mqa_logits does not support FP4 Q")
            seq_lens_xpu = (
                seq_lens[:, -1].contiguous() if seq_lens.ndim == 2 else seq_lens
            )
            logits = torch.ops.vllm.xpu_fp8_paged_mqa_logits(
                padded_q_quant_cast,
                kv_cache,
                weights[:num_padded_tokens],
                seq_lens_xpu,
                decode_metadata.block_table,
                decode_metadata.schedule_metadata,
                max_model_len,
            )
        elif not use_deep_gemm:
            # SM8x Triton fallback. The candidate consumer scores straight from
            # the paged cache below; the others size the logits to the active
            # batch in the same compressed coordinates as seq_lens.
            if use_candidate_logits(
                candidate_blocks,
                candidate_write,
                candidate_block_size,
                decode_metadata.max_seq_len,
            ):
                logits = None
            else:
                _neon_gn = (  # dsv41 neon-idx-dec
                    decode_metadata.write_max_decode_len
                    if (
                        decode_metadata.decode_is_uniform
                        and decode_metadata.write_max_decode_len > 1
                        and not decode_metadata.requires_padding
                        and attn_metadata_narrowed.num_decodes
                        * decode_metadata.write_max_decode_len
                        == num_decode_tokens
                    )
                    else 1
                )
                want_fused_cand = (
                    candidate_blocks is not None
                    and candidate_write
                    and candidate_block_size > 0
                )
                if want_fused_cand:
                    logits, fused_cand_scores = fp8_paged_mqa_logits_triton(
                        padded_q_quant_cast,
                        kv_cache,
                        weights[:num_padded_tokens],
                        seq_lens,
                        decode_metadata.block_table,
                        max_model_len=decode_metadata.max_seq_len,
                        clean_logits=False,
                        neon_group_n=_neon_gn,  # dsv41 neon-idx-dec
                        cand_block_size=candidate_block_size,
                        return_cand_scores=True,
                    )
                else:
                    logits = fp8_paged_mqa_logits_triton(
                        padded_q_quant_cast,
                        kv_cache,
                        weights[:num_padded_tokens],
                        seq_lens,
                        decode_metadata.block_table,
                        max_model_len=decode_metadata.max_seq_len,
                        clean_logits=False,
                        neon_group_n=_neon_gn,  # dsv41 neon-idx-dec
                    )
        else:
            padded_q_scale, decode_weights = mqa_logits_mx_inputs(
                padded_q_quant_cast,
                padded_q_scale,
                weights[:num_padded_tokens],
                logits_dtype,
            )
            logits = fp8_fp4_paged_mqa_logits(
                (padded_q_quant_cast, padded_q_scale),
                kv_cache,
                decode_weights,
                seq_lens,
                decode_metadata.block_table,
                decode_metadata.schedule_metadata,
                max_model_len=max_model_len,
                logits_dtype=logits_dtype,
                indices=decode_metadata.indices,
            )
            # Keeping bf16 halves top-k/candidate reads. SM100 decode is varlen:
            # one context length per row.
            if dcp_world_size != 1 or not get_indexer_topk(
                topk_backend
            ).takes_bf16_logits(logits, topk_tokens, logits.shape[0]):
                logits = as_fp32_logits(logits, seq_lens.view(-1))
        num_rows = 0 if logits is None else logits.shape[0]
        if logits is not None and candidate_blocks is not None:
            # Two-level selection (v4.1) on the decode logits; columns are
            # request-local compressed positions. seq_lens is (B, next_n)
            # for native spec decode (per-row effective lens) and (B, 1)
            # otherwise.
            vis = seq_lens.reshape(-1)
            row_repeat = next_n if vis.numel() != num_rows else 1
            vis = vis[:num_rows]
            decode_candidates = candidate_blocks[:num_rows]
            if candidate_write:
                if fused_cand_scores is not None:
                    _select_candidate_blocks_from_scores(
                        fused_cand_scores,
                        decode_candidates.shape[1],
                        decode_candidates,
                    )
                else:
                    _select_candidate_blocks(
                        logits,
                        None,
                        vis,
                        decode_candidates.shape[1],
                        candidate_block_size,
                        decode_candidates,
                        row_repeat,
                        score_dtype=(
                            torch.float32
                            if topk_backend in ("auto", "cooperative", "persistent")
                            else None
                        ),
                    )
            else:
                _apply_candidate_mask(
                    logits,
                    None,
                    vis,
                    decode_candidates,
                    candidate_block_size,
                    row_repeat,
                )
        topk_indices = topk_indices_buffer[:num_padded_tokens, :topk_tokens]

        if logits is None:
            assert candidate_blocks is not None
            candidate_topk_decode(
                padded_q_quant_cast,
                kv_cache,
                weights[:num_padded_tokens],
                seq_lens,
                decode_metadata.block_table,
                candidate_blocks[:num_padded_tokens],
                candidate_block_size,
                topk_indices,
                topk_tokens,
            )
        elif (
            not use_deep_gemm
            and dcp_world_size == 1
            and candidate_blocks is not None
            and candidate_write
            and decode_metadata.max_seq_len
            > candidate_blocks.shape[1] * candidate_block_size
        ):
            # L20 exact top-512 over its 2048 max-pooled candidate blocks
            # (16K cols vs 128K-1M), avoiding a second full sweep of logits.
            topk_from_full_logits_via_candidates(
                logits,
                candidate_blocks[:num_rows],
                seq_lens,
                next_n,
                candidate_block_size,
                topk_indices,
                topk_tokens,
            )
        else:
            # The backend comes from the layer (config is only readable at
            # model construction); dispatchers are cached per backend. The
            # SM8x Triton logits are sized in compressed coordinates.
            get_indexer_topk(topk_backend)(
                logits,
                seq_lens,
                next_n,
                topk_indices,
                topk_tokens,
                decode_metadata.max_seq_len
                if not use_deep_gemm
                else attn_metadata_narrowed.max_seq_len,
            )

        if decode_metadata.global_seq_lens is not None:
            _merge_dcp_topk_global(
                logits,
                topk_indices,
                topk_tokens,
                dcp_rank,
                dcp_world_size,
                cp_kv_cache_interleave_size,
                logits_dtype=logits_dtype,
                num_positions=max_model_len,
            )

        if needs_padded_path:
            # if padded, we need to unpack
            # the topk indices removing padded tokens
            topk_indices = unpack_seq_triton(
                topk_indices.reshape(batch_size, -1, topk_indices.shape[-1]),
                decode_lens,
            )
            topk_indices_buffer[: topk_indices.shape[0], : topk_indices.shape[-1]] = (
                topk_indices
            )

    return topk_indices_buffer


def sparse_attn_indexer_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
    skip_k_cache_insert: bool,
    use_pcp: bool,
    pcp_shard_decode_requests: bool,
    dense_mha_metadata_layer_name: LayerNameType,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = False,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    topk_backend: str = "auto",
    logits_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return topk_indices_buffer


direct_register_custom_op(
    op_name="sparse_attn_indexer",
    op_func=sparse_attn_indexer,
    mutates_args=["topk_indices_buffer", "candidate_blocks"],
    fake_impl=sparse_attn_indexer_fake,
    dispatch_key=current_platform.dispatch_key,
)


@CustomOp.register("sparse_attn_indexer")
class SparseAttnIndexer(CustomOp):
    """Sparse Attention Indexer Custom Op Layer. This layer is extracted as a
    separate custom op since it involves heavy custom kernels like `mqa_logits`,
    `paged_mqa_logits` and `top_k_per_row`, etc. Those kernels maybe requires
    specific memory layout or implementation for different hardware backends to
    achieve optimal performance.

    For now, the default native path will use CUDA backend path. Other platform
    may requires add the corresponding Custom Op name `sparse_attn_indexer` to
    `custom_ops` in `CompilationConfig` to enable the platform specific path.
    """

    def __init__(
        self,
        k_cache,
        quant_block_size: int,
        scale_fmt: str,
        topk_tokens: int,
        head_dim: int,
        max_model_len: int,
        max_total_seq_len: int,
        topk_indices_buffer: torch.Tensor,
        skip_k_cache_insert: bool = False,
        use_fp4_cache: bool = False,
        compress_ratio: int = 1,
        candidate_blocks: torch.Tensor | None = None,
        candidate_block_size: int = 0,
        candidate_write: bool = False,
        num_heads: int | None = None,
    ):
        super().__init__()
        self.k_cache = k_cache
        self.quant_block_size = quant_block_size
        self.scale_fmt = scale_fmt
        self.topk_tokens = topk_tokens
        self.head_dim = head_dim
        self.num_heads = num_heads  # dsv41 KVX: S1 scratch sizing
        self.max_model_len = max_model_len
        self.max_total_seq_len = max_total_seq_len
        self.topk_indices_buffer = topk_indices_buffer
        self.skip_k_cache_insert = skip_k_cache_insert
        self.use_fp4_cache = use_fp4_cache
        self.compress_ratio = compress_ratio
        # v4.1 two-level selection: the candidate source indexer writes the
        # top candidate blocks here; later indexers mask their scores with it.
        self.candidate_blocks = candidate_blocks
        self.candidate_block_size = candidate_block_size
        self.candidate_write = candidate_write
        self.dense_mha_metadata_layer_name = ""
        # DCP scalars are constant for the run; resolve them here (config is set
        # during model construction) and pass them into the custom op, rather
        # than threading them through per-step metadata.
        vllm_config = get_current_vllm_config()
        parallel_config = vllm_config.parallel_config
        self.topk_backend = vllm_config.kernel_config.sparse_indexer_topk_backend
        self.logits_dtype = STR_DTYPE_TO_TORCH_DTYPE[
            vllm_config.attention_config.resolve_indexer_logits_dtype("float32")
        ]
        self._parallel_config = parallel_config
        self.dcp_world_size = parallel_config.decode_context_parallel_size
        self.dcp_rank = get_dcp_group().rank_in_group if self.dcp_world_size > 1 else 0
        self.use_pcp = parallel_config.prefill_context_parallel_size > 1
        self.pcp_shard_decode_requests = parallel_config.pcp_shard_decode_requests
        if (
            current_platform.is_cuda()
            and not has_deep_gemm()
            and current_platform.has_device_capability(90)
        ):
            raise RuntimeError(
                "Sparse Attention Indexer CUDA op requires DeepGEMM support in "
                "the current vLLM environment."
            )
        if (
            current_platform.is_cuda()
            and not current_platform.has_device_capability(90)
            and not use_fp4_cache
        ):
            logger.warning_once(
                "DeepGEMM is not supported on this platform; using the Triton "
                "fallback for the sparse attention indexer."
            )
            if num_heads is not None:
                self._warmup_triton_indexer(num_heads, topk_indices_buffer.device)

        if vllm_config.kernel_config.enable_jit_warmup:
            from vllm.v1.attention.ops.common import (
                _PACK_SEQ_TRITON_KERNEL,
                _UNPACK_SEQ_TRITON_KERNEL,
            )

            pack_dtype = torch.uint8 if use_fp4_cache else current_platform.fp8_dtype()
            _PACK_SEQ_TRITON_KERNEL.register_warmup(
                dtype=pack_dtype,
                pad_value=0 if use_fp4_cache else -float("inf"),
            )
            _UNPACK_SEQ_TRITON_KERNEL.register_warmup()

            if self.dcp_world_size > 1 and current_platform.is_cuda() and has_cutedsl():
                from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (  # noqa: E501
                    _PACK_DCP_TOPK_CANDIDATES_KERNEL,
                    _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL,
                )

                _PACK_DCP_TOPK_CANDIDATES_KERNEL.register_warmup()
                _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL.register_warmup()

    def _warmup_triton_indexer(self, num_heads: int, device: torch.device) -> None:
        """Prime the autotune caches and the e4m3 decode LUT at construction:
        memory profiling captures CUDA graphs before any warmup hook runs, and
        the autotuner's synchronizing benchmark is illegal under capture."""
        from vllm.v1.attention.ops.mqa_logits_triton import (
            warmup_fp8_mqa_logits_triton,
            warmup_fp8_paged_mqa_logits_triton,
        )

        warmup_fp8_mqa_logits_triton(num_heads, self.head_dim, device)
        # 64/256 are the indexer kernel block sizes; the cache block size
        # covers the configured value.
        block_sizes = sorted(
            {64, 256, get_current_vllm_config().cache_config.block_size}
        )
        for kernel_block_size in block_sizes:
            warmup_fp8_paged_mqa_logits_triton(
                num_heads, self.head_dim, kernel_block_size, device
            )
        if self.candidate_blocks is not None and not self.candidate_write:
            from vllm.v1.attention.ops.mqa_logits_candidates_triton import (
                warmup_candidate_logits_triton,
            )

            warmup_candidate_logits_triton(
                num_heads,
                self.head_dim,
                self.candidate_block_size,
                block_sizes,
                device,
            )

    def forward_native(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        if current_platform.is_cuda() or current_platform.is_xpu():
            return self.forward_cuda(hidden_states, q_quant, k, weights)
        elif current_platform.is_rocm():
            if self.use_pcp and self.dcp_world_size > 1:
                raise NotImplementedError(
                    "The ROCm sparse-indexer path does not support PCP+DCP."
                )
            return self.forward_hip(hidden_states, q_quant, k, weights)
        elif current_platform.is_cpu():
            return self.forward_cpu(hidden_states, q_quant, k, weights)
        else:
            raise NotImplementedError(
                "SparseAttnIndexer native forward is only implemented for "
                "CUDA, ROCm, XPU and CPU platforms."
            )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        # FP8 path: single tensor (per-token scale is folded into `weights`).
        # FP4 path: (values, scales) tuple with scales required by the kernel.
        if isinstance(q_quant, tuple):
            q_values, q_scale = q_quant
        else:
            q_values, q_scale = q_quant, None
        return torch.ops.vllm.sparse_attn_indexer(
            hidden_states,
            _encode_layer_name(self.k_cache.prefix),
            self.k_cache.kv_cache,
            q_values,
            q_scale,
            k,
            weights,
            self.quant_block_size,
            self.scale_fmt,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
            self.skip_k_cache_insert,
            self.use_pcp,
            self.pcp_shard_decode_requests,
            _encode_layer_name(self.dense_mha_metadata_layer_name),
            self.use_fp4_cache,
            self.dcp_rank,
            self.dcp_world_size,
            self._parallel_config.cp_kv_cache_interleave_size,
            False,
            candidate_blocks=self.candidate_blocks,
            candidate_block_size=self.candidate_block_size,
            candidate_write=self.candidate_write,
            topk_backend=self.topk_backend,
            logits_dtype=self.logits_dtype,
        )

    def forward_xpu(
        self,
        hidden_states: torch.Tensor,
        q_fp8: torch.Tensor,
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        return self.forward_cuda(hidden_states, q_fp8, k, weights)

    def forward_hip(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        assert not self.use_fp4_cache, "AMD platform doesn't support fp4 cache yet"
        assert isinstance(q_quant, torch.Tensor), (
            "AMD sparse_attn_indexer expects a single FP8 q_quant tensor"
        )
        from vllm.platforms.rocm import on_gfx950

        if (
            rocm_aiter_ops.is_enabled()
            or rocm_aiter_ops.is_rdna_aiter_enabled()
            # The so-called AITER sparse indexer op has a native gfx950 path:
            # its cache insert, MQA logits, and top-k fallbacks are implemented
            # by local Triton/C++ kernels and do not require the aiter package.
            or on_gfx950()
        ):
            return torch.ops.vllm.rocm_aiter_sparse_attn_indexer(
                hidden_states,
                _encode_layer_name(self.k_cache.prefix),
                self.k_cache.kv_cache,
                q_quant,
                k,
                weights,
                self.quant_block_size,
                self.scale_fmt,
                self.topk_tokens,
                self.head_dim,
                self.max_model_len,
                self.max_total_seq_len,
                self.topk_indices_buffer,
                skip_k_cache_insert=self.skip_k_cache_insert,
                compress_ratio=self.compress_ratio,
                candidate_blocks=self.candidate_blocks,
                candidate_block_size=self.candidate_block_size,
                candidate_write=self.candidate_write,
            )
        raise RuntimeError(
            "Sparse attention indexer ROCm path requires AITER or a supported "
            "native architecture (gfx950)."
        )

    def forward_cpu(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        """CPU sparse attention indexer: cache write stays eager Python glue
        (own K-cache layout, not shared with the main attention cache
        write). PREFILL and DECODE both call the ported
        ``fp8_paged_mqa_logits_cpu``/``topk_transform_512_cpu`` kernels,
        which read the paged K-cache directly via ``page_table`` -- no
        eager gather step, no per-request Python loop.

        ``prefill_metadata.chunks`` always has exactly one entry here:
        ``DeepseekV4CPUIndexerMetadataBuilder`` overrides the base chunk
        split to always return the whole step's prefill batch as one
        chunk, since the base chunking only bounds CUDA/XPU's dense M*N
        logits tensor and flat K-gather workspace, neither of which this
        paged kernel allocates.
        """
        assert not self.use_fp4_cache, (
            "CPU sparse indexer doesn't support fp4 cache yet"
        )
        assert isinstance(q_quant, torch.Tensor), (
            "CPU sparse_attn_indexer expects a single FP8 q_quant tensor"
        )
        assert self.dcp_world_size <= 1 and not self.use_pcp, (
            "CPU sparse indexer doesn't support decode/prefill context parallelism yet."
        )

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        attn_metadata_narrowed: DeepseekV32IndexerMetadata | None = None
        if isinstance(attn_metadata, dict):
            metadata = attn_metadata[self.k_cache.prefix]
            assert isinstance(metadata, DeepseekV32IndexerMetadata)
            attn_metadata_narrowed = metadata
        if attn_metadata_narrowed is None:
            # Profiling/dummy run: no real metadata to act on.
            return self.topk_indices_buffer

        kv_cache = self.k_cache.kv_cache
        topk_tokens = self.topk_tokens
        topk_indices_buffer = self.topk_indices_buffer
        slot_mapping = attn_metadata_narrowed.slot_mapping
        has_decode = attn_metadata_narrowed.num_decodes > 0
        has_prefill = attn_metadata_narrowed.num_prefills > 0
        num_decode_tokens = attn_metadata_narrowed.num_decode_tokens

        num_tokens = slot_mapping.shape[0]
        if k is not None:
            k = k[:num_tokens]

        if not self.skip_k_cache_insert:
            # Only reachable via DeepseekV32Attention with
            # prefill_context_parallel_size > 1 on CPU -- set_k_cpu/set_s_cpu
            # (the kernels this used to call) have been removed as unused/
            # untested (csrc/cpu/sgl-kernels/store_cache.cpp).
            raise NotImplementedError(
                "SparseAttnIndexer.forward_cpu: skip_k_cache_insert=False "
                "(prefill context parallel on CPU) is not supported."
            )

        topk_indices_buffer[: hidden_states.shape[0]] = -1

        if has_prefill:
            assert topk_tokens == 512, (
                "topk_transform_512_cpu only supports index_topk == 512."
            )
            prefill_metadata = attn_metadata_narrowed.prefill
            assert prefill_metadata is not None
            assert len(prefill_metadata.chunks) == 1, (
                "forward_cpu expects the prefill metadata builder to always "
                "produce a single chunk -- see "
                "DeepseekV4CPUIndexerMetadataBuilder._split_indexer_prefill_chunks."
            )
            chunk = prefill_metadata.chunks[0]
            # kv_cache is a per-layer view into vLLM's shared multi-layer
            # cache allocation, so its block stride generally exceeds
            # block_size * page_width; fp8_paged_mqa_logits_cpu reads
            # kv_view.stride(0) explicitly, so no copy is needed here.
            kv_view = kv_cache.view(kv_cache.shape[0], -1)
            block_size = kv_cache.shape[1]
            q_slice = q_quant[chunk.token_start : chunk.token_end]
            topk_indices = topk_indices_buffer[
                chunk.token_start : chunk.token_end, :topk_tokens
            ]
            if chunk.local_total_seq_lens == 0:
                topk_indices.fill_(-1)
            else:
                assert chunk.local_cu_seq_lens is not None
                # Each token's own (per-request, DCP-local) causal length.
                local_seq_lens = chunk.cu_seqlen_ke - chunk.cu_seqlen_ks
                # Recover each token's owning request from its row-start
                # tag. Ties (from zero-length requests) are harmless: those
                # tokens have local length 0 and never dereference
                # page_table.
                req_idx = (
                    torch.searchsorted(
                        chunk.local_cu_seq_lens, chunk.cu_seqlen_ks, right=True
                    )
                    - 1
                )
                page_table = chunk.block_table[req_idx]
                # The true max over this chunk's own rows, NOT
                # chunk.max_local_total_seq_lens (that field sums every
                # request's length in the chunk, bounding the old
                # flat-gather buffer this paged path no longer allocates).
                max_seq_len = int(local_seq_lens.max().item())

                logits = cpu_ops.fp8_paged_mqa_logits_cpu(
                    q_slice,
                    kv_view,
                    weights[chunk.token_start : chunk.token_end],
                    local_seq_lens,
                    page_table,
                    block_size,
                    max_seq_len,
                )
                out_page_scratch = torch.empty(
                    (q_slice.shape[0], topk_tokens),
                    dtype=torch.int32,
                    device=kv_cache.device,
                )
                cpu_ops.topk_transform_512_cpu(
                    logits,
                    local_seq_lens,
                    page_table,
                    out_page_scratch,
                    block_size,
                    topk_indices,
                )

        if has_decode:
            decode_metadata = attn_metadata_narrowed.decode
            assert decode_metadata is not None
            assert not decode_metadata.requires_padding, (
                "CPU sparse indexer decode path does not support speculative "
                "decoding (native MTP) yet."
            )
            batch_size = decode_metadata.decode_lens.shape[0]
            if batch_size > 0:
                # No native MTP on CPU (asserted above) => exactly one
                # query token per decode request, so the flat slice below
                # is already the batch-major layout
                # fp8_paged_mqa_logits_cpu wants.
                assert num_decode_tokens == batch_size, (
                    "CPU sparse indexer decode path expects exactly one query "
                    "token per decode request."
                )
                assert topk_tokens == 512, (
                    "topk_transform_512_cpu only supports index_topk == 512."
                )
                seq_lens = decode_metadata.seq_lens
                seq_lens = (
                    seq_lens[:, -1].contiguous() if seq_lens.ndim == 2 else seq_lens
                )
                block_table = decode_metadata.block_table[:batch_size]
                block_size = kv_cache.shape[1]
                kv_view = kv_cache.view(kv_cache.shape[0], -1)

                logits = cpu_ops.fp8_paged_mqa_logits_cpu(
                    q_quant[:num_decode_tokens],
                    kv_view,
                    weights[:num_decode_tokens],
                    seq_lens,
                    block_table,
                    block_size,
                    attn_metadata_narrowed.max_seq_len,
                )

                # out_page_indices is a required kernel output but unused:
                # the indexer's topk output must stay local/compressed-
                # context positions (resolved later by
                # DeepseekV4CPUAttention.forward_mqa via
                # map_local_to_global_slots_cpu).
                out_page_scratch = torch.empty(
                    (batch_size, topk_tokens),
                    dtype=torch.int32,
                    device=kv_cache.device,
                )
                cpu_ops.topk_transform_512_cpu(
                    logits,
                    seq_lens,
                    block_table,
                    out_page_scratch,
                    block_size,
                    topk_indices_buffer[:num_decode_tokens, :topk_tokens],
                )

        return topk_indices_buffer


# ---------------------------------------------------------------- dsv41 R6: SM120 bounded prefill logits & top-k
_SM120_PREFILL_LOGITS_BYTES = 64 * 1024 * 1024
_SM120_LOGITS_ROW_ALIGN = 256
_PREFILL_TOPK_SLICE_BYTES = 16 * 1024 * 1024


def _sm120_prefill_dense_rows(max_seqlen_k: int) -> int:
    """Query rows per SM120 DeepGEMM prefill logits call bounded to 64 MiB.

    Accounts for DeepGEMM's 256-column row stride alignment (1024 B fp32).
    """
    aligned_k = round_up(max(1, int(max_seqlen_k)), _SM120_LOGITS_ROW_ALIGN)
    return max(1, _SM120_PREFILL_LOGITS_BYTES // (4 * aligned_k))


@triton.jit(do_not_specialize=["num_cols", "stride_row", "stride_col"])
def _mask_prefill_logits_inplace_kernel(
    logits_ptr,
    ks_ptr,
    ke_ptr,
    stride_row,
    stride_col,
    num_cols,
    BLOCK_N: tl.constexpr,
):
    """Zero-allocation in-place causal mask: writes -inf to logits[row, col]
    for col < ks[row] or col >= ke[row], skipping interior all-valid tiles."""
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    col0 = col_block * BLOCK_N
    ks = tl.load(ks_ptr + row).to(tl.int64)
    ke = tl.load(ke_ptr + row).to(tl.int64)
    if (col0 >= ks) & (col0 + BLOCK_N <= ke):
        return
    cols = col0 + tl.arange(0, BLOCK_N).to(tl.int64)
    invalid = (cols < num_cols) & ((cols < ks) | (cols >= ke))
    tl.store(
        logits_ptr + row * stride_row + cols * stride_col,
        float("-inf"),
        mask=invalid,
    )


def _top_k_per_row_prefill_torch_tail(
    logits: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    premasked: bool = False,
) -> None:
    """Bitwise-exact replacement for the inline bool-mask + full-matrix topk tail
    in _top_k_per_row_prefill_torch: zero-alloc Triton mask on CUDA and
    <= 16 MiB row-sliced torch.topk so peak scratch never scales with rows*cols."""
    num_rows, num_cols = logits.shape
    if num_rows == 0:
        return
    if num_cols == 0:
        topk_indices[:, :topk_tokens] = -1
        return
    if not premasked:
        if logits.is_cuda:
            _mask_prefill_logits_inplace_kernel[
                (num_rows, triton.cdiv(num_cols, 1024))
            ](
                logits,
                cu_seqlen_ks.contiguous(),
                cu_seqlen_ke.contiguous(),
                logits.stride(0),
                logits.stride(1),
                num_cols,
                BLOCK_N=1024,
                num_warps=4,
            )
        else:
            ks_all = cu_seqlen_ks.to(torch.long)[:, None]
            cols = torch.arange(num_cols, device=logits.device)[None, :]
            valid = (cols >= ks_all) & (cols < cu_seqlen_ke.to(torch.long)[:, None])
            logits.masked_fill_(~valid, float("-inf"))
    k = min(topk_tokens, num_cols)
    pad_sentinel = torch.iinfo(torch.int32).max
    row_step = max(1, _PREFILL_TOPK_SLICE_BYTES // (logits.element_size() * num_cols))
    for r0 in range(0, num_rows, row_step):
        r1 = min(r0 + row_step, num_rows)
        ks = cu_seqlen_ks[r0:r1].to(torch.long)[:, None]
        top_values, top_cols = logits[r0:r1].topk(k, dim=-1)
        relative = (top_cols - ks).to(torch.int32)
        relative = torch.where(
            top_values.isfinite(), relative, relative.new_full((), pad_sentinel)
        )
        relative, _ = relative.sort(dim=-1)
        relative = torch.where(
            relative == pad_sentinel, relative.new_full((), -1), relative
        )
        topk_indices[r0:r1, :k] = relative
    if k < topk_tokens:
        topk_indices[:, k:] = -1
