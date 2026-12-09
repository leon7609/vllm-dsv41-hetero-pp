# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# dsv41 G12a
"""dsv41 G12a: row-parallel dequantise-and-gather of a prefill chunk's compressed-KV region (CMP prefill path).

dsv41 v2: always on (the former switch ``DSV41_G12A_GATHER=1``); ``ROWS`` = 32 rows per program (was
``DSV41_G12A_ROWS``, unset in production).

The host-side DSV41_G12A_CHECK diagnostic was removed; kernel lines are fixed.

What it replaces.  ``DeepseekV41ROCMAiterMLAAttention._forward_prefill`` (amd/rocm.py; the class every CMP rank runs)
gathers, per prefill chunk (one request) and per compressed layer, the request's WHOLE compressed region --
``seq_len // compress_ratio`` rows of 448 fp8 B + 8 UE8M0 scale B + 128 bf16 B in the paged cache -> 1024 bf16 B in
the workspace -- with ``dequantize_and_gather_k_cache`` (cache_utils.py): grid ``(num_reqs, 128)``, each program
walking rows ``worker_id, worker_id + 128, ...`` serially, one block-table load then the row's loads and stores per
iteration.  128 programs on 70 SMs with a dependent chain per iteration: the v2 module account grows a_sparse_attn by 6.8 ms per layer per chunk on the ratio-2 rank and
13.6-13.9 ms on the ratio-1 ranks from p32k to p1m -- 13.3 ns per row, 120 GB/s, 8 % of the CMP's 1.49 TB/s [E] --
and nothing else in that span scales with the region (T4 reads 640 rows per query at any context).

What this does.  The same rows and the same arithmetic per element, a different launch geometry: grid
``(cdiv(max_rows, ROWS), num_reqs)`` -- the row tile on axis 0 (limit 2^31 - 1; axis 1 is capped at 65535, which
ROWS=8 at 1M rows would exceed) -- each program dequantising a [ROWS, 64] fp8 tile per quant block and copying the
[ROWS, 64] bf16 tail, rows masked by the request's device ``seq_len``.  Per element:
``_decode_fp8_f32(byte, False) * exp2(scale_byte.to(f32) - 127.0)`` -> bf16 (RNE) -- the base kernel's expressions
verbatim -- and the tail is a byte copy (the two bytes assembled in uint32, truncated to uint16, bitcast to bf16: no
reliance on Triton's integer promotion of ``uint16 << int``), so the workspace bytes are identical and the attention output is bitwise
the incumbent's (kernel microbenchmark checks both).  The grid is sized from ``prefill_seq_lens_cpu`` (exact
for prefill rows: backend.py CommonAttentionMetadata.seq_lens_cpu_upper_bound; the FlashMLA path's chunk plan sizes
its regions from the same tensor, sparse_swa.py get_prefill_chunk_plan); the kernel's row mask reads the device
``seq_lens``, as the incumbent does.  Expected [E]: 1600 B per row at ~1 TB/s = 1.6 ns per row, the per-layer gather
13.9 -> 1.7 ms at 1M (ratio 1) and 3.5 -> 0.4 ms at 256K; per 2048-token chunk PP2 (7 layers) saves ~86 ms at 1M
(18-22 % of the chunk) and ~22 ms at 256K (8-9 %); PP1 (8 layers, ratio 2) ~49 / ~12 ms.

Fallbacks: ``prefill_seq_lens_cpu`` missing -> the incumbent for that call (warning once); an exception from the new
kernel (JIT compile, launch configuration) disables it for the rest of the process and the incumbent runs the call
and every later one (traceback logged, so a window arm with a fallback shows it and is not adopted).
Evidence lines (grep ``dsv41 G12a``): call counts at 1, 4, 16, 64, ... calls.
"""
import torch

# dsv41 v2: preserve the kernel start line after dropping the diagnostic import.
from vllm.logger import init_logger
from vllm.models.deepseek_v41.common.ops.cache_utils import dequantize_and_gather_k_cache
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.fp8_sm80 import _decode_fp8_f32

logger = init_logger(__name__)

ROWS = 32  # dsv41 v2: rows per program (was DSV41_G12A_ROWS, default 32)
GRID_Y_MAX = 65535  # CUDA gridDim.y; the row tile sits on axis 0 so only num_reqs is bound by it
# The fp8_ds_mla token of the compressed cache (cache_utils.py quantize_and_insert_k_cache / dequantize launcher):
# 448 fp8 B as 7 quant blocks of 64 with one UE8M0 scale byte each, then 64 bf16 (128 B); the 8 scale bytes of every
# token sit after the block's token data.
FP8_DIM, BF16_DIM, SCALE_DIM, QUANT_BLOCK, N_QUANT_BLOCKS = 448, 64, 8, 64, 7
TOKEN_DATA_SIZE = FP8_DIM + BF16_DIM * 2  # 576


@triton.jit
def _dsv41_g12a_gather_rows_kernel(
    out_ptr,
    out_stride0,
    out_stride1,
    k_cache_ptr,
    seq_lens_ptr,
    block_table_ptr,
    max_blocks_per_seq: tl.constexpr,
    fp8_dim: tl.constexpr,  # 448
    bf16_dim: tl.constexpr,  # 64
    scale_dim: tl.constexpr,  # 8
    quant_block: tl.constexpr,  # 64
    cache_block_size: tl.constexpr,  # paged cache block size in compressed rows (128 // ratio)
    token_data_size: tl.constexpr,  # 576
    block_stride: tl.constexpr,  # bytes per cache block (padded)
    n_quant_blocks: tl.constexpr,  # 7
    use_fnuz: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Program (t, b): rows [t * ROWS, (t + 1) * ROWS) of request b's compressed region, those < seq_lens[b]."""
    batch_idx = tl.program_id(1)
    seq_len = tl.load(seq_lens_ptr + batch_idx)
    pos = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_ok = pos < seq_len

    block_in_seq = pos // cache_block_size
    pos_in_block = pos % cache_block_size
    block_table_row_ptr = block_table_ptr + batch_idx * max_blocks_per_seq
    physical_block_idx = tl.load(block_table_row_ptr + block_in_seq, mask=row_ok, other=0)  # int32
    # int64: physical_block_idx * block_stride exceeds 2^31 with many cache blocks (cache_utils.py).
    cache_block_ptr = k_cache_ptr + physical_block_idx.to(tl.int64) * block_stride
    token_data_ptr = cache_block_ptr + pos_in_block * token_data_size
    token_scale_ptr = cache_block_ptr + cache_block_size * token_data_size + pos_in_block * scale_dim
    output_row_ptr = out_ptr + batch_idx.to(tl.int64) * out_stride0 + pos.to(tl.int64) * out_stride1

    # ========== Dequantize FP8 portion using UE8M0 (cache_utils._dequantize_and_gather_k_kernel, per element) ====
    for qblock_idx in tl.static_range(n_quant_blocks):
        qblock_start = qblock_idx * quant_block
        if qblock_start < fp8_dim:
            offsets = qblock_start + tl.arange(0, quant_block)
            mask = row_ok[:, None] & (offsets < fp8_dim)[None, :]
            x_uint8 = tl.load(token_data_ptr[:, None] + offsets[None, :], mask=mask, other=0)
            x_float = _decode_fp8_f32(x_uint8, use_fnuz)
            encoded_scale = tl.load(token_scale_ptr + qblock_idx, mask=row_ok, other=0)
            exponent = encoded_scale.to(tl.float32) - 127.0
            scale = tl.exp2(exponent)
            x_dequant = x_float * scale[:, None]
            tl.store(output_row_ptr[:, None] + offsets[None, :], x_dequant.to(tl.bfloat16), mask=mask)

    # ========== Copy BF16 portion: bytes [448, 576) of the token -> bf16 [448, 512) of the row (bit copy) ========
    bf16_offsets = tl.arange(0, bf16_dim)
    tail_mask = row_ok[:, None] & (bf16_offsets < bf16_dim)[None, :]
    byte_ptr = token_data_ptr[:, None] + fp8_dim + 2 * bf16_offsets[None, :]
    lo = tl.load(byte_ptr, mask=tail_mask, other=0).to(tl.uint32)
    hi = tl.load(byte_ptr + 1, mask=tail_mask, other=0).to(tl.uint32)
    # assembled in uint32, truncated to uint16, then bitcast: `uint16 << int` may promote to int32 in Triton and a
    # 32 -> 16 bit bitcast does not compile (fp8_sm80.py builds its bytes through uint32 for the same reason)
    bf16_vals = (lo | (hi << 8)).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    tl.store(output_row_ptr[:, None] + fp8_dim + bf16_offsets[None, :], bf16_vals, mask=tail_mask)


def dsv41_g12a_gather(
    out: torch.Tensor,  # [num_reqs, M, 512] bf16 workspace; rows [0, seq_lens[b]) of request b are written
    k_cache: torch.Tensor,  # [num_blocks, block_bytes] uint8 paged compressed cache
    seq_lens: torch.Tensor,  # [num_reqs] device: compressed rows per request (seq_len // compress_ratio)
    seq_lens_cpu: torch.Tensor,  # [num_reqs] CPU copy of the same (sizes the grid; the kernel masks on seq_lens)
    block_table: torch.Tensor,  # [num_reqs, max_blocks_per_seq] int32
    block_size: int,  # cache block size in compressed rows
    rows: int = ROWS,
) -> tuple[int, int] | None:
    """-> the grid launched, or None for zero requests."""
    num_reqs = int(seq_lens.shape[0])
    if num_reqs == 0:
        return None
    if num_reqs > GRID_Y_MAX:
        raise RuntimeError("dsv41 1103 G12a: %d requests in one chunk exceed gridDim.y %d" % (num_reqs, GRID_Y_MAX))
    max_rows = int(seq_lens_cpu.max())
    grid = (max(1, triton.cdiv(max_rows, rows)), num_reqs)
    _dsv41_g12a_gather_rows_kernel[grid](
        out,
        out.stride(0),
        out.stride(1),
        k_cache,
        seq_lens,
        block_table,
        max_blocks_per_seq=block_table.shape[-1],
        fp8_dim=FP8_DIM,
        bf16_dim=BF16_DIM,
        scale_dim=SCALE_DIM,
        quant_block=QUANT_BLOCK,
        cache_block_size=block_size,
        token_data_size=TOKEN_DATA_SIZE,
        block_stride=k_cache.stride(0),
        n_quant_blocks=N_QUANT_BLOCKS,
        use_fnuz=False,
        ROWS=rows,
    )
    return grid


def _incumbent(out, k_cache, seq_lens, seq_lens_cpu, block_table, block_size):
    """The base call of rocm.py _forward_prefill (compressed_k_cache is OCP on every platform)."""
    dequantize_and_gather_k_cache(
        out,
        k_cache,
        seq_lens=seq_lens,
        gather_lens=None,
        block_table=block_table,
        block_size=block_size,
        offset=0,
        use_fnuz=False,
        max_gather_len=None if seq_lens_cpu is None else int(seq_lens_cpu.max()),
    )


class G12aGather:
    """The per-process callable rocm.py holds as ``_DSV41_G12A``: new kernel, or the incumbent on a fallback."""

    def __init__(self, rows: int = ROWS):
        self.rows = rows
        self.disabled: str | None = None
        self.calls = 0

    def __call__(self, out, k_cache, seq_lens, seq_lens_cpu, block_table, block_size) -> None:
        if self.disabled is None and seq_lens_cpu is not None:
            try:
                grid = dsv41_g12a_gather(out, k_cache, seq_lens, seq_lens_cpu, block_table, block_size,
                                         rows=self.rows)
                self.calls += 1
                n = self.calls
                if n & (n - 1) == 0 and (n.bit_length() - 1) % 2 == 0:  # 1, 4, 16, 64, ...
                    logger.info("dsv41 1103 G12a: %d calls taken (rows %d, grid %s)", n, self.rows, grid)
                return
            except Exception as exc:  # noqa: BLE001 - compile / launch errors raise before any row is written
                self.disabled = repr(exc)
                logger.error("dsv41 1103 G12a: DISABLED for this process, the incumbent runs from now on (%r)",
                             exc, exc_info=True)
        elif seq_lens_cpu is None:
            logger.warning_once("dsv41 1103 G12a: prefill_seq_lens_cpu missing; the incumbent gathers this call")
        _incumbent(out, k_cache, seq_lens, seq_lens_cpu, block_table, block_size)


def dsv41_g12a_gather_or_none():
    """rocm.py's import-time hook: the process's G12aGather.  dsv41 v2: always one (the switch is folded; the name
    stays so rocm.py is untouched, its ``is None`` branch is no longer taken)."""
    return G12aGather(ROWS)
