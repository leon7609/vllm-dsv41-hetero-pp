# SPDX-License-Identifier: Apache-2.0
"""dsv41 T4: 64-head sparse-MLA prefill on the CMPs (fork Gluon kernel).

Replaces, per prefill chunk, the incumbent ``rocm_sparse_attn_prefill`` call in
models/deepseek_v4_1/amd/rocm.py (dense [T, 640] combined indices -> ragged -> Triton kernel -> copy) with
one launch that reads the dense index rows directly and writes ``out`` in place:

    prefill(q, kv, combined_indices, scale, attn_sink, out) -> bool    (False: caller runs the incumbent)

  q        [T, 64, 512] bf16      kv  [rows, 1, 512] bf16 (the staged bf16 cache rows, V = whole row)
  combined_indices [T, 640] int32 (512 top-k + 128 SWA, -1 holes; rocm.py combine_topk_swa_indices)
  attn_sink fp32 [64] (natural-log units; -inf = no sink)      out [T, 64, 512] bf16

The kernel: sparse_prefill_mla_pp._smla_prefill_kernel (Gluon) with the DSV HAS_SINK epilogue.  dsv41 v2: the only
mode (production ran DSV41_SMLA_PREFILL=gluon); the former "triton" mode (sparse_prefill_mla._sparse_mla_kernel +
_sink_rescale_kernel) is deleted.
Equivalence class: approximate (exp2 domain, P rounded to bf16 at tile-dependent maxima), deterministic.
The gate admits exactly the compiled configuration (W == 640 is a constexpr: never JIT a new width while
serving); any miss returns False and the incumbent runs unchanged.
"""
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

HEADS, DIM, WIDTH, MAX_T = 64, 512, 640, 2312
_I32 = 2**31


def closed(q, kv, idx, attn_sink, out) -> str:
    """Why T4 does not take this call ('' = it does)."""
    if torch.cuda.get_device_capability(q.device) != (8, 0):
        return "not sm_80"
    if q.dim() != 3 or q.shape[1] != HEADS or q.shape[2] != DIM:
        return "q %s (needs [T, %d, %d])" % (tuple(q.shape), HEADS, DIM)
    T = q.shape[0]
    if not 1 <= T <= MAX_T:
        return "%d query rows (needs 1..%d)" % (T, MAX_T)
    if kv.dim() != 3 or kv.shape[1] != 1 or kv.shape[2] != DIM:
        return "kv %s (needs [rows, 1, %d])" % (tuple(kv.shape), DIM)
    if q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        return "dtype q %s kv %s out %s (needs bfloat16)" % (q.dtype, kv.dtype, out.dtype)
    if idx.dtype != torch.int32 or idx.dim() != 2 or idx.shape[0] != T or idx.shape[1] != WIDTH:
        return "indices %s %s (needs int32 [T, %d])" % (idx.dtype, tuple(idx.shape), WIDTH)
    if tuple(out.shape) != (T, HEADS, DIM):
        return "out %s" % (tuple(out.shape),)
    if q.stride(2) != 1 or kv.stride(2) != 1 or idx.stride(1) != 1 or out.stride(2) != 1:
        return "a last dim that is not contiguous"
    if (attn_sink is None or attn_sink.dtype != torch.float32 or attn_sink.numel() != HEADS
            or attn_sink.stride(0) != 1):
        return "attn_sink (needs fp32 [%d])" % HEADS
    if (kv.shape[0] >= _I32 or kv.stride(0) >= _I32
            or T * max(q.stride(0), out.stride(0), idx.stride(0)) >= _I32):
        return "offsets beyond 32 bits"
    return ""


def _run_gluon(q, kv, idx, scale, attn_sink, out):
    from . import sparse_prefill_mla_pp as pp
    pp.sparse_mla_prefill(q, kv, idx.unsqueeze(1), scale, d_v=DIM, out=out, attn_sink=attn_sink)


def prefill(q, kv, combined_indices, scale, attn_sink, out) -> bool:
    why = closed(q, kv, combined_indices, attn_sink, out)
    if why:
        logger.info_once("dsv41 T4 smla_prefill not taken: %s", why, scope="process")
        return False
    _run_gluon(q, kv, combined_indices, scale, attn_sink, out)  # dsv41 v2: the gluon mode only
    return True


def audit_line(device) -> str:
    """Single per-process startup diagnostic line describing the active sparse-MLA prefill kernel."""
    cap = torch.cuda.get_device_capability(device)
    if cap != (8, 0):
        return "dsv41 T4 smla_prefill OFF: not sm_80 %s" % (cap,)
    return "dsv41 T4 smla_prefill active mode=%s W=%d H=%d sink=%s sm_80" % (
        "gluon", WIDTH, HEADS, "epilogue")  # dsv41 v2: the one mode, the line byte for byte as before
