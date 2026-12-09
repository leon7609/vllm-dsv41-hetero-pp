# SPDX-License-Identifier: Apache-2.0
"""dsv41 D1: draft-only FP8 (E4M3, per-row scale) copy of the aliased lm_head.

Weight-only FP8 through the generic Marlin W8A16 path; the target lm_head stays bf16.
dsv41 v2: always attached by load_dspark_model (was DSV41_DRAFT_FP8_HEAD=1), at load time, before the KV pool.
"""
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

ATTR = "_dsv41_fp8_head"


def quantize_rows(weight: torch.Tensor, rows_per_step: int = 8192):
    """Per-row FP8 E4M3 quantization. The scale is rounded to the weight dtype FIRST and the
    same rounded scale is used to quantize, so Marlin's dequant (q * scale) has only the E4M3
    rounding error. Bounded fp32 transients: rows_per_step rows at a time."""
    n, k = weight.shape
    fmax = torch.finfo(torch.float8_e4m3fn).max
    tiny = torch.finfo(weight.dtype).tiny
    q = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=weight.device)
    scale = torch.empty((n,), dtype=weight.dtype, device=weight.device)
    for r0 in range(0, n, rows_per_step):
        r1 = min(n, r0 + rows_per_step)
        w = weight[r0:r1].float()
        s = (w.abs().amax(dim=1) / fmax).clamp_min(tiny).to(weight.dtype)
        q[r0:r1] = (w / s.float()[:, None]).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
        scale[r0:r1] = s
        del w
    return q, scale


class _Fp8HeadMethod:
    """quant_method contract used by LogitsProcessor._apply_head."""

    def apply(self, layer, x, bias=None):
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
            apply_fp8_marlin_linear,
        )

        return apply_fp8_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            workspace=None,
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )


class Fp8DraftHead(torch.nn.Module):
    def __init__(self, lm_head):
        super().__init__()
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
            prepare_fp8_layer_for_marlin,
        )

        w = lm_head.weight.data
        n, k = w.shape
        q, s = quantize_rows(w)
        self.output_size_per_partition = n
        self.input_size_per_partition = k
        self.orig_dtype = w.dtype
        self.tp_size = 1
        self.weight = torch.nn.Parameter(q, requires_grad=False)
        self.weight_scale = torch.nn.Parameter(s, requires_grad=False)
        prepare_fp8_layer_for_marlin(self, size_k_first=False)
        self.quant_method = _Fp8HeadMethod()


def attach(draft_model) -> None:
    """Build the FP8 head from the drafter's (aliased) lm_head; store it outside the module
    tree (no state_dict / weight-loading / process_weights traversal sees it)."""
    if ATTR in draft_model.__dict__:
        return
    lm_head = getattr(draft_model, "lm_head", None)
    weight = getattr(lm_head, "weight", None)
    if weight is None or weight.dim() != 2 or weight.dtype not in (torch.bfloat16, torch.float16):
        raise RuntimeError("dsv41 runbook D1: drafter lm_head has no 2-D bf16/fp16 weight")
    if getattr(lm_head, "tp_size", 1) != 1:
        raise RuntimeError("dsv41 runbook D1: TP-sharded lm_head is not supported")
    head_dtype = getattr(getattr(draft_model, "logits_processor", None), "head_dtype", None)
    if head_dtype is not None and head_dtype != weight.dtype:
        raise RuntimeError(
            "dsv41 runbook D1: head_dtype %s != weight dtype %s; the FP8 draft head cannot honour it"
            % (head_dtype, weight.dtype))
    head = Fp8DraftHead(lm_head)
    object.__setattr__(draft_model, ATTR, head)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info(
        "dsv41 runbook D1: draft-only FP8 lm_head %d x %d (%.3f GiB fp8 + scales); target head stays %s",
        head.output_size_per_partition, head.input_size_per_partition,
        head.weight.numel() * head.weight.element_size() / 2**30, weight.dtype)
