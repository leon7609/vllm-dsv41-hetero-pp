# SPDX-License-Identifier: Apache-2.0
# dsv41 neon-sm120-woa / neon-sm80-woa
"""Contiguous zero-copy Humming W8A16 grouped-BMM kernel for SM8x/SM12x ``wo_a``."""

from __future__ import annotations

import json
from typing import Any

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils import dsv41_hum
from vllm.model_executor.layers.quantization.utils.humming.linear import (
    replace_layer_parameters,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.import_utils import has_humming

from .emulation import EmulationMxfp8LinearKernel
from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig

logger = init_logger(__name__)

# Pre-warmed decode sizes cover every FULL CUDA graph capture size up to STASH_MAX_TOKENS (72).
_WARM_DECODE_M = tuple(range(1, 73))
_MAX_CACHED_M = 2048
# On SM80, Humming W8A16 BMM beats BF16 bmm on decode (1.39-1.43x), while on large prefill
# (M >= 1024) on-the-fly inverse-repack dequantization + cuBLAS BF16 bmm is up to 1.15x faster
# with zero persistent VRAM overhead.
_SM80_DEQUANT_BMM_MIN_M = 1024


@triton.jit
def _sm80_humming_mxfp8_dequant_kernel(
    w_ptr,
    sc_ptr,
    out_ptr,
    n_blocks,
    k_groups,
    N: tl.constexpr,
    K: tl.constexpr,
):
    """Inverse-repack Humming SM80 W8A16 (FP8 E4M3FN + E8M0 group=32) into BF16 (G, K, N).

    Matches ``humming/include/humming/kernel/process.cuh`` (``weight_repack_nk`` with
    kNumBitsB=8, kNumBitsA=16, interleave_mode=3, kUseNativeDequant=false) and
    ``humming/transform.py`` (``transform_humming_weight_scale`` with to_apply_on_c=false).
    """
    pid_gn = tl.program_id(0)
    kg = tl.program_id(1)
    g = pid_gn // n_blocks
    n_blk = pid_gn % n_blocks

    n_off = tl.arange(0, 64)
    w_idx = n_off >> 3
    r_idx = n_off & 7
    sc_off = (r_idx << 3) | w_idx

    sc_base = (g * k_groups + kg) * N + n_blk * 64
    sc_u8 = tl.load(sc_ptr + sc_base + sc_off)
    sc_norm = (sc_u8.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    sc_f32 = tl.where(
        sc_u8 == 0,
        5.877471754111438e-39,
        tl.where(sc_u8 == 255, 0.0, sc_norm),
    )

    k_off = tl.arange(0, 16)
    b_lo = k_off >> 3
    c_idx = (k_off >> 1) & 3
    b_hi = k_off & 1
    b_idx = (b_hi << 1) | b_lo
    src_off = (
        (((r_idx[None, :] << 2) | c_idx[:, None]) << 5)
        | (w_idx[None, :] << 2)
        | b_idx[:, None]
    )

    k_blks_per_g = 2 * k_groups
    out_g_base = g * K * N + n_blk * 64
    for half in tl.static_range(2):
        k_blk = 2 * kg + half
        w_tile_base = ((g * k_blks_per_g + k_blk) * n_blocks + n_blk) * 1024
        u = tl.load(w_ptr + w_tile_base + src_off)

        sign_bit = (u >> 7).to(tl.uint32) << 31
        exp = (u >> 3) & 0xF
        mant = u & 0x7
        is_sub = exp == 0
        is_nan = (exp == 15) & (mant == 7)
        norm_bits = (
            sign_bit
            | ((exp + 120).to(tl.uint32) << 23)
            | (mant.to(tl.uint32) << 20)
        )
        norm_val = norm_bits.to(tl.float32, bitcast=True)
        sub_mag = mant.to(tl.float32) * (1.0 / 512.0)
        sub_val = tl.where(sign_bit != 0, -sub_mag, sub_mag)
        f32 = tl.where(is_nan, 0.0, tl.where(is_sub, sub_val, norm_val))
        bf16 = (f32 * sc_f32[None, :]).to(tl.bfloat16)

        out_off = out_g_base + (k_blk * 16 + k_off[:, None]) * N + n_off[None, :]
        tl.store(out_ptr + out_off, bf16)


def dequant_sm80_humming_mxfp8(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    num_groups: int,
    shape_n: int,
    shape_k: int,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize SM80 Humming-packed MXFP8 ``(weight, weight_scale)`` into transient ``(G, K, N)`` BF16."""
    assert out_dtype == torch.bfloat16
    n_blocks = shape_n // 64
    k_groups = shape_k // 32
    out = torch.empty(
        (num_groups, shape_k, shape_n), dtype=out_dtype, device=weight.device
    )
    _sm80_humming_mxfp8_dequant_kernel[(num_groups * n_blocks, k_groups)](
        weight.view(torch.uint8),
        weight_scale.view(torch.uint8),
        out,
        n_blocks,
        k_groups,
        N=shape_n,
        K=shape_k,
        num_warps=4,
    )
    return out


def _can_sm80_dequant_bmm(layer_config: Any, shape_n: int, shape_k: int) -> bool:
    """True when ``layer_config`` matches the exact SM80 W8A16 (FP8 E4M3 + E8M0 g=32) repack layout."""
    if layer_config is None:
        return False
    if getattr(layer_config, "sm_version", None) != 80:
        return False
    if getattr(layer_config, "pad_shape_n", -1) != 0 or getattr(layer_config, "pad_shape_k", -1) != 0:
        return False
    if shape_n % 64 != 0 or shape_k % 32 != 0:
        return False
    if getattr(layer_config, "weight_scale_group_size", 0) != 32:
        return False
    if (
        getattr(layer_config, "use_native_dequant", True)
        or getattr(layer_config, "use_raw_weight", True)
        or getattr(layer_config, "use_flat_weight", True)
        or getattr(layer_config, "use_packed_k_layout", True)
        or getattr(layer_config, "use_fused_e8m0_scale", True)
        or getattr(layer_config, "use_block_scaled_mma", True)
        or getattr(layer_config, "should_apply_bs_on_c", True)
    ):
        return False
    return True

# Shared across layers on the same device: (device, G, M, block_m) -> (sorted_ids, expert_ids, num_tokens_padded)
_INDEX_CACHE: dict[
    tuple[torch.device, int, int, int],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


def select_block_m(tuning_config: list[tuple[int, int, dict[str, Any]]], valid_shape_m: int) -> int:
    """Resolve Humming's INDEXED block_shape[0] for ``valid_shape_m`` (matches fused_humming_moe)."""
    for lo, hi, cfg in tuning_config:
        if lo < valid_shape_m <= hi:
            return int(cfg["block_shape"][0])
    return 64


def build_contiguous_index(
    device: torch.device,
    num_groups: int,
    num_tokens: int,
    block_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build contiguous grouped-order (sorted_ids, expert_ids, num_tokens_padded) for ``(G, M, K)`` layout.

    Group ``g`` occupies contiguous rows ``[g * M, (g + 1) * M)`` in the flat ``(G * M, K)`` buffer,
    avoiding any input copy from ``fused_inv_rope_fp8_quant``'s ``(G, M, K).transpose(0, 1)`` output
    and eliminating ``moe_align_block_size`` kernel launches.
    """
    rows = num_groups * num_tokens
    pad_m = ((num_tokens + block_m - 1) // block_m) * block_m
    blocks_per_group = pad_m // block_m
    if pad_m == num_tokens:
        sorted_ids = torch.arange(rows, dtype=torch.int32, device=device)
    else:
        g_idx = torch.arange(num_groups, dtype=torch.int32, device=device).unsqueeze(1)
        m_idx = torch.arange(pad_m, dtype=torch.int32, device=device).unsqueeze(0)
        sorted_ids = torch.where(
            m_idx < num_tokens,
            g_idx * num_tokens + m_idx,
            rows,
        ).reshape(-1)
    expert_ids = torch.arange(num_groups, dtype=torch.int32, device=device).repeat_interleave(
        blocks_per_group
    )
    num_tokens_padded = torch.tensor([num_groups * pad_m], dtype=torch.int32, device=device)
    return sorted_ids, expert_ids, num_tokens_padded


def get_contiguous_index(
    device: torch.device,
    num_groups: int,
    num_tokens: int,
    block_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device, num_groups, num_tokens, block_m)
    cached = _INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    tensors = build_contiguous_index(device, num_groups, num_tokens, block_m)
    if num_tokens <= _MAX_CACHED_M:
        _INDEX_CACHE[key] = tensors
    return tensors


class Dsv41HummingMxfp8BmmKernel(Mxfp8LinearKernel):
    """SM120 contiguous W8A16 Humming BMM kernel for DeepSeek-V4.1 ``wo_a``.

    Keeps MXFP8 weights packed in HBM (saving ~384 MiB across 12 PP0 layers for G=8, N=1024, K=4096
    vs BF16 emulation) and multiplies BF16 activations directly against in-register dequantized
    MXFP8 weights (zero activation quantization loss, no ``may_quant_input`` launch) using SM120
    ordered stream-K. Falls back cleanly to ``EmulationMxfp8LinearKernel`` if load-time probing fails.
    """

    def __init__(self, c: Mxfp8LinearLayerConfig) -> None:
        super().__init__(c)
        assert c.bmm_batch_size is not None and c.bmm_batch_size > 0
        self.num_groups = int(c.bmm_batch_size)
        total_n, shape_k = c.weight_shape
        assert total_n % self.num_groups == 0
        self.shape_n = total_n // self.num_groups
        self.shape_k = shape_k
        self.layer_config: Any = None
        self.compute_config_str: str = ""
        self.tuning_config: list[tuple[int, int, dict[str, Any]]] = []
        self.tuning_config_str: str = ""
        self.locks: torch.Tensor | None = None
        self._fallback: EmulationMxfp8LinearKernel | None = None
        self._sm80_dequant_bmm: bool = False

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cuda():
            return False, "Humming BMM only supported on CUDA"
        if not has_humming():
            return False, "Humming is not installed"
        if compute_capability is None:
            cc = current_platform.get_device_capability()
            if cc is None:
                compute_capability = 0
            elif hasattr(cc, "to_int"):
                compute_capability = cc.to_int()
            else:
                compute_capability = cc[0] * 10 + cc[1]
        if compute_capability // 10 not in (8, 12):
            return False, "Dsv41HummingMxfp8BmmKernel targets SM8x/SM12x only"
        if not dsv41_hum.humming_ok():
            return False, "Humming version below minimum required"
        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        if c.bmm_batch_size is None or c.bmm_batch_size <= 0:
            return False, "Humming BMM requires a positive bmm_batch_size"
        total_n, shape_k = c.weight_shape
        if total_n % c.bmm_batch_size != 0:
            return False, f"N={total_n} not divisible by bmm_batch_size={c.bmm_batch_size}"
        if shape_k % 128 != 0:
            return False, f"K={shape_k} not divisible by 128"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        raw_weight = layer.weight.data
        raw_scale = layer.weight_scale.data
        if raw_weight.dtype != torch.float8_e4m3fn or len(raw_weight.shape) != 2:
            self._activate_fallback(layer, "unexpected weight dtype/shape")
            return

        g = self.num_groups
        n = self.shape_n
        k = self.shape_k
        device = raw_weight.device
        saved = dict(layer._parameters)
        saved_data = {
            name: (param.data.clone(), dict(param.__dict__))
            for name, param in saved.items()
            if param is not None
        }
        originals = [raw_weight, raw_scale]
        try:
            from vllm.utils import humming as vh

            w_i32 = raw_weight.contiguous().view(g, n, k).view(torch.int32)
            w_sc = (
                raw_scale[: g * n, : k // 32]
                .contiguous()
                .view(g, n, k // 32)
                .view(torch.float8_e8m0fnu)
            )
            ws, tensors = vh.BaseWeightSchema.from_config(
                {
                    "quant_method": "humming",
                    "dtype": "float8e4m3",
                    "scale_dtype": "float8e8m0",
                    "group_size": 32,
                    "weight_scale_type": "group",
                }
            ).convert_humming(
                tensors={"weight": w_i32, "weight_scale": w_sc},
                shape_n_stacks=[n],
                shape_k_stacks=[k],
                param_dtype=torch.bfloat16,
                num_experts=g,
            )
            inp_s, _ = vh.HummingInputSchema.from_config({"dtype": "bfloat16"}).convert_humming(
                tensors={},
                shape_n_stacks=[n],
                shape_k_stacks=[k],
                param_dtype=torch.bfloat16,
                num_experts=g,
            )
            self.layer_config, tensors = vh.prepare_and_transform_humming_tensors(
                tensors=tensors,
                shape_n=n,
                shape_k=k,
                weight_schema=ws,
                input_schema=inp_s,
                num_experts=g,
                pad_n_to_multiple=256,
                pad_k_to_multiple=128,
                has_bias=False,
                torch_dtype=torch.bfloat16,
                device=device,
            )
            replace_layer_parameters(layer, tensors, list(layer._parameters))
            self.locks = vh.create_humming_locks(device)
            compute_cfg = {
                "use_batch_invariant": envs.VLLM_BATCH_INVARIANT,
                "use_f16_accum": envs.VLLM_HUMMING_USE_F16_ACCUM,
                "gemm_type": vh.GemmType.INDEXED.value,
            }
            self.compute_config_str = json.dumps(compute_cfg)
            self.tuning_config = vh.get_heuristics_config(
                layer_config=self.layer_config,
                use_f16_accum=envs.VLLM_HUMMING_USE_F16_ACCUM,
                use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
                gemm_type=vh.GemmType.INDEXED,
            )
            self.tuning_config_str = json.dumps(self.tuning_config)

            # Pre-populate index cache for every CUDA graph capture size (1..72) and probe shapes,
            # and JIT-compile every serving bucket at load time before KV cache profiling.
            for m in _WARM_DECODE_M:
                get_contiguous_index(device, g, m, select_block_m(self.tuning_config, m * g))
            for m in dsv41_hum.PROBE_M:
                buf = torch.randn((g, m, k), dtype=torch.bfloat16, device=device)
                self.apply_weights(layer, buf.transpose(0, 1))
                del buf

            self._sm80_dequant_bmm = _can_sm80_dequant_bmm(self.layer_config, n, k)
            if self._sm80_dequant_bmm:
                w_probe = dequant_sm80_humming_mxfp8(
                    layer.weight, layer.weight_scale, g, n, k, torch.bfloat16
                )
                del w_probe

            layer._dsv41_hum_bmm = self
            dsv41_hum.release_replaced(layer, originals)
            logger.info(
                "dsv41 neon-sm120-woa: %s Humming W8A16 contiguous BMM active (G=%d, N=%d, K=%d, sm80_dq_bmm=%s)",
                getattr(layer, "prefix", "?"),
                g,
                n,
                k,
                self._sm80_dequant_bmm,
            )
        except (KeyError, TypeError, AttributeError):
            raise
        except Exception as exc:  # noqa: BLE001
            layer._parameters.clear()
            layer._parameters.update(saved)
            for name, (data, attrs) in saved_data.items():
                param = saved[name]
                param.data = data
                param.__dict__.clear()
                param.__dict__.update(attrs)
            self._activate_fallback(layer, f"{type(exc).__name__}: {exc}")

    def _activate_fallback(self, layer: torch.nn.Module, reason: str) -> None:
        logger.warning(
            "dsv41 neon-sm120-woa: %s falling back to BF16 emulation (%s)",
            getattr(layer, "prefix", "?"),
            reason,
        )
        self._fallback = EmulationMxfp8LinearKernel(self.config)
        self._fallback.process_weights_after_loading(layer)
        if hasattr(layer, "_dsv41_hum_bmm"):
            delattr(layer, "_dsv41_hum_bmm")

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project ``[M, G, K]`` BF16 input to ``[M, G, N]`` BF16 output via Humming W8A16."""
        if self._fallback is not None:
            return self._fallback.apply_weights(layer, x, bias)
        m, g, k = x.shape
        assert g == self.num_groups and k == self.shape_k
        if m == 0:
            return torch.empty((0, g, self.shape_n), dtype=x.dtype, device=x.device)
        if (
            self._sm80_dequant_bmm
            and m >= _SM80_DEQUANT_BMM_MIN_M
            and x.dtype == torch.bfloat16
            and not torch.cuda.is_current_stream_capturing()
        ):
            w_gkn = dequant_sm80_humming_mxfp8(
                layer.weight,
                layer.weight_scale,
                g,
                self.shape_n,
                self.shape_k,
                x.dtype,
            )
            x_gmk = x.transpose(0, 1).contiguous()
            z_gmn = torch.bmm(x_gmk, w_gkn)
            del w_gkn
            out = z_gmn.transpose(0, 1).contiguous()
            if bias is not None:
                out = out + bias.view(g, self.shape_n)
            return out
        rows = m * g
        blk = select_block_m(self.tuning_config, rows)
        sorted_ids, expert_ids, num_tokens_padded = get_contiguous_index(
            x.device, g, m, blk
        )
        # Zero-copy when x comes from fused_inv_rope_fp8_quant ((G, M, K).transpose(0, 1)).
        from vllm.utils.humming import humming_forward

        x_c = x.transpose(0, 1).contiguous().view(rows, k)
        z_gmn = torch.empty((g, m, self.shape_n), dtype=x.dtype, device=x.device)
        humming_forward(
            self.layer_config,
            inputs=x_c,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            input_scale=None,
            outputs=z_gmn.view(rows, self.shape_n),
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=num_tokens_padded,
            locks=self.locks,
            top_k=1,
            valid_shape_m=rows,
            compute_config=self.compute_config_str,
            tuning_config=self.tuning_config_str,
        )
        out = z_gmn.transpose(0, 1).contiguous()
        if bias is not None:
            out = out + bias.view(g, self.shape_n)
        return out
