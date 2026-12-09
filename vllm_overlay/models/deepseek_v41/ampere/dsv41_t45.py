# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# dsv41 T4 (DSV4.1-specific; T5 and A7 were not ported: T5 only served the Marlin MoE path, off in production)
"""dsv41 T4: engine glue for the CMP prefill kernels in ``dsv41_kernels/``.

``dsv41_kernels/`` is the kernel benchmark payload copied byte for byte, so
what was measured is what ships. This module only decides when the payload runs; it adds no kernel code.

T4  64-head sparse-MLA prefill (GLM g100: Gluon kernel) in place of ``rocm_sparse_attn_prefill`` inside
    ``DeepseekV41ROCMAiterMLAAttention._forward_prefill`` (Ampere layers only; the ROCm class keeps
    ``_dsv41_t4 = None``). dsv41 v2: always on in the gluon mode (production DSV41_SMLA_PREFILL=gluon); the switch
    and the Triton fallback mode are gone.

Every layer of the decision falls back to the incumbent, never to an untested path:
  1. (v2: no switch; the mode is the constant T4_MODE);
  2. per rank and layer (static, logged): sm_80; compressed layer, 64 heads (no padding), D 512 = 448 + 64, window 128
     and top-k 512 -> combined width 640, fp32 [64] sink, and a boot self-test on the rank's device (tiny problem vs
     an fp32 torch reference; also moves the JIT out of the first prefill chunk);
  3. per call: the payload's own gate (``t4_smla.closed``); a CUDA-graph capture is refused here;
  4. an exception from the new path (JIT compile, launch configuration) disables the kernel on this rank for the
     rest of the process; the call and every later one run the incumbent, which rewrites the whole output. The
     traceback is logged (so a window arm with a fallback shows a Traceback and is not adopted).
Evidence lines (grep ``dsv41 T4``, tagged ``pp<rank> cuda:<dev> cap (8, 0)``): one boot line per process and one
per T4 layer taken, then call counts at 1, 4, 16, 64, ... taken (and declined) calls.
"""
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

T4_MODE = "gluon"  # dsv41 v2: was DSV41_SMLA_PREFILL (production gluon; the triton mode is deleted)
# the one configuration the T4 payload is compiled and gated for (t4_smla: HEADS, DIM, WIDTH)
T4_HEADS, T4_DIM, T4_WINDOW, T4_TOPK, T4_WIDTH = 64, 512, 128, 512, 640
WIDTH_ALIGN = 128  # rocm.py _SPARSE_PREFILL_TOPK_ALIGNMENT: combined row width = align(top-k + window, 128)

_DISABLED: dict[str, str] = {}  # kernel -> why it fell back for the rest of the process
_COUNT = {"T4": [0, 0]}  # [taken, declined] eligible calls
_BOOT: dict[str, object] = {}  # kernel -> its once-per-process boot state


def _dev():
    """Log tag 'pp<rank> cuda:<dev> cap (<major>, <minor>)' (the window judge counts the four CMP ranks by it)."""
    try:
        d = torch.cuda.current_device()
        tag = "cuda:%d cap %s" % (d, tuple(torch.cuda.get_device_capability(d)))
    except Exception:  # noqa: BLE001 - only a log tag
        tag = "cuda:?"
    try:
        from vllm.distributed import get_pp_group
        return "pp%d %s" % (get_pp_group().rank_in_group, tag)
    except Exception:  # noqa: BLE001 - only a log tag
        return "pp? " + tag


def _count(k, took, *info):
    c = _COUNT[k]
    i = 0 if took else 1
    c[i] += 1
    n = c[i]
    if n & (n - 1) == 0 and (n.bit_length() - 1) % 2 == 0:  # 1, 4, 16, 64, ... (a log line per x4)
        logger.info("dsv41 1020 %s %s: %d calls %s (taken %d, declined %d) last %s", k, _dev(), n,
                    "taken" if took else "declined", c[0], c[1], info)


def _disable(k, why):
    if k not in _DISABLED:
        _DISABLED[k] = why
        logger.error("dsv41 1020 %s %s: DISABLED for this process, the incumbent runs from now on (%s)", k,
                     _dev(), why, exc_info=True)


# ------------------------------------------------------------------ T4
def t4_static_reason(layer, cap) -> str:
    """Why layer ``layer`` (a DeepseekV41AmpereMLAAttention) cannot take T4 on a device of capability ``cap``;
    '' when it can. Mirrors, at construction time, everything t4_smla.closed() checks per call that the layer
    alone determines (heads, head dim, index width, sink)."""
    if tuple(cap) != (8, 0):
        return "not sm_80 %s" % (tuple(cap),)
    ratio = getattr(layer, "compress_ratio", 0)
    if ratio not in (1, 2):
        return "sliding-window layer (compress_ratio %r, combined width %d)" % (ratio, WIDTH_ALIGN)
    if layer.n_local_heads != T4_HEADS or layer.padded_heads != T4_HEADS:
        return "%d query heads (padded %d), needs %d" % (layer.n_local_heads, layer.padded_heads, T4_HEADS)
    if layer.head_dim != T4_DIM or layer.nope_head_dim + layer.rope_head_dim != T4_DIM:
        return "head_dim %d (nope %d + rope %d), needs %d" % (layer.head_dim, layer.nope_head_dim,
                                                              layer.rope_head_dim, T4_DIM)
    buf = layer.topk_indices_buffer
    topk = None if buf is None else int(buf.shape[-1])
    width = None if topk is None else (topk + layer.window_size + WIDTH_ALIGN - 1) // WIDTH_ALIGN * WIDTH_ALIGN
    if topk != T4_TOPK or layer.window_size != T4_WINDOW or width != T4_WIDTH:
        return "top-k %s + window %s -> combined width %s, needs %d + %d -> %d" % (
            topk, layer.window_size, width, T4_TOPK, T4_WINDOW, T4_WIDTH)
    sink = layer.attn_sink
    if sink is None or sink.dtype != torch.float32 or sink.numel() != T4_HEADS:
        return "attn_sink %s (needs fp32 [%d])" % (None if sink is None else (sink.dtype, tuple(sink.shape)),
                                                   T4_HEADS)
    if not (isinstance(layer.scale, float) and 0.0 < layer.scale < 1.0):
        return "scale %r" % (layer.scale,)
    return ""


SELFTEST_T, SELFTEST_ROWS, SELFTEST_TOL = 4, 64, 0.03


def _t4_selftest(mod, device=None) -> str:
    """Boot self-test on this rank's device: T4 on a tiny problem (4 query rows, 64 heads, 64 staged rows, holes, one
    -inf sink) against an fp32 torch recomputation of the incumbent's sink softmax.  It JIT-compiles the kernel at
    boot instead of in the first prefill chunk -- every int argument is divisible by 16, the production
    specialization (rows 64 vs ~1.05M, strides 32768 / 640, 64 heads) -- and checks it: finite, run-to-run bitwise,
    max |err| <= SELFTEST_TOL * max |ref| + 1e-3 (bf16 P / output rounding is ~1 %; a wrong layout, sink or V is O(1)).
    -> '' (pass) or why not.  One host sync, once per process."""
    dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=dev).manual_seed(20)
    T, R, H, D, W = SELFTEST_T, SELFTEST_ROWS, T4_HEADS, T4_DIM, T4_WIDTH
    q = (torch.randn(T, H, D, device=dev, generator=g) * 4.0).to(torch.bfloat16)  # logits std ~2: scale-sensitive
    kv = (torch.randn(R, 1, D, device=dev, generator=g) * 0.5).to(torch.bfloat16)
    idx = torch.randint(0, R, (T, W), device=dev, generator=g, dtype=torch.int32)
    lens = torch.tensor([3, 40, 200, W], device=dev, dtype=torch.int32)
    col = torch.arange(W, device=dev, dtype=torch.int32)[None, :]
    idx = torch.where((col < lens[:, None]) & (col % 7 != 3), idx, torch.full_like(idx, -1))
    sink = torch.randn(H, device=dev, generator=g, dtype=torch.float32) * 2
    sink[5] = float("-inf")
    scale = D ** -0.5
    out, out2 = torch.empty(T, H, D, device=dev, dtype=torch.bfloat16), torch.empty(T, H, D, device=dev,
                                                                                    dtype=torch.bfloat16)
    if not (mod.prefill(q, kv, idx, scale, sink, out) and mod.prefill(q, kv, idx, scale, sink, out2)):
        return "the payload gate refused the self-test problem"
    ref = torch.empty(T, H, D, device=dev, dtype=torch.float32)
    for t in range(T):
        kk = kv[idx[t][idx[t] >= 0].long(), 0].float()
        s = (q[t].float() @ kk.T) * scale
        m = torch.maximum(s.max(1).values, sink)
        p = torch.exp(s - m[:, None])
        ref[t] = (p @ kk) / (p.sum(1) + torch.exp(sink - m))[:, None]
    o = out.float()
    err, rmax = float((o - ref).abs().max()), float(ref.abs().max())
    if not bool(torch.isfinite(o).all()):
        return "non-finite output"
    if not torch.equal(out, out2):
        return "not run-to-run bitwise"
    if not err <= SELFTEST_TOL * rmax + 1e-3:
        return "max |err| %.4g > %.2f x max |ref| %.4g" % (err, SELFTEST_TOL, rmax)
    return ""


def _t4_boot():
    """Once per process: import the payload and its Gluon module, run the boot self-test and log the audit line.
    -> the t4_smla module, or None (fallback: the incumbent, with the reason logged)."""
    if "T4" not in _BOOT:
        mod, why = None, ""
        try:
            from vllm.models.deepseek_v41.ampere.dsv41_kernels import t4_smla
            # imported lazily by the payload at its first call; fail at boot instead (dsv41 v2: gluon only)
            from vllm.models.deepseek_v41.ampere.dsv41_kernels import sparse_prefill_mla_pp  # noqa: F401
            mod = t4_smla
        except Exception as exc:  # noqa: BLE001 - the incumbent is the fallback
            why = "payload import failed: %r" % (exc,)
            logger.error("dsv41 1020 T4 %s: smla_prefill OFF, %s", _dev(), why, exc_info=True)
        if mod is not None:
            try:
                why = _t4_selftest(mod)
            except Exception as exc:  # noqa: BLE001 - JIT / launch failure on the self-test problem
                why = "self-test raised %r" % (exc,)
                logger.error("dsv41 1020 T4 %s: boot self-test raised", _dev(), exc_info=True)
            if why:
                logger.error("dsv41 1020 T4 %s: smla_prefill OFF, boot self-test failed: %s", _dev(), why)
                mod = None
            else:
                logger.info("dsv41 1020 T4 %s: boot self-test passed (%d rows vs fp32 reference, bitwise rerun)",
                            _dev(), SELFTEST_T)
        if mod is not None:
            logger.info("dsv41 1020 T4 %s: %s", _dev(), mod.audit_line(torch.cuda.current_device()))
        _BOOT["T4"] = mod
    return _BOOT["T4"]


class T4Hook:
    """Per-layer callable for _forward_prefill: run T4 into ``out`` and return True, or return False and leave the
    call to the incumbent (``rocm_sparse_attn_prefill`` with the same arguments)."""

    def __init__(self, layer_id, mod):
        self.layer_id = layer_id
        self.mod = mod

    def __call__(self, q, kv, combined_indices, scale, attn_sink, out) -> bool:
        if "T4" in _DISABLED or torch.cuda.is_current_stream_capturing():
            _count("T4", False, self.layer_id, "disabled or capturing")
            return False
        try:
            took = self.mod.prefill(q, kv, combined_indices, scale, attn_sink, out)
        except Exception as exc:  # noqa: BLE001 - compile / launch errors raise before the incumbent runs
            _disable("T4", "layer %d T=%d: %r" % (self.layer_id, q.shape[0], exc))
            return False
        _count("T4", took, self.layer_id, q.shape[0])
        return took


def t4_layer_hook(layer):
    """The T4 callable for this Ampere attention layer, or None (incumbent)."""
    mode = T4_MODE  # dsv41 v2: the switch is folded (always on, gluon)
    cap = torch.cuda.get_device_capability()
    why = t4_static_reason(layer, cap)
    if why:
        logger.info_once("dsv41 1020 T4 %s: layers declined: %s", _dev(), why, scope="process")
        return None
    mod = _t4_boot()
    if mod is None:
        return None
    logger.info("dsv41 1020 T4 %s: layer %d takes smla_prefill mode=%s (ratio %d)", _dev(), layer.layer_id, mode,
                layer.compress_ratio)
    return T4Hook(layer.layer_id, mod)
