# SPDX-License-Identifier: Apache-2.0
"""dsv41 HUM: Humming quantized kernels in place of Marlin, selected per rank.

Per-rank quantized kernel selection on humming-kernels >= 0.1.19.  dsv41 v2: fixed behaviour, no switches (the
former DSV41_HUM_* environment names are folded to their production values).  Each worker decides by its own GPU
(PP0 = RTX PRO 6000 sm120, PP1-PP4 = CMP 170HX sm80; capability families 8.x -> 80, 12.x -> 120):

  MOE      routed MXFP4 MoE -> humming experts (the backend that ``--moe-backend humming`` picks);
           activations sm80 int8 per token (W4A8, 1.52x at 2048 tokens), sm12x fp8 per token
  LINEAR   MXFP8 dense linears -> HummingMxfp8LinearKernel; sm80 W8A16 (fp8 weight x int8
           activation is not supported below sm89), sm12x W8A8 fp8 per token; the layers named in
           LINEAR_W16 keep 16-bit activations under W8A8 ("fused_wqa_wkv": sm12x wq_a, the heuristic tile
           exceeds the register budget)
  ARCHS    the capability families both apply to (80, 120); elsewhere upstream's choice stands
  Both need humming-kernels >= 0.1.19 (the version upstream's kernels require); older or missing refuses the boot.
  (The sm12x wo_a on humming, DSV41_HUM_WOA, never shipped and is deleted; the CMP wo_a keeps the bf16 bmm.)
"""

import contextlib
import importlib.metadata
from functools import cache
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_DEFAULT_A = {
    ("MOE", 80): {"quant_method": "humming", "dtype": "int8"},
    ("MOE", 120): {"quant_method": "humming", "dtype": "float8e4m3"},
    ("LINEAR", 120): {"quant_method": "humming", "dtype": "float8e4m3"},
}
MIN_HUMMING = (0, 1, 19)
ARCHS = (80, 120)  # dsv41 v2: was DSV41_HUM_ARCH / DSV41_HUM_<KIND>_ARCH, production unset = "80,120"
KINDS = ("MOE", "LINEAR")  # dsv41 v2: was DSV41_HUM_MOE=1 / DSV41_HUM_LINEAR=1 (DSV41_HUM_WOA never set: deleted)
LINEAR_W16 = ("fused_wqa_wkv",)  # dsv41 v2: was DSV41_HUM_LINEAR_W16, production unset = "fused_wqa_wkv"
# Probe sizes for a W8A8 linear at load: the decode capture sizes up to 6 seats x 6 tokens (8 x 6 for 8 seats)
# and the 2048-token prefill chunk, one per heuristic range boundary that matters here.
PROBE_M = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048)


@cache
def arch_family() -> int:
    major, minor = torch.cuda.get_device_capability()
    return 120 if major == 12 else major * 10


@cache
def humming_ok() -> bool:
    try:
        v = importlib.metadata.version("humming-kernels")
        ok = tuple(int(x) for x in v.split(".")[:3]) >= MIN_HUMMING
    except Exception:  # noqa: BLE001
        v, ok = "missing", False
    if not ok:
        logger.warning(
            "dsv41 HUM: humming-kernels %s < %s",
            v,
            ".".join(map(str, MIN_HUMMING)),
        )
    return ok


def enabled(kind: str) -> bool:
    """kind: MOE or LINEAR.  dsv41 v2: always on in the capability families of ARCHS (any other kind: off)."""
    if kind not in KINDS or arch_family() not in ARCHS:
        return False
    if not humming_ok():
        # Falling back to Marlin here would leave the CMP ranks about 1.5x slower with no error.
        raise RuntimeError(
            "dsv41 HUM: %s on humming needs humming-kernels >= %s" % (kind, ".".join(map(str, MIN_HUMMING)))
        )
    return True


def _activation(kind: str) -> dict[str, Any] | None:
    # dsv41 v2: the built-in per-arch choice (DSV41_HUM_<KIND>_A_SM<arch> overrides folded: production never set one)
    return _DEFAULT_A.get((kind, arch_family()))


def moe_input_config(fallback: dict[str, Any]) -> dict[str, Any]:
    """Input-quant config for the humming MoE conversion: the per-arch choice where the humming MoE is on,
    else the caller's (VLLM_HUMMING_INPUT_QUANT_CONFIG). An empty dict means 16-bit activations."""
    if not enabled("MOE"):
        return fallback
    cfg = _activation("MOE") or {}
    logger.info_once(
        "dsv41 HUM: MoE on sm%d, activations %s", arch_family(), cfg.get("dtype", "bf16"), scope="process"
    )
    return cfg


def linear_input_config(prefix: str) -> dict[str, Any] | None:
    """Input-quant config for one MXFP8 linear on humming; None = W8A16."""
    logger.info_once("dsv41 HUM: dense MXFP8 on humming (sm%d)", arch_family(), scope="process")
    cfg = _activation("LINEAR")
    if cfg is None:
        return None
    if any(s in prefix for s in LINEAR_W16):
        return None
    return cfg


@contextlib.contextmanager
def zero_pad_no_copy():
    """humming's check_and_pad_tensors pads every tensor with F.pad even when the pad is all zeros, which copies it;
    with the repack's own output that is ~3x a sublayer at once (w13 ~4.5 GB per DSV4.1 MoE layer, on a CMP holding
    ~54 GB of experts).  Inside this context a zero pad returns its input, so the peak is the repack's +1x, like
    Marlin's.  Used for the HUM MoE conversion only (single-threaded weight loading)."""
    orig = torch.nn.functional.pad

    def pad(input, pad, mode="constant", value=None):  # noqa: A002
        if mode == "constant" and not any(pad):
            return input
        return orig(input, pad, mode, value)
    torch.nn.functional.pad = pad
    try:
        yield
    finally:
        torch.nn.functional.pad = orig


def log_moe_memory(layer_name: str, sublayer: str) -> None:
    """Per converted MoE sublayer: the allocator peak since the last call and the free memory, so the screen log
    shows how close the sm80 load came to available VRAM."""
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    logger.info("dsv41 HUM: %s %s converted, peak allocated %.2f GiB, free %.2f of %.2f GiB",
                layer_name, sublayer, peak / 2**30, free / 2**30, total / 2**30)


def release_replaced(layer: torch.nn.Module, originals: list[torch.Tensor]) -> None:
    """Free the device storage of a converted sublayer's checkpoint tensors.  process_weights_after_loading,
    _setup_kernel and the MXFP4 oracle hold references to them until the whole layer is done, so old and new copies
    of the layer coexisted (~6.8 GB per DSV4.1 MoE layer; PP1 ran out by 136 MiB on 10-22).  Only storages that no
    current parameter or buffer of the layer uses are released; nothing reads the old tensors after the conversion
    (the callers rebind to the converted ones)."""
    live = {t.untyped_storage().data_ptr() for t in list(layer.parameters()) + list(layer.buffers())}
    for t in originals:
        st = t.untyped_storage()
        if st.size() > 0 and st.data_ptr() not in live:
            st.resize_(0)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
