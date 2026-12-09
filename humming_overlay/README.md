# Humming Overlay (`humming-kernels 0.1.19`)

This directory contains 5 modified files layered on top of [`humming-kernels` 0.1.19](https://github.com/vllm-project/humming) (Apache-2.0) inside the vLLM base image.

## What Changed

1. **`transform.py`** *(SM80)* — Exports `DSV41_OVERLAY = "v2"` (verified at worker boot by `vllm/dsv41/profile.py`) and packs SM80 routed MXFP4 MoE weights (per-token INT8 activations + fused E8M0 scales) using a full-nibble (sign + magnitude) relayout with $2^e$ group scaling.
2. **`kernel/humming.py`** *(SM80 + SM120)* — On **SM80**, selects `HUMMING_NEON_POSNEG` + `HUMMING_NEON_IADD3` for decode (`block_m <= 16`) and `HUMMING_NEON_IADD3` for prefill (`block_m > 16`). On **SM120**, disables unordered TMA C reduce-add (`use_tma_c = False`) for stream-K kernels so dense and MoE reductions execute in deterministic order.
3. **`include/humming/datatype/dequant_fused.cuh`** *(SM80)* — Branchless `prmt` + `IADD3` 4-bit-to-INT8 dequantization, relieving the INT32 ALU bottleneck on GA100 while preserving bit-exact output across all $2^{32}$ inputs.
4. **`include/humming/mma/wmma.cuh`** *(SM80)* — Dual-sign (positive / negative) MMA accumulation for small-M decode tiles (`HUMMING_NEON_POSNEG`).
5. **`include/humming/epilogue/gmem_writer.cuh`** *(SM120)* — Disables native unordered `atomicAdd` on SM120 (`kHasNativeAtomicAdd` excludes `Ctx::kSmVersion / 10 == 12`) so stream-K slices reduce in deterministic order and prefill remains bitwise reproducible.

## Integrity Manifest

`MANIFEST` lists each target path relative to `site-packages/humming/`, its expected MD5 digest, and header mtime metadata. `scripts/build.sh` verifies all 5 MD5 digests prior to building; `Dockerfile` verifies `humming-kernels == 0.1.19` inside the base image, copies all 5 files, and restores header mtimes from `MANIFEST` so Humming's header-mtime JIT cache keys stay consistent across rebuilds.
