<div align="center">

# vllm-dsv41-hetero-pp

**Heterogeneous SM120 + SM80 Pipeline-Parallel vLLM Overlay for DeepSeek-V4.1-Flash**

*No NVLink · No P2P · 352 GB Heterogeneous VRAM · >10K tok/s Cold Prefill · 25B Input Tokens/Week*

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![vLLM Base](https://img.shields.io/badge/vLLM_Base-cf5cea2_%28v0.34%29-informational)](https://github.com/vllm-project/vllm)
[![Humming](https://img.shields.io/badge/humming--kernels-0.1.19-informational)](https://github.com/vllm-project/humming)
[![Hardware](https://img.shields.io/badge/Pipeline-SM120_%2B_4x_SM80_%28PP%3D5%29-success)](#reference-hardware--results)

**English** | [**简体中文**](README_zh.md)

[Architecture](docs/ARCHITECTURE.md) · [Humming Overlay](humming_overlay/README.md) · [Full Retrospective (EN)](docs/RETRO_EN.md) · [完整复盘 (ZH)](docs/RETRO_ZH.md)

</div>

---

## Why This Project Exists

Running full-context **DeepSeek-V4.1-Flash** (1M context, vision enabled, 3-layer DSpark speculative decoding, 189 GB Engram table) normally hits a hard VRAM wall on single cards while full 8×H100/B200 servers are prohibitively expensive.

This repository releases our production-hardened **`v2r6f` vLLM overlay** that pairs **1× RTX PRO 6000 (Blackwell SM120, 96 GB)** with **4× CMP 170HX / GA100 (Ampere SM80, 64 GB / 70 SM each)** in a single workstation — **without NVLink or P2P** (~1.6 GB/s PCIe between stages) — achieving **2–3× throughput and concurrency** over the September launch baseline with **zero quality regression**.

### Key Highlights

1. **Break the VRAM wall with heterogeneous GPUs** — Combines Blackwell (96 GB) + 4× GA100 (64 GB each) into **352 GB heterogeneous VRAM** + 104K host-RAM KV blocks + NVMe-backed Engram, fitting 1M context, vision, and a **5.72M-token VRAM KV pool** in one workstation.
2. **>10K tok/s long-context prefill without NVLink** — Pushes 128K cold prefill from 5,064 to **10,714 tok/s (2.1×)** and cuts 1M-token cold TTFT from 311 s to **104 s (3.0×)** over ~1.6 GB/s PCIe.
3. **Production-grade concurrency with quality intact** — Sustains **8 concurrent heavy coding agents** (~186K average input tokens/request), **~560 tok/s** full-load aggregate decode, **25B input tokens/week** (97.8% prefix cache hit rate, ~0.7 s next-turn TTFT), **130M output tokens/week**, and up to **30,512 requests/day**, while holding **GPQA Diamond 93.4%** (NVIDIA reference: 92.8).

> **Upstream base:** [`vllm/vllm-openai:nightly-cf5cea2da37d3dfed27d2e0aa3041c3e553c2d57`](https://github.com/vllm-project/vllm) (v0.34 branch point) + [`humming-kernels` 0.1.19](https://github.com/vllm-project/humming).  
> **Scope:** Released as-is from our production `v2r6f` runtime (**160** modified/added `vllm/` modules + **5** `humming_overlay/` files + **8** unit test files). No model weights are included.

---

## System Overview

```mermaid
flowchart LR
    API["API Server & B2 EngineCore<br/>P (Prefill) + D (Decode) Dual Channel<br/>Segment Tokenizer · GPU ∪ RAM Stitched KV"]
    S0["PP0 · RTX PRO 6000 (SM120, 96 GB)<br/>Layers 0–11 · Embed · Vision · Disk Engram"]
    S1["PP1 · GA100 / CMP 170HX (SM80, 64 GB)<br/>Layers 12–19 · SWA Tails"]
    S2["PP2 · GA100 / CMP 170HX (SM80, 64 GB)<br/>Layers 20–26 · Trim Start (L20)"]
    S3["PP3 · GA100 / CMP 170HX (SM80, 64 GB)<br/>Layers 27–33"]
    S4["PP4 · GA100 / CMP 170HX (SM80, 64 GB)<br/>Layers 34–39 · DSpark Drafter · Sampler"]
    RAM["Host RAM KV Tier (104K Blocks)<br/>Full-Duplex D2H/H2D · Paced Copy"]
    NVME["NVMe Disk Engram (189 GB)<br/>Zero-Sync Host Hash · C Thread Pool"]

    API --> S0
    S0 -->|"Copy-Engine /dev/shm Ring"| S1
    S1 -->|"Copy-Engine /dev/shm Ring"| S2
    S2 -->|"Copy-Engine /dev/shm Ring"| S3
    S3 -->|"Copy-Engine /dev/shm Ring"| S4
    S4 -.->|"CUDA-Ordered SHM Sampling Relay"| S0
    NVME --> S0
    RAM <--> S0
    RAM <--> S1
    RAM <--> S2
    RAM <--> S3
    RAM <--> S4
```

---

## Reference Hardware & Results

Tested on a single workstation (**1× RTX PRO 6000 Blackwell 96 GB + 4× CMP 170HX / GA100** configured at 64 GB / 70 SM each, **352 GB total VRAM**, Ryzen 9950X, 128 GB RAM, 1× NVMe for the 189 GB Engram table, **no NVLink / no P2P**, ~1.6 GB/s PCIe between stages), running DeepSeek-V4.1-Flash with **1M context**, **vision enabled**, and **3-layer DSpark speculative decoding**:

| Metric | Launch Baseline (Sep) | Final Runtime (`v2r6f`) | Gain |
|---|---:|---:|---:|
| **1M-token prompt TTFT** (cold, same bench) | 311 s | **104 s** | **3.0×** |
| **128K-token cold prefill** (same bench) | 5,064 tok/s | **10,714 tok/s** | **2.1×** |
| **4-user aggregate decode** (32K, same bench) | 167 tok/s | **375 tok/s** | **2.2×** |
| **Full-load aggregate decode** | ~214 tok/s (6 seats, synthetic) | **~560 tok/s** (8 seats, prod*) | **2.6×** |
| **Single-user code decode** | 90–107 tok/s | **~143 tok/s** (prose ~120) | **1.3–1.6×** |
| **VRAM KV cache pool** (+ 104K CPU blocks) | 4.21M tokens | **5.72M tokens** | **+36%** |
| **GPQA Diamond** (NVIDIA reference: 92.8) | — | **93.4%** | Quality held |
| **Long-context retrieval** (100K–900K) | — | **31 / 32** | Quality held |

*\*Baseline 214 tok/s is synthetic 6-way concurrency; final ~560 tok/s is observed 8-seat production traffic.*

---

## Six Optimization Lines → Code Map

| # | Optimization Line | Key Mechanisms | Where to Look |
|---|---|---|---|
| **1** | **Inter-stage transport without NVLink** | Replace SM-consuming NCCL send/recv with GPU copy-engine `/dev/shm` rings; replace resident NCCL sampling relay with CUDA stream-ordered SHM ring; overlap chunk copy & compute. | `vllm_overlay/v1/worker/gpu/ce_hop.py`, `vllm_overlay/v1/worker/gpu/dsv41_ce.py`, `vllm_overlay/v1/worker/gpu/dsv41_shm_relay.py` |
| **2** | **Dual-channel concurrency (B2)** | Nest pure-decode (**D**) micro-batches between layers of long prefill (**P**) chunks; short-first admission; eliminate hidden 300 ms decode waits (−77% stall time, TTFT p99 93 s → 13 s). | `vllm_overlay/dsv41/sched/`, `vllm_overlay/dsv41/b2/`, `vllm_overlay/v1/worker/dsv41_b2_nester.py` |
| **3** | **SM80 (GA100) & SM120 kernels** | Custom SM80 W4A8 MoE full-nibble relayout + branchless `prmt`/`IADD3` dequantization (bit-exact across all $2^{32}$ inputs) + PosNeg decode MMA; SM120 deterministic ordered stream-K; TF32 Triton mHC GEMM (5×); query-row-adaptive decode attention; W8A16 `wo_a`. | `humming_overlay/`, `vllm_overlay/dsv41/model/moe_tiles.py`, `vllm_overlay/v1/attention/ops/dsv41_adsb.py`, `vllm_overlay/model_executor/kernels/mhc/tilelang.py`, `vllm_overlay/model_executor/kernels/linear/mxfp8/dsv41_hum_bmm.py` |
| **4** | **Long-context prefill (>10K tok/s)** | Row-parallel compressed-KV gather on SM80; block-level top-k pre-filtering; QG=2 & INT8 sparse indexer; zero-sync host-hashed disk Engram with persistent C thread pool & async H2D. | `vllm_overlay/models/deepseek_v41/common/ops/dsv41_g12a_gather.py`, `vllm_overlay/models/deepseek_v41/common/engram_neon.py`, `vllm_overlay/model_executor/layers/dsv41_idx_topk_blocks.py`, `vllm_overlay/v1/attention/ops/mqa_logits_triton.py` |
| **5** | **Three-tier KV cache & VRAM budget** | 5.72M-token VRAM pool + full-duplex Host RAM tier with `GPU ∪ RAM` stitched lookup + cached SWA tails (Route C, layers 0–20); segment-cached tokenizer; bounded SM120 temporary buffers & allocator retry telemetry. | `vllm_overlay/dsv41/kv/`, `vllm_overlay/dsv41/frontend/billing.py`, `vllm_overlay/renderers/dsv41_token_cache.py`, `vllm_overlay/v1/worker/gpu/dsv41_kvx.py` |
| **6** | **Decode step & parser hardening** | Decoder-side truncation (layers 20+ compute only trailing 128 rows); probabilistic DSpark draft sampling (~3.72 tok/step) & fused Markov rejection sampler; DSML tool-call recovery parser fixes. | `vllm_overlay/dsv41/model/trim.py`, `vllm_overlay/v1/worker/gpu/spec_decode/`, `vllm_overlay/parser/deepseek_v41.py` |

---

## Repository Structure

```text
vllm-dsv41-hetero-pp/
├── Dockerfile              # Layers vllm_overlay/ + humming_overlay/ onto vLLM nightly cf5cea2
├── docker-compose.yml      # Parameterized Compose deployment (defaults to 127.0.0.1)
├── scripts/
│   ├── build.sh            # Verifies humming MANIFEST MD5s, builds image, runs CPU-only import checks
│   └── serve.sh            # Parameterized docker run launcher matching production v2r6f flags
├── vllm_overlay/           # 160 modified/added vLLM modules (zero deleted upstream files)
├── humming_overlay/        # 5 modified humming-kernels 0.1.19 files + MANIFEST + README
├── tests/                  # 8 unit/parser/tokenizer/CUDA test files
├── docs/
│   ├── ARCHITECTURE.md     # Process-to-module map, boot checks, diagnostics, RAM tier contract
│   ├── RETRO_EN.md         # Full 80-day engineering retrospective (English)
│   └── RETRO_ZH.md         # Full 80-day engineering retrospective (Chinese)
├── LICENSE                 # Apache License 2.0
└── NOTICE                  # Upstream & community Apache-2.0 attributions
```

---

## Quick Start

### 1. Build the Image

The `Dockerfile` layers `vllm_overlay/` and `humming_overlay/` directly onto the public upstream vLLM nightly image — no custom C++ compilation step is required during `docker build`:

```bash
bash scripts/build.sh
# or directly:
docker build -t vllm-dsv41-hetero-pp:v2r6f .
```

> **Note on upstream nightly tags:** Docker Hub may eventually prune older nightly tags. Once built, consider pinning or archiving the base image digest locally.

### 2. Launch the Server

```bash
export MODEL_DIR=/path/to/DeepSeek-V4.1-Flash
export CACHE_DIR=/path/to/jit_cache
export VLLM_API_KEY="your-secret-api-key"   # required before binding beyond 127.0.0.1
export BIND_HOST="127.0.0.1"
export PORT="8000"

# Adjust GPU visibility and layer partition to match your VRAM split across PP ranks:
export NVIDIA_VISIBLE_DEVICES="0,1,2,3,4"
export PP_SIZE="5"
export PP_PARTITION="12,8,7,7,6"

bash scripts/serve.sh
```

Alternatively, use the parameterized [`docker-compose.yml`](docker-compose.yml) (which shares the same defaults — including `BIND_HOST=127.0.0.1`, `ENGRAM_DISK_THREADS=32`, `NUM_CPU_BLOCKS=104000`, and `HF_HUB_OFFLINE=1` — except `restart: unless-stopped` vs `--restart=no` in `serve.sh`):

```bash
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash VLLM_API_KEY="your-secret-api-key" docker compose up -d
```

### 3. Running Unit Tests

The `tests/` directory (8 files) contains parser, Anthropic adapter, tokenizer, and CUDA tests that depend on upstream vLLM's test harness and fixtures (`conftest.py`, `replay_harness`, `FakeHfTokenizer`). To run them, overlay `vllm_overlay/` and `tests/` onto an upstream vLLM checkout at commit `cf5cea2da37d3dfed27d2e0aa3041c3e553c2d57` with vLLM's test dependencies installed, then run `pytest` on the overlaid test files.

---

## Hardware & Adaptation Notes

Please review these constraints before deploying on different hardware:

1. **Pipeline parallelism required (`PP >= 2`, `TP = 1`)**: The B2 dual-channel scheduler, copy-engine hops, and host RAM KV tier are built specifically for single-node pipeline parallelism (`PP >= 2`, `TP = 1`). `vllm_overlay/dsv41/profile.py` enforces boot invariants (including `CUDA_DEVICE_MAX_CONNECTIONS=32`, `--no-enable-extensible-kv-cache`, and explicit `VLLM_PP_LAYER_PARTITION`).
2. **Layer 20 stage boundary & PP=5 tuning**:
   - `VLLM_PP_LAYER_PARTITION` must place **layer 20 at the start of a pipeline stage** (unless a single trailing stage holds layer 20 through the final layer 39), or cross-stage decoder replay refuses startup (`vllm_overlay/dsv41/model/trim.py`, `vllm_overlay/utils/dsv41_replay_pp.py`). The default `12,8,7,7,6` opens stage 2 at layer 20.
   - `B2_D_B = 6` in `vllm_overlay/dsv41/profile.py` is tuned for `PP = 5` (5 in-flight decode slots + 1 pre-sent slot). If you change `PP_SIZE`, adjust `B2_D_B` (typically `PP_SIZE + 1`) accordingly.
3. **Fixed rank 0 / 1 VRAM utilization overrides**: `vllm_overlay/v1/worker/gpu/dsv41_kvx.py` fixes `KVX_RANK_UTIL = {0: 0.970, 1: 0.975}` for ranks 0 and 1. Changing `GPU_MEM_UTIL` (`--gpu-memory-utilization`) only changes the budget on ranks 2+; edit `KVX_RANK_UTIL` if your ranks 0 or 1 require a different ceiling.
4. **SM80 Humming overlay**: Any SM80 rank checks `humming.transform.DSV41_OVERLAY == "v2"` at startup and requires `humming-kernels == 0.1.19` with `humming_overlay/` applied (handled automatically by `Dockerfile`).
5. **JIT cache persistence**: Mounting `CACHE_DIR` persists Triton, FlashInfer, TileLang, and Humming JIT caches across container rebuilds. Restarting the existing container takes ~3 minutes on our reference 5-GPU workstation; recreating a new container may still recompile upstream `torch_compile_cache` and the inline Engram C helper unless you also persist vLLM's cache directory (`/root/.cache/vllm` / `VLLM_CACHE_ROOT`).
6. **Security**: Both `scripts/serve.sh` and `docker-compose.yml` default to `BIND_HOST=127.0.0.1`. Always set a non-empty `VLLM_API_KEY` (or place behind an authenticated reverse proxy) before setting `BIND_HOST=0.0.0.0` or exposing the port on a network.

---

## License & Acknowledgments

- Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Modified upstream files include file-level modification notices per Apache-2.0 §4(b).
- Built on top of [**vLLM**](https://github.com/vllm-project/vllm) (Apache-2.0, base commit `cf5cea2da37d3dfed27d2e0aa3041c3e553c2d57`, including upstream DeepSeek-V4.1-Flash PR #56201 contributors) and [**Humming Kernels**](https://github.com/vllm-project/humming) (`0.1.19`, Apache-2.0).
- Incorporates and extends foundational SM80 community work (Apache-2.0, derived from vLLM):
  - **Zanooda**'s `deepseek-v4.1-flash-cmp170hx` 17-patch series (incorporating **haosdent**'s SM80 branch)
  - **Morrowmake/vllm-cmp170hx** (`@ 378c37b0`), vendored SM80 sparse-MLA prefill kernel in `vllm_overlay/models/deepseek_v41/ampere/dsv41_kernels/sparse_prefill_mla_pp.py`
- Thanks to the DeepSeek team, vLLM community, Humming contributors, and SM80 community authors for making this possible.
