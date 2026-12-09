# Engine Architecture (`vllm_overlay/dsv41/`)

The API process submits requests to `EngineCore`. Under pipeline parallelism (`PP >= 2`), `EngineCore` drives a **two-channel pipeline runtime (B2)** that schedules prefill/lifecycle micro-batches (**P**) and pure-decode micro-batches (**D**) independently, dispatches them to workers over separate RPC queues, and collects responses by call ID.

## Module Map by Process

Modules below are relative to `vllm_overlay/dsv41/` (installed as `vllm.dsv41.*`):

| Process | Modules | Responsibilities |
|---|---|---|
| Shared | `config.py`, `profile.py` | `config` registers and validates the four diagnostic env vars and emits the boot config digest. `profile` resolves the `PP >= 2` runtime shape, computes channel quotas (`D_A`, `D_B`) and MQ depths, and validates host/worker invariants at startup (including SM80 `humming_overlay` verification). |
| API Server | `frontend/` | `anthropic` guarantees valid thinking blocks for Anthropic API compatibility; `billing` strips volatile client billing headers to preserve prefix cache hit rate; `images` validates multimodal image token counts; `d62` attaches lightweight request-logging metadata. |
| EngineCore | `sched/` | `engine` drives the P/D dual-channel loop and drains before control RPCs; `channels` assigns micro-batch channel, token budgets, and chunk pacing; `admission` manages short-first admission and failed-allocation cleanup; `ram_hooks` integrates SWA tail caching (Route C) and GPU+RAM stitched prefix lookup. |
| EngineCore ↔ Workers | `b2/executor.py` | Executor-side handshake and call-ID response routing (`_B2Router`); worker-side dual-queue busy loop polling P and D channels. |
| EngineCore | `kv/pool.py`, `alloc.py`, `stitch.py`, `stitch_alloc.py` | `pool` extends `BlockPool` with eviction listeners, fences, and pinned blocks; `alloc` implements `PReservePolicy` and `DCursorPolicy` so prefill allocations do not starve decode; `stitch` & `stitch_alloc` perform cross-tier (`GPU ∪ RAM`) prefix lookup and allocation. |
| EngineCore | `kv/tier.py`, `precopy.py`, `counters.py`, `planning.py` | `tier` manages host-RAM block lookup, eviction capture, and reload; `precopy` runs background D2H pre-copy ahead of eviction; `counters` logs periodic tier statistics; `planning` logs which PP rank constrains the shared KV pool size. |
| EngineCore ↔ Workers | `kv/connector.py`, `metadata.py`, `route_c.py` | `connector` plugs `RamTier` / `RamTierWorker` into vLLM's `SimpleCPUOffloadConnector` interface; `metadata` carries per-step transfer descriptors; `route_c` caches sliding-window attention (SWA) tails for layers 0–20 so prefix hits avoid replay. |
| Workers | `b2/worker_mixin.py`, `runner_mixin.py`, `relay_handler.py` | `worker_mixin` handles per-rank VRAM budgeting, memory floor caps, and step dispatch; `runner_mixin` manages micro-batch entry, nested decode execution inside prefill layers, and inter-stage row slicing; `relay_handler` wires per-MB sampled token & draft broadcasts. |
| Workers | `kv/runner_hooks.py`, `worker.py`, `lanes.py` | `runner_hooks` & `worker` issue and fence full-duplex D2H/H2D transfers on dedicated CUDA streams; `lanes` (`PacedCopyBackend`) paces chunked transfers to avoid saturating PCIe during prefill. |
| Workers | `model/trim.py`, `trim_layer.py`, `nest_adapter.py` | `trim` & `trim_layer` implement decoder-side truncation (layers 20+ only compute the trailing 128 rows per chunk); `nest_adapter` saves/restores model state when a decode micro-batch nests between prefill layers. |
| Workers | `model/engram_disk.py`, `engram_staging.py`, `weights_io.py`, `drafter_embed.py` | `engram_disk` & `engram_staging` drive NVMe-backed Engram tables with zero-sync CPU hashing and async H2D (backed by inline C thread pool in `models/deepseek_v41/common/engram_neon.py`); `weights_io` provides non-mmap tensor loading; `drafter_embed` loads DSpark draft embeddings on the final PP stage. |
| Workers | `model/moe_tiles.py`, `dense_w8a8.py` | `moe_tiles` applies SM80/SM120 Humming MoE tile schedules; `dense_w8a8` configures per-rank dense MXFP8 quantization (`W8A8` on SM120, `W8A16` on SM80). |

## Core Transport & Kernel Modules Outside `dsv41/`

| Path (relative to `vllm_overlay/`) | Role |
|---|---|
| `v1/worker/gpu/ce_hop.py`, `v1/worker/gpu/dsv41_ce.py` | Copy-engine inter-stage hidden-state transport through pinned `/dev/shm` rings (replaces NCCL SM-consuming send/recv over PCIe). |
| `v1/worker/gpu/dsv41_shm_relay.py` | Shared-memory ring for sampled token & speculative draft broadcast ordered via CUDA stream memory ops (eliminates resident NCCL relay kernels). |
| `v1/worker/dsv41_b2_nester.py`, `v1/worker/gpu/dsv41_b2_{hop,lanes,unit}.py` | Worker-side nested decode loop (`B2Nester`), dual-lane copy-engine rings, and micro-batch relay bookkeeping. |
| `v1/worker/gpu/dsv41_kvx.py`, `v1/worker/gpu/dsv41_ht.py` | Per-rank KV budgeting (`KVX_RANK_UTIL = {0: 0.970, 1: 0.975}`), PyTorch allocator cap / retry telemetry (`dsv41_kvx`), and decode prologue host-overhead trims (`dsv41_ht`). |
| `models/deepseek_v41/common/ops/dsv41_g12a_gather.py` | Row-parallel compressed-KV dequantize-and-gather kernel for SM80 long-context prefill. |
| `model_executor/layers/dsv41_idx_topk_blocks.py`, `v1/attention/ops/mqa_logits_triton.py` | Block-level top-k pre-filtering, QG=2 sparse indexer kernels, and INT8 prefill indexer. |
| `v1/attention/ops/dsv41_adsb.py` | Query-row-adaptive decode attention launch configuration for SM80. |
| `model_executor/kernels/mhc/tilelang.py`, `model_executor/kernels/linear/mxfp8/dsv41_hum_bmm.py` | SM80 Triton TF32 mHC pre-norm GEMM and SM120/SM80 Humming W8A16 `wo_a` BMM. |
| `renderers/dsv41_token_cache.py` | Segment-level tokenizer cache split on special tokens for long multi-turn agent prompts. |
| `parser/deepseek_v41.py`, `entrypoints/anthropic/serving.py` | Hardened DSML tool-call recovery parser and Anthropic Messages compatibility fixes. |

## Runtime Configuration & Diagnostics

### 1. Registered `DSV41_*` Diagnostics (`vllm.dsv41.config`)

All legacy `DSV41_*` feature switches were folded into the runtime in v2; passing any removed or unknown `DSV41_*` / `DSV4_*` environment variable causes `config.boot_check()` to refuse startup. Only four optional diagnostic variables are registered:

| Environment Variable | Purpose | Default |
|---|---|---|
| `DSV41_REQ_LOG` | Optional JSONL per-request telemetry path (`{pid}` expands per process) | `""` (off) |
| `DSV41_B2_STATS_S` | B2 nester statistics log interval (seconds; `0` disables) | `60.0` |
| `DSV41_KVO_EVICT_LOG_S` | Host RAM tier counter & fence-wait log interval (seconds) | `60.0` |
| `DSV41_KVX_EVICT_S` | GPU block-pool eviction counter log interval (seconds) | `60` |

*Note:* Low-level `VLLM_GLM53_CE_HOP_*` variables still exist inside `v1/worker/gpu/ce_hop.py` for standalone transport diagnostics, though v2 GPU-driven mode constructs `CeConfig` directly in `v1/worker/gpu/dsv41_ce.py` without reading them.

### 2. Host RAM KV Tier Contract (`vllm.dsv41.kv.connector`)

To enable the host RAM KV tier, pass:

```json
{
  "kv_connector": "SimpleCPUOffloadConnector",
  "kv_connector_module_path": "vllm.dsv41.kv.connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "num_cpu_blocks": 104000
  }
}
```

- `num_cpu_blocks` must be a positive integer (identical across all PP ranks).
- Only `kv_offload_backend="cpu"` (default) is supported; the `lazy_offload` key must be omitted (passing it, even as `false`, is refused at boot), and legacy `dsv41_*` extra-config keys are refused.
- Requires `PP >= 2` (`vllm.dsv41.profile.check_host`).

## Upstream Integration Points

All 160 modules in `vllm_overlay/` layer cleanly onto upstream vLLM commit `cf5cea2da37d3dfed27d2e0aa3041c3e553c2d57` with zero deleted upstream files:

- **API / Parser**: `entrypoints/anthropic/serving.py`, `entrypoints/openai/chat_completion/serving.py`, `parser/deepseek_v41.py`, `parser/engine/streaming_parser_engine.py`
- **Scheduler & EngineCore**: `v1/engine/core.py`, `v1/core/sched/scheduler.py`, `v1/core/sched/async_scheduler.py`, `v1/core/kv_cache_planning.py`
- **Executor & Workers**: `v1/executor/multiproc_executor.py`, `v1/worker/gpu_worker.py`, `v1/worker/gpu/model_runner.py`, `v1/worker/gpu/pp_utils.py`, `v1/worker/gpu/kv_connector.py`
- **Model, Spec Decode & Quantization**: `models/deepseek_v41/*`, `v1/worker/gpu/spec_decode/*`, `model_executor/layers/fused_moe/*`, `model_executor/kernels/linear/*`
