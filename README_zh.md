<div align="center">

# vllm-dsv41-hetero-pp

**面向 DeepSeek-V4.1-Flash 的异构多卡（SM120 + SM80）流水线并行 vLLM 定制层**

*无 NVLink · 无 P2P · 单机 352 GB 异构显存 · 10K+ tok/s 冷 Prefill · 每周 250 亿输入 Token*

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![vLLM Base](https://img.shields.io/badge/vLLM_Base-cf5cea2_%28v0.34%29-informational)](https://github.com/vllm-project/vllm)
[![Humming](https://img.shields.io/badge/humming--kernels-0.1.19-informational)](https://github.com/vllm-project/humming)
[![Hardware](https://img.shields.io/badge/Pipeline-SM120_%2B_4x_SM80_%28PP%3D5%29-success)](#参考硬件与实测结果)

[**English**](README.md) | **简体中文**

[架构说明](docs/ARCHITECTURE.md) · [Humming 覆盖件](humming_overlay/README.md) · [完整技术复盘 (中文)](docs/RETRO_ZH.md) · [Retrospective (EN)](docs/RETRO_EN.md)

</div>

---

## 项目背景

跑满血版 **DeepSeek-V4.1-Flash**（100 万上下文、视觉全开、3 层 DSpark 投机解码、189 GB 磁盘 Engram 表）在单卡上很容易撞显存墙，而整机 8×H100 / B200 成本过高。

本仓库开源我们生产稳定运行的 **`v2r6f` vLLM 定制覆盖层**：在单台工作站里用 **1× RTX PRO 6000（Blackwell SM120，96 GB）** 混搭 **4× CMP 170HX / GA100（Ampere SM80，每张按 64 GB / 70 SM 配置）**，在**无 NVLink、无 P2P**（级间 PCIe 约 1.6 GB/s）条件下跑五级流水线，相比 9 月首发基线将速度与负载能力提升 **2–3 倍**，且**输出质量零损失**。

### 核心亮点

1. **异构混搭打破显存墙** — Blackwell（96 GB）+ 4× GA100（各 64 GB）拼出 **352 GB 异构显存** + 104K 主机内存 KV 块 + NVMe 磁盘 Engram，在单台工作站内同时装下 100 万上下文、视觉与 **572 万 token 显存 KV 池**。
2. **无 NVLink 照样突破 10K tok/s 长文 Prefill** — 在 1.6 GB/s PCIe 级间带宽下，将 128K 冷 prefill 从 5,064 提升到 **10,714 tok/s（2.1×）**，100 万 token 冷提示首字从 311 秒压缩到 **104 秒（3.0×）**。
3. **生产级高负载且质量零妥协** — 实跑 **8 个重度编程 Agent 并发**（平均每请求输入 18.6 万 token），8 路满座聚合解码 **~560 tok/s**，每周处理 **250 亿输入 token**（97.8% 前缀缓存命中，下一轮首字约 0.7 秒）、**1.3 亿输出 token**，单日最高 **30,512 次请求**；**GPQA Diamond 93.4%**（NVIDIA 官方参照 92.8）。

> **上游基线：** [`vllm/vllm-openai:nightly-cf5cea2da37d3dfed27d2e0aa3041c3e553c2d57`](https://github.com/vllm-project/vllm)（v0.34 分支点）+ [`humming-kernels` 0.1.19](https://github.com/vllm-project/humming)。  
> **仓库范围：** 从最终生产版 `v2r6f` 按现状导出（**160** 个修改/新增的 `vllm/` 模块 + **5** 个 `humming_overlay/` 文件 + **8** 个单元测试文件），不包含模型权重。

---

## 系统架构总览

```mermaid
flowchart LR
    API["API 服务与 B2 引擎核心<br/>P（Prefill）+ D（Decode）双通道调度<br/>分段分词缓存 · GPU ∪ RAM 拼接查找"]
    S0["PP0 · RTX PRO 6000 (SM120, 96 GB)<br/>第 0–11 层 · 词嵌入 · 视觉 · 磁盘 Engram"]
    S1["PP1 · GA100 / CMP 170HX (SM80, 64 GB)<br/>第 12–19 层 · 滑窗尾巴缓存"]
    S2["PP2 · GA100 / CMP 170HX (SM80, 64 GB)<br/>第 20–26 层 · 解码截断起点 (L20)"]
    S3["PP3 · GA100 / CMP 170HX (SM80, 64 GB)<br/>第 27–33 层"]
    S4["PP4 · GA100 / CMP 170HX (SM80, 64 GB)<br/>第 34–39 层 · DSpark 草稿 · 采样"]
    RAM["主机内存二级 KV 缓存 (104K 块)<br/>双流全双工 D2H/H2D · 分片限速拷贝"]
    NVME["NVMe 磁盘 Engram 表 (189 GB)<br/>主机免同步哈希 · 常驻 C 线程池"]

    API --> S0
    S0 -->|"拷贝引擎 /dev/shm 环"| S1
    S1 -->|"拷贝引擎 /dev/shm 环"| S2
    S2 -->|"拷贝引擎 /dev/shm 环"| S3
    S3 -->|"拷贝引擎 /dev/shm 环"| S4
    S4 -.->|"CUDA 流有序共享内存采样中继"| S0
    NVME --> S0
    RAM <--> S0
    RAM <--> S1
    RAM <--> S2
    RAM <--> S3
    RAM <--> S4
```

---

## 参考硬件与实测结果

参考机器为单台工作站：**1× RTX PRO 6000（Blackwell 96 GB）+ 4× CMP 170HX（GA100，按 64 GB / 70 SM 配置）= 352 GB 异构显存**，Ryzen 9950X + 128 GB 内存 + 单块 NVMe（存放 189 GB Engram 表），卡间无 NVLink、无 P2P（PCIe 约 1.6 GB/s）。DeepSeek-V4.1-Flash 开满 **100 万上下文 + 视觉 + 3 层 DSpark 投机解码**：

| 指标 | 9 月首发基线 | 最终版 (`v2r6f`) | 提升 |
|---|---:|---:|---:|
| **100 万 token 冷提示首字 (TTFT)**（同脚本） | 311 秒 | **104 秒** | **3.0×** |
| **12.8 万 token 冷 prefill**（同脚本） | 5,064 tok/s | **10,714 tok/s** | **2.1×** |
| **4 路并发聚合解码**（32K，同脚本） | 167 tok/s | **375 tok/s** | **2.2×** |
| **满座聚合解码** | ~214 tok/s（6 座合成） | **~560 tok/s**（8 座生产实测*） | **2.6×** |
| **单人代码解码** | 90–107 tok/s | **~143 tok/s**（普通文本 ~120） | **1.3–1.6×** |
| **显存 KV 缓存池**（另加 104K 主机内存块） | 421 万 token | **572 万 token** | **+36%** |
| **GPQA Diamond**（NVIDIA 官方参照 92.8） | — | **93.4%** | 质量不变 |
| **超长文检索**（10 万–90 万 token） | — | **31 / 32** | 质量不变 |

*\*9 月 214 tok/s 为 6 座合成并发测试，最终版 ~560 tok/s 为 8 座真实生产观察。*

---

## 六条优化线与源码对照

| # | 优化方向 | 核心做法 | 代码位置 |
|---|---|---|---|
| **1** | **无 NVLink 卡间传输** | 去掉占 SM 的 NCCL 级间收发，改用 GPU 拷贝引擎 + 锁页 `/dev/shm` 环；采样广播改走流有序共享内存环；长 prefill 拷贝与计算重叠。 | `vllm_overlay/v1/worker/gpu/ce_hop.py`、`vllm_overlay/v1/worker/gpu/dsv41_ce.py`、`vllm_overlay/v1/worker/gpu/dsv41_shm_relay.py` |
| **2** | **双通道并发嵌套 (B2)** | 在长 prefill（**P**）的层间给等待请求插播纯解码（**D**）微批；短请求优先准入；消除隐藏的 300 ms 解码空等（卡顿 −77%，首字 p99 93 s → 13 s）。 | `vllm_overlay/dsv41/sched/`、`vllm_overlay/dsv41/b2/`、`vllm_overlay/v1/worker/dsv41_b2_nester.py` |
| **3** | **SM80 (GA100) / SM120 算子** | 定制 SM80 W4A8 MoE 整 4 位重排 + 免分支 `prmt`/`IADD3` 反量化（$2^{32}$ 输入逐位一致）+ PosNeg 解码双 MMA；SM120 有序确定性 stream-K；Triton TF32 mHC 矩阵乘（5×）；按行数选配解码注意力；W8A16 `wo_a`。 | `humming_overlay/`、`vllm_overlay/dsv41/model/moe_tiles.py`、`vllm_overlay/v1/attention/ops/dsv41_adsb.py`、`vllm_overlay/model_executor/kernels/mhc/tilelang.py`、`vllm_overlay/model_executor/kernels/linear/mxfp8/dsv41_hum_bmm.py` |
| **4** | **长上下文 Prefill（破 10K tok/s）** | SM80 压缩 KV 按行并行解压聚合；top-k 前按块预筛；QG=2 与 INT8 稀疏索引；磁盘 Engram 主机哈希 + 常驻 C 线程池免同步异步 H2D。 | `vllm_overlay/models/deepseek_v41/common/ops/dsv41_g12a_gather.py`、`vllm_overlay/models/deepseek_v41/common/engram_neon.py`、`vllm_overlay/model_executor/layers/dsv41_idx_topk_blocks.py`、`vllm_overlay/v1/attention/ops/mqa_logits_triton.py` |
| **5** | **三层 KV 缓存与显存管理** | 572 万 token 显存池 + 双流全双工主机内存二级缓存（显存 ∪ 内存拼接查找）+ 第 0–20 层滑窗尾巴缓存（路线 C）；分词分段缓存；拆小 SM120 临时张量与分配器重试监测。 | `vllm_overlay/dsv41/kv/`、`vllm_overlay/dsv41/frontend/billing.py`、`vllm_overlay/renderers/dsv41_token_cache.py`、`vllm_overlay/v1/worker/gpu/dsv41_kvx.py` |
| **6** | **解码步长与解析器加固** | 第 20 层起解码器侧截断（每块只算后 128 行）；概率草稿采样（约 3.72 tok/步）与融合 Markov 采样内核；DSML 工具调用恢复解析器修复。 | `vllm_overlay/dsv41/model/trim.py`、`vllm_overlay/v1/worker/gpu/spec_decode/`、`vllm_overlay/parser/deepseek_v41.py` |

---

## 仓库目录结构

```text
vllm-dsv41-hetero-pp/
├── Dockerfile              # 基于 vLLM nightly cf5cea2 叠加 vllm_overlay/ 与 humming_overlay/
├── docker-compose.yml      # 参数化 Compose 部署模板（默认仅绑定 127.0.0.1）
├── scripts/
│   ├── build.sh            # 校验 humming MANIFEST MD5、构建镜像并做 CPU 导入自检
│   └── serve.sh            # 参数化 docker run 启动脚本（与生产 v2r6f 启动参数一致）
├── vllm_overlay/           # 160 个修改/新增的 vLLM 模块（相对上游零删除）
├── humming_overlay/        # 5 个修改的 humming-kernels 0.1.19 文件 + MANIFEST + README
├── tests/                  # 8 个解析器 / Anthropic / 分词器 / CUDA 单元测试
├── docs/
│   ├── ARCHITECTURE.md     # 进程模块对照、启动校验、诊断变量与主机内存 KV 契约
│   ├── RETRO_ZH.md         # 80 天完整技术复盘（中文）
│   └── RETRO_EN.md         # 80 天完整技术复盘（英文）
├── LICENSE                 # Apache License 2.0
└── NOTICE                  # 上游与社区 Apache-2.0 归属声明
```

---

## 快速开始

### 1. 构建镜像

`Dockerfile` 直接基于官方 vLLM nightly 镜像叠加 `vllm_overlay/` 与 `humming_overlay/`，构建过程无需重新编译 vLLM C++ 扩展：

```bash
bash scripts/build.sh
# 或直接构建：
docker build -t vllm-dsv41-hetero-pp:v2r6f .
```

> **提示：** 上游 Docker Hub 的旧 nightly 标签日后可能被清理，建议拉取并构建完成后在本地留存基础镜像摘要或副本。

### 2. 启动服务

```bash
export MODEL_DIR=/path/to/DeepSeek-V4.1-Flash
export CACHE_DIR=/path/to/jit_cache
export VLLM_API_KEY="your-secret-api-key"   # 绑定非 127.0.0.1 地址前务必配置
export BIND_HOST="127.0.0.1"
export PORT="8000"

# 按自己各卡显存比例调整可见设备与层划分：
export NVIDIA_VISIBLE_DEVICES="0,1,2,3,4"
export PP_SIZE="5"
export PP_PARTITION="12,8,7,7,6"

bash scripts/serve.sh
```

也可以使用参数化的 [`docker-compose.yml`](docker-compose.yml)（与 `serve.sh` 共享相同的默认变量——包括 `BIND_HOST=127.0.0.1`、`ENGRAM_DISK_THREADS=32`、`NUM_CPU_BLOCKS=104000`、`HF_HUB_OFFLINE=1`；仅重启策略设为 `unless-stopped`，而 `serve.sh` 为 `--restart=no`）：

```bash
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash VLLM_API_KEY="your-secret-api-key" docker compose up -d
```

### 3. 运行单元测试

`tests/` 目录（8 个文件）包含解析器、Anthropic 适配、分词器与 CUDA 测试，依赖上游 vLLM 的测试底座与夹具（`conftest.py`、`replay_harness`、`FakeHfTokenizer`）。如需运行，请将 `vllm_overlay/` 与 `tests/` 叠加到上游 vLLM `cf5cea2da37d3dfed27d2e0aa3041c3e553c2d57` 源码检出中，并在装好测试依赖的环境里执行 `pytest`。

---

## 硬件边界与适配说明

移植到不同硬件前请注意以下约束：

1. **仅面向单机流水线并行（`PP >= 2`, `TP = 1`）**：B2 双通道调度、拷贝引擎级间传输和主机内存 KV 层依赖 `PP >= 2`、`TP = 1`。`vllm_overlay/dsv41/profile.py` 会在启动时强制检查 `CUDA_DEVICE_MAX_CONNECTIONS=32`、`--no-enable-extensible-kv-cache` 与 `VLLM_PP_LAYER_PARTITION`。
2. **第 20 层切分约束与 PP=5 常量**：
   - 调整 `VLLM_PP_LAYER_PARTITION` 时，**第 20 层必须落在某一级的开头**（除非最后一级单独包揽第 20–39 全部尾层），否则跨级 replay 会拒收（见 `vllm_overlay/dsv41/model/trim.py` 与 `vllm_overlay/utils/dsv41_replay_pp.py`）。默认的 `12,8,7,7,6` 恰好让第 2 级从第 20 层开始。
   - `vllm_overlay/dsv41/profile.py` 中的 `B2_D_B = 6` 是按 `PP = 5`（5 个在途解码槽 + 1 个预发送槽）调优的。如改用其他卡数，请相应调整 `B2_D_B`（一般为 `PP_SIZE + 1`）。
3. **rank 0 / 1 固定显存利用率覆盖**：`vllm_overlay/v1/worker/gpu/dsv41_kvx.py` 对 rank 0 / 1 固定使用了 `KVX_RANK_UTIL = {0: 0.970, 1: 0.975}`；调低 `GPU_MEM_UTIL`（`--gpu-memory-utilization`）只影响 rank 2 及以后，如需调整前两张卡的显存上限请直接修改 `KVX_RANK_UTIL`。
4. **SM80 Humming 覆盖件**：SM80 卡启动时会校验 `humming.transform.DSV41_OVERLAY == "v2"`，并依赖 `humming-kernels == 0.1.19` 叠加 `humming_overlay/`（`Dockerfile` 已自动完成并恢复头文件时间戳）。
5. **JIT 缓存持久化范围**：挂载 `CACHE_DIR` 可持久化 Triton / FlashInfer / TileLang / Humming 缓存；在参考 5 卡工作站上**重启已有容器**约 3 分钟就绪。若**删除并重建新容器**，上游 `torch_compile_cache` 和内嵌 Engram C 动态库默认位于容器内 vLLM 缓存目录，除非额外挂载 `/root/.cache/vllm`（`VLLM_CACHE_ROOT`），否则仍会触发相应重编译。
6. **安全提醒**：`scripts/serve.sh` 与 `docker-compose.yml` 均默认绑定 `BIND_HOST=127.0.0.1`。若改为 `0.0.0.0` 或对外暴露端口，务必先设置非空 `VLLM_API_KEY` 或前置鉴权网关。

---

## 许可与致谢

- 本仓库按 **Apache License 2.0** 开源（见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)）；修改过的上游文件均已按 Apache-2.0 第 4(b) 条在文件头标注修改声明。
- 基于 [**vLLM**](https://github.com/vllm-project/vllm)（Apache-2.0，上游提交 `cf5cea2da37d3dfed27d2e0aa3041c3e553c2d57`，含上游 DeepSeek-V4.1-Flash PR #56201 贡献）与 [**Humming Kernels**](https://github.com/vllm-project/humming)（`0.1.19`，Apache-2.0）。
- 包含并扩展了以下社区开源基础工作（Apache-2.0，衍生自 vLLM）：
  - **Zanooda** 的 `deepseek-v4.1-flash-cmp170hx` 17 补丁系列（含 **haosdent** 的 SM80 支持分支）
  - **Morrowmake/vllm-cmp170hx**（`@ 378c37b0`），SM80 稀疏 MLA prefill 内核（见 `vllm_overlay/models/deepseek_v41/ampere/dsv41_kernels/sparse_prefill_mla_pp.py`）
- 感谢 DeepSeek 团队、vLLM 社区、Humming 贡献者以及上述 SM80 社区作者的开源基础工作。
