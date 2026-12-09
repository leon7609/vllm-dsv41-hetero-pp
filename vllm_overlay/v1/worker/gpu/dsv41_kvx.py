# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 KVX: a larger KV pool.

dsv41 v2: no switches.  S1 and S3 are fixed behaviour (production ran DSV41_KVX_SCRATCH=1 and DSV41_KVX_EMBED_HOST=1);
S2 and MEMFLOOR use fixed production values.

S1  the indexer scratch
    Fixed-size SM80 indexer prefill scratch, allocated once per rank AFTER KV sizing (next to T1's
    copy-engine setup): bf16 K [kmax, D], bf16 Q [max_num_batched_tokens, H, D], fp32 logits [E] and, on the
    rank that owns the candidate writer (L20), fp32 block scores.  The row-chunked SM80 path of
    sparse_attn_indexer.py runs on it: same kernel launches, same row blocks, same top-k indices, but no
    allocation grows with the context any more (prevents the PP2 caching-allocator ratchet).
    Active only on ranks with a full-width indexer (candidate writer or no candidates: L14 on PP1, L20 on
    PP2); elsewhere one "inactive" line.  While active, indexer prefill chunks are bounded to
    max_model_len // compress_ratio compressed columns (exact; the same bound K2 uses), so every chunk fits.
S2  per-rank utilization (0: 0.970, 1: 0.975)
    Per-PP-rank gpu_memory_utilization for the KV budget (ranks not listed keep the global value).  The
    engine core already takes the minimum block count over ranks (kv_cache_utils.get_kv_cache_configs), so a
    larger budget only matters on a binding rank; every rank still allocates pool x its bytes per block.
    Relies on S1 (a larger pool lands on PP2 too, which only fits at 900K without the ratchet).
S3  the embedding table on the host
    The first PP rank's token-embedding table (129,280 x 5,120 bf16 = 1.23 GiB) moves to page-locked host
    memory before memory profiling; rows are read through UVA by the unchanged F.embedding.  On the V2
    runner with multimodal inputs on (vision on: production) the first rank always builds inputs_embeds
    eagerly before the forward and its CUDA graphs are captured on the persistent inputs_embeds buffer, so
    the row gather never runs inside a captured graph; a forward pre-hook counts gathers under capture
    anyway and the count is logged after capture.  Refused when the inputs_embeds path is off.
(S4, the prefix-cache eviction counter, is vllm/v1/core/dsv41_kvx_evict.py: it lives in the scheduler.)

Keep imports light because sparse_attn_indexer.py imports this module.
"""
import math
import time

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

LOGITS_ROW_CHUNK = 64  # original DSV4_LOGITS_ROW_CHUNK


# ---------------------------------------------------------------- S1: fixed-size indexer scratch
SCRATCH = None  # this process's (= PP rank's) active Scratch; set post-KV by scratch_setup()


class Scratch:
    """Fixed buffers for the SM80 row-chunked indexer prefill path (one set per rank, layers run in turn)."""

    def __init__(self, kmax, elems, score_elems, qmax, heads, head_dim, device):
        self.kmax, self.elems, self.qmax = int(kmax), int(elems), int(qmax)
        self.heads, self.head_dim = int(heads), int(head_dim)
        self.k = torch.empty((self.kmax, self.head_dim), dtype=torch.bfloat16, device=device)
        self.q = torch.empty((self.qmax, self.heads, self.head_dim), dtype=torch.bfloat16, device=device)
        self.lg = torch.empty((self.elems,), dtype=torch.float32, device=device)
        self.scores = (
            torch.empty((int(score_elems),), dtype=torch.float32, device=device) if score_elems else None
        )

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.k, self.q, self.lg, self.scores) if t is not None)

    def fits(self, n: int, q: torch.Tensor) -> bool:
        """A chunk with n gathered K rows and query rows q ([M, H, D]) runs on the scratch."""
        return (
            0 < n <= self.kmax
            and q.shape[0] <= self.qmax
            and q.shape[1] == self.heads
            and q.shape[2] == self.head_dim
        )

    def rows(self, n: int, row_chunk: int) -> int:
        """Rows per logits block: today's rule (ROW_CHUNK), capped by the logits buffer.  Setup sizes the buffer to
        ROW_CHUNK x kmax, so for n <= kmax the cap never binds and the row blocks are exactly today's.  (dsv41 v2: the
        T6 / KVX_ROWS budget branch and its ``budget`` argument were deleted; production passed 0.)"""
        step = row_chunk
        return max(1, min(step, self.elems // max(n, 1)))

    def decode(self, q: torch.Tensor, k: torch.Tensor):
        """Q and K to bf16 once per chunk (the same conversion `.to(torch.bfloat16)` does per row block)."""
        qb = self.q[: q.shape[0]]
        qb.copy_(q)
        kb = self.k[: k.shape[0]]
        kb.copy_(k)
        return qb, kb

    def logits(self, rows: int, n: int) -> torch.Tensor:
        return self.lg[: rows * n].view(rows, n)


def score_elems_for(elems: int, qmax: int, cbs: int) -> int:
    """Candidate block scores of one logits block: rows x ceil(n / cbs) <= (rows x n + rows x (cbs - 1)) / cbs
    <= (elems + qmax x (cbs - 1)) / cbs."""
    return (elems + qmax * (cbs - 1)) // cbs + 1


def chunk_cap(max_model_len: int, compress_ratio: int):
    """dsv41 KVX: bound for the indexer prefill chunk's compressed columns while S1 is active on this
    rank (None otherwise).  A single request never exceeds max_model_len // compress_ratio; only steps that
    batch several long contexts are split into more chunks (exact, as with K2)."""
    sc = SCRATCH
    if sc is None:
        return None
    return min(max_model_len // max(compress_ratio, 1), sc.kmax)


def full_width_indexers(model):
    """(name, SparseAttnIndexer) of the indexers that score every column at long context: the candidate
    writer (L20) and indexers without candidates (L2 / L8 / L14).  Candidate readers use the compact path."""
    from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer

    return [
        (name, m)
        for name, m in model.named_modules()
        if isinstance(m, SparseAttnIndexer) and (m.candidate_blocks is None or m.candidate_write)
    ]


def _layer_tag(name: str) -> str:
    import re

    m = re.search(r"layers\.(\d+)\.", name)
    return "L" + m.group(1) if m else name


def scratch_setup(model, vllm_config, device, pp_rank):
    """dsv41 KVX S1: allocate this rank's scratch post-KV (before warm-up / capture) or log inactive."""
    global SCRATCH
    if SCRATCH is not None:
        raise RuntimeError("dsv41 1020 KVX: S1 scratch set up twice")
    row_chunk = LOGITS_ROW_CHUNK
    if vllm_config.parallel_config.decode_context_parallel_size > 1:
        raise RuntimeError("dsv41 1020 KVX: the S1 scratch is refused with decode context parallel")
    from vllm.utils.deep_gemm import is_deep_gemm_supported

    full = full_width_indexers(model)
    if is_deep_gemm_supported() or not full:
        logger.info(
            "dsv41 1020 KVX S1 rank %d: scratch inactive (%s)",
            pp_rank,
            "DeepGEMM indexer path" if full else "no full-width indexer on this rank",
        )
        return None
    if any(m.use_fp4_cache for _, m in full):
        raise RuntimeError("dsv41 1020 KVX: the S1 scratch is refused with the MXFP4 indexer cache")
    if any(m.num_heads is None for _, m in full):
        raise RuntimeError("dsv41 1020 KVX: the S1 scratch needs SparseAttnIndexer.num_heads (only DSV4.1 passes it)")
    heads = {int(m.num_heads) for _, m in full}
    dims = {int(m.head_dim) for _, m in full}
    if len(heads) != 1 or len(dims) != 1:
        raise RuntimeError("dsv41 1020 KVX: full-width indexers disagree on heads / head_dim: %s %s" % (heads, dims))
    kmax = max(int(m.max_model_len) for _, m in full)  # compressed columns: max_model_len // ratio
    # v2: T6 (DSV41_INDEXER_LOGITS_ELEMS) was not ported; upstream's logits budget is VLLM_SPARSE_INDEXER_MAX_LOGITS_MB.
    budget = 0
    elems = row_chunk * kmax
    qmax = int(vllm_config.scheduler_config.max_num_batched_tokens)
    writers = [m for _, m in full if m.candidate_write]
    score_elems = 0
    if writers:
        cbs = int(writers[0].candidate_block_size)
        if cbs <= 0 or any(int(m.candidate_block_size) != cbs for m in writers):
            raise RuntimeError("dsv41 1020 KVX: candidate writers disagree on candidate_block_size")
        score_elems = score_elems_for(elems, qmax, cbs)
    free0 = torch.cuda.mem_get_info(device)[0]
    SCRATCH = Scratch(kmax, elems, score_elems, qmax, heads.pop(), dims.pop(), device)
    free1 = torch.cuda.mem_get_info(device)[0]
    logger.info(
        "dsv41 1020 KVX S1 rank %d: scratch active for %s: K [%d, %d] bf16, Q [%d, %d, %d] bf16, logits %d "
        "fp32 (row floor %d, T6 budget %d), scores %d fp32 = %.1f MiB post-KV (device free %.0f -> %.0f "
        "MiB); prefill chunks capped at %d compressed columns",
        pp_rank,
        ",".join(_layer_tag(name) for name, _ in full),
        SCRATCH.kmax,
        SCRATCH.head_dim,
        SCRATCH.qmax,
        SCRATCH.heads,
        SCRATCH.head_dim,
        SCRATCH.elems,
        row_chunk,
        budget,
        int(score_elems),
        SCRATCH.nbytes() / 2**20,
        free0 / 2**20,
        free1 / 2**20,
        SCRATCH.kmax,
    )
    return SCRATCH


# ---------------------------------------------------------------- S2: per-rank KV budget
KVX_RANK_UTIL = {0: 0.970, 1: 0.975}  # original DSV41_KVX_RANK_UTIL


def apply_rank_util(
    cache_config, init_snapshot, requested: int, pp_rank: int, external_weight_memory: int = 0
) -> int:
    """dsv41 KVX S2: this rank's requested memory (bytes) under the fixed utilization table.

    v2: also called from Worker._resolve_requested_memory (upstream re-derives the budget after a disk
    fallback / disable_extensible_kv_cache), with the externally held weights' bytes taken off as request_memory does.
    dsv41 v2: the refusals of --kv-cache-memory, --num-gpu-blocks-override, VLLM_ENABLE_STARTUP_PLAN and the
    extensible KV cache moved to profile.check_host.
    """
    glob = float(cache_config.resolved_gpu_memory_utilization)
    util = KVX_RANK_UTIL.get(pp_rank, glob)
    new = math.ceil(init_snapshot.total_memory * util) - int(external_weight_memory)
    if init_snapshot.free_memory < new or new <= 0:
        raise ValueError(
            "dsv41 1020 KVX: free memory on rank %d (%.2f / %.2f GiB) at startup is below the per-rank "
            "utilization %.4f (%.2f GiB)"
            % (pp_rank, init_snapshot.free_memory / 2**30, init_snapshot.total_memory / 2**30, util, new / 2**30)
        )
    logger.info(
        "dsv41 1020 KVX S2 rank %d: gpu_memory_utilization %.4f (%s; global %.4f): requested %.3f GiB of %.3f "
        "GiB (%+.3f GiB vs global), %.3f GiB left outside the request",
        pp_rank,
        util,
        "per-rank override" if pp_rank in KVX_RANK_UTIL else "global",
        glob,
        new / 2**30,
        init_snapshot.total_memory / 2**30,
        (new - requested) / 2**30,
        (init_snapshot.total_memory - new) / 2**30,
    )
    return new


# ---------------------------------------------------------------- S3: embedding table on the host
K3 = {"calls": 0, "captured": 0, "bytes": 0, "host": None}  # "host": the page-locked table, held for the process


def _pinned_exact(shape, dtype):
    """A CPU tensor page-locked at its exact size (cudaHostRegister), as Engram's cpu storage does; never
    unregistered (it lives for the process).  UVA-addressable: get_cuda_view_from_cpu_tensor works on it."""
    t = torch.empty(shape, dtype=dtype, device="cpu")
    nbytes = t.numel() * t.element_size()
    if nbytes:
        err = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), nbytes, 0)
        if int(err) != 0:
            raise RuntimeError("dsv41 1020 KVX: cudaHostRegister of %.2f GiB failed with %s" % (nbytes / 2**30, err))
    assert t.is_pinned()
    return t


def _k3_guard(module, args):
    K3["calls"] += 1
    if torch.cuda.is_current_stream_capturing():
        K3["captured"] += 1


def embedding_module(model):
    """The one token-embedding table of the target model on this rank, or None."""
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

    found = [
        (name, m)
        for name, m in model.named_modules()
        if isinstance(m, VocabParallelEmbedding)
        and not isinstance(m, ParallelLMHead)
        and name.split(".")[-1] == "embed_tokens"
    ]
    if len(found) > 1:
        raise RuntimeError("dsv41 1020 KVX: K3 found %d token-embedding tables: %s" % (len(found), [n for n, _ in found]))
    return found[0] if found else None


def k3_refusals(worker, tp_size: int, found, uva: bool) -> list:
    """Why S3 cannot run on this (first) rank; empty when it can."""
    bad = []
    if tp_size != 1:
        bad.append("TP > 1")
    if worker.vllm_config.model_config.enable_sleep_mode:  # dsv41 KVX: a ModelConfig field
        bad.append("sleep mode")
    if worker.vllm_config.weight_transfer_config is not None:
        bad.append("weight transfer")
    if not getattr(worker.model_runner, "uses_inputs_embeds", False):
        bad.append("the first rank does not build inputs_embeds (vision off): the row gather would run in graphs")
    if not uva:
        bad.append("UVA unavailable")
    if found is None:
        bad.append("no embed_tokens table on the first rank")
        return bad
    _, emb = found
    w = emb.weight
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    if not isinstance(emb.quant_method, UnquantizedEmbeddingMethod):
        bad.append("quantized embedding (%s)" % type(emb.quant_method).__name__)
    if w.dim() != 2 or w.dtype != torch.bfloat16 or w.device.type != "cuda" or not w.is_contiguous():
        bad.append("not a contiguous 2-D bf16 CUDA table (%s %s %s)" % (w.dtype, tuple(w.shape), w.device))
    if getattr(w, "_vllm_is_uva_offloaded", False):
        bad.append("table already UVA-offloaded")
    return bad


def k3_move(emb, device) -> tuple:
    """Copy the table into page-locked host memory, point the parameter at its UVA view, release the device
    copy.  Returns (bytes, device free before, device free after)."""
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    w = emb.weight
    nbytes = w.numel() * w.element_size()
    torch.cuda.synchronize(device)
    free0 = torch.cuda.mem_get_info(device)[0]
    host = _pinned_exact(tuple(w.shape), w.dtype)
    host.copy_(w.data)
    view = get_accelerator_view_from_cpu_tensor(host)
    if view.device != w.device:
        raise RuntimeError("dsv41 1020 KVX: K3 UVA view is on %s, the table on %s" % (view.device, w.device))
    if not (torch.equal(view[:1], w.data[:1]) and torch.equal(view[-1:], w.data[-1:])):
        raise RuntimeError("dsv41 1020 KVX: K3 UVA view differs from the device table")
    w.data = view
    w._vllm_is_uva_offloaded = True
    K3["host"] = host  # the UVA view's storage; never freed or unregistered while the process lives
    del view, host
    import gc

    gc.collect()
    torch.accelerator.empty_cache()
    free1 = torch.cuda.mem_get_info(device)[0]
    K3["bytes"] = nbytes
    emb.register_forward_pre_hook(_k3_guard)
    return nbytes, free0, free1


def k3_setup(worker):
    """dsv41 KVX S3: move the first rank's embedding table to pinned host memory (before profiling)."""
    from vllm.distributed import get_pp_group, get_tp_group

    pp = get_pp_group()
    if not pp.is_first_rank:
        logger.info("dsv41 1020 KVX S3 rank %d: no token embedding on this rank (inactive)", pp.rank_in_group)
        return
    from vllm.utils.platform_utils import is_uva_available

    found = embedding_module(worker.model_runner.model)
    bad = k3_refusals(worker, get_tp_group().world_size, found, is_uva_available())
    if bad:
        raise RuntimeError("dsv41 1020 KVX: S3 (the embedding table on the host) refused: " + "; ".join(bad))
    name, emb = found
    nbytes, free0, free1 = k3_move(emb, worker.device)
    logger.info(
        "dsv41 1020 KVX S3 rank %d: %s [%d, %d] bf16 (%.3f GiB) moved to page-locked host memory, rows read "
        "through UVA; device free %.0f -> %.0f MiB (%+.0f MiB)",
        pp.rank_in_group,
        name,
        emb.weight.shape[0],
        emb.weight.shape[1],
        nbytes / 2**30,
        free0 / 2**20,
        free1 / 2**20,
        (free1 - free0) / 2**20,
    )


def k3_report(stage: str) -> None:
    """dsv41 KVX S3: gathers so far and how many ran under CUDA-graph capture (must be 0)."""
    if not K3["bytes"]:
        return
    if K3["captured"]:
        raise RuntimeError(
            "dsv41 1020 KVX S3 %s: %d of %d embedding gathers ran under CUDA-graph capture; "
            "a replay would read stale host memory into the persistent inputs_embeds"
            % (stage, K3["captured"], K3["calls"])
        )
    logger.info("dsv41 1020 KVX S3 %s: %d embedding gathers, 0 under CUDA-graph capture", stage, K3["calls"])


# ---------------------------------------------------------------- MEMFLOOR
# Guard against driver-side OOMs during lazy kernel module loads (cuModuleLoadData) when the PyTorch caching
# allocator holds nearly all free VRAM.  PyTorch recovers from its own failed cudaMalloc by freeing cached blocks
# and retrying, whereas a driver-side allocation has no such
# path.  The floor keeps the caching allocator's reservation below "device total - everything else - floor", so any
# driver-side allocation (humming / Triton modules, cuBLAS, NCCL) finds >= floor free; the allocator meets its cap the
# way it meets a failed cudaMalloc.  Re-evaluated every period: driver-side growth lowers the cap, the floor stays.
def _memfloor_cap(total: int, free: int, reserved: int, allocated: int, floor: int) -> tuple[int, int, bool]:
    """(cap, non_torch, clamped): the allocator may reserve cap bytes; never below the live set + 64 MiB."""
    non_torch = max(0, total - free - reserved)
    cap = total - non_torch - floor
    low = allocated + (64 << 20)
    return (max(cap, low), non_torch, cap < low)


MEMFLOOR_PERIOD_S = 30  # dsv41 v2: was DSV41_MEM_FLOOR_S (unset in production: 30)


class MemFloor:
    """dsv41 MEMFLOOR: fixed allocator floor, applied after warm-up, then every
    MEMFLOOR_PERIOD_S seconds from the execute paths (host-side queries only, no device sync)."""

    def __init__(self, floor_mb: int, period_s: int, pp_rank: int, device):
        self.floor = int(floor_mb) << 20
        self.period, self.rank, self.device = float(period_s), pp_rank, device
        self.next = 0.0
        self.cap = None
        self.updates = 0

    def apply(self, why: str) -> None:
        free, total = torch.cuda.mem_get_info(self.device)
        props_total = int(torch.cuda.get_device_properties(self.device).total_memory)
        reserved = torch.cuda.memory_reserved(self.device)
        allocated = torch.cuda.memory_allocated(self.device)
        cap, non_torch, clamped = _memfloor_cap(total, free, reserved, allocated, self.floor)
        if self.cap is not None and abs(cap - self.cap) < (2 << 20):
            return
        # The allocator scales the fraction by its own idea of the device total; divide by the larger of the two
        # totals so the effective cap is never above the intended one.
        frac = min(1.0, cap / float(max(total, props_total)))
        torch.cuda.set_per_process_memory_fraction(frac, self.device)
        first, prev = self.cap is None, self.cap
        self.cap = cap
        self.updates += 1
        if first or clamped or abs(cap - (prev or 0)) >= (16 << 20):
            (logger.warning if clamped else logger.info)(
                "dsv41 1107 MEMFLOOR rank %d (%s): total %d MiB (props %d), non-torch %d MiB, reserved %d MiB, "
                "allocated %d MiB, free %d MiB -> allocator cap %d MiB (fraction %.6f), floor %d MiB%s",
                self.rank, why, total >> 20, props_total >> 20, non_torch >> 20, reserved >> 20, allocated >> 20,
                free >> 20, cap >> 20, frac, self.floor >> 20,
                " -- CLAMPED to the live set + 64 MiB (the floor is not met)" if clamped else "",
            )

    def log_alloc(self, why: str) -> None:
        """Always-on allocator diagnostic (host-side query, no device sync):
        records PyTorch caching-allocator num_alloc_retries, num_ooms, peak/current
        reserved & allocated MiB, and the current MEMFLOOR cap."""
        stats_fn = getattr(torch.cuda, "memory_stats", None)
        if stats_fn is None:
            return
        try:
            st = stats_fn(self.device)
            retries = int(st.get("num_alloc_retries", 0))
            ooms = int(st.get("num_ooms", 0))
            max_res = int(st.get("reserved_bytes.all.peak", 0))
            cur_res = int(st.get("reserved_bytes.all.current", 0))
            max_alloc = int(st.get("allocated_bytes.all.peak", 0))
            cur_alloc = int(st.get("allocated_bytes.all.current", 0))
            cap_mib = -1 if self.cap is None else (self.cap >> 20)
            (logger.warning if (retries > 0 or ooms > 0) else logger.info)(
                "dsv41 1130 ALLOC rank %d (%s): num_alloc_retries=%d num_ooms=%d "
                "max_reserved=%d MiB reserved=%d MiB max_allocated=%d MiB allocated=%d MiB cap=%d MiB",
                self.rank, why, retries, ooms,
                max_res >> 20, cur_res >> 20, max_alloc >> 20, cur_alloc >> 20, cap_mib,
            )
        except Exception:
            logger.exception("dsv41 1130 ALLOC rank %d (%s): memory_stats query failed", self.rank, why)

    def tick(self) -> None:
        now = time.monotonic()
        if now < self.next:
            return
        self.next = now + self.period
        try:
            self.apply("tick")
        except Exception:  # never take the engine down from here; the cap set last stays in force
            self.next = float("inf")
            logger.exception("dsv41 1107 MEMFLOOR rank %d: re-evaluation failed; cap left at %s MiB, no more ticks",
                             self.rank, None if self.cap is None else self.cap >> 20)
            return
        self.log_alloc("tick")


MEM_FLOOR_MB = 128  # original DSV41_MEM_FLOOR_MB


def memfloor_setup(pp_rank: int, device):
    mf = MemFloor(MEM_FLOOR_MB, MEMFLOOR_PERIOD_S, pp_rank, device)
    try:
        mf.apply("after warm-up")
    except Exception:  # a CUDA-side surprise must not kill the boot: no floor, no boot line (mem_boot then fails)
        logger.exception("dsv41 1107 MEMFLOOR rank %d: setup failed; running WITHOUT the floor", pp_rank)
        return None
    mf.log_alloc("after warm-up")
    return mf
