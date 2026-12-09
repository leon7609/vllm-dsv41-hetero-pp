# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 profile: the runtime shape and the boot checks.

Pipeline parallelism >= 2 is the two-channel pipeline runtime (B2): no switch.  ``resolve(vllm_config)`` records
the shape once per process; ``pipeline()`` answers it and fails before that rather than guess.  The conditions the
runtime needs are checked here, in one place, and an unmet one refuses the boot (all of them listed); nothing falls
back to another path:
  check_host(vllm_config)               the engine process, pipeline shape only: the executor calls it before it
                                        spawns any worker, Scheduler.__init__ again; it logs its line once per process;
  check_worker(vllm_config, rank=, device=)   each worker once its device is up.
Shape-independent: on an sm80 rank the humming overlay must be in the image.

Reads only non-DSV4 environment names (upstream's / CUDA's / torch's).
"""
import os
import threading

RAM_TIER_CLASS = "SimpleCPUOffloadConnector"
RAM_TIER_MODULE = "vllm.dsv41.kv.connector"
OVERLAY_MARK = "v2"  # humming.transform.DSV41_OVERLAY of the overlay this tree's MoE path was built against
B2_D_B = 6  # dsv41 neon: PP=5 + 1-ahead oldest-cohort PRESEND slot (was 5)
B2_PACE_MIN = 256  # original DSV41_B2_PACE_MIN: minimum P size for nesting
REFUSED = "dsv41 v2 profile refused: "
KV_TRANSFER_CONFIG = (
    '--kv-transfer-config \'{"kv_connector":"%s","kv_connector_module_path":"%s","kv_role":"kv_both",'
    '"kv_connector_extra_config":{"num_cpu_blocks":<N>}}\'' % (RAM_TIER_CLASS, RAM_TIER_MODULE)
)

_lock = threading.Lock()
_pipeline: bool | None = None
_host_logged = False  # check_host's line is logged once per process (every call still checks)


def resolve(vllm_config) -> bool:
    """This process's runtime shape: pipeline_parallel_size >= 2.  May be called again; a different answer raises."""
    global _pipeline
    value = int(vllm_config.parallel_config.pipeline_parallel_size) >= 2
    with _lock:
        if _pipeline is None:
            _pipeline = value
        elif _pipeline != value:
            raise RuntimeError(
                "dsv41 v2 profile: this process resolved pipeline=%s before, now pipeline=%s (pipeline_parallel_size "
                "%d)" % (_pipeline, value, vllm_config.parallel_config.pipeline_parallel_size)
            )
    return value


def pipeline() -> bool:
    """True = the two-channel pipeline runtime.  Raises before ``resolve()`` (never guesses)."""
    value = _pipeline
    if value is None:
        raise RuntimeError("dsv41 v2 profile: pipeline() before profile.resolve(vllm_config) in this process")
    return value


def set_for_tests(value: bool | None) -> None:
    """Tests only: set (True / False) or forget (None) the resolved shape; None also forgets that check_host logged."""
    global _pipeline, _host_logged
    with _lock:
        _pipeline = value
        if value is None:
            _host_logged = False


def quotas(vllm_config):
    """(D_A, D_B): in-flight MB quotas of the P and D channels."""
    return max(1, int(vllm_config.max_concurrent_batches)), B2_D_B


def mq_chunks(vllm_config):
    """Ring depths (P broadcast MQ, decode MQ) so the engine never blocks on enqueue with full quotas: a P MB is
    two messages (execute_model + sample_tokens), a D one (execute_decode); +4 slack."""
    d_a, d_b = quotas(vllm_config)
    return max(10, 2 * d_a + 4), d_b + 4


def has_drafter(vllm_config) -> bool:
    """A speculative config / drafter is set: N = 1 (g149 PRESEND may still pre-send a second D, GLM production)."""
    return (
        getattr(vllm_config, "speculative_config", None) is not None
        or int(getattr(vllm_config, "num_speculative_tokens", 0) or 0) > 0
    )


def ram_tier(vllm_config) -> bool:
    """The RAM tier connector is configured: the class name and this tree's module path."""
    ktc = getattr(vllm_config, "kv_transfer_config", None)
    return (
        ktc is not None
        and getattr(ktc, "kv_connector", None) == RAM_TIER_CLASS
        and getattr(ktc, "kv_connector_module_path", None) == RAM_TIER_MODULE
    )


def _on(env, name, off=("", "0", "false", "off", "no")):
    return (env.get(name) or "").strip().lower() not in off


# Set (on) in the environment, each one breaks the runtime (host and worker share the check).
_MUST_BE_OFF = (
    ("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION",
     "an id reused while its old MBs are in flight breaks the per-id output, gate and lifecycle bookkeeping"),
    ("CUDA_LAUNCH_BLOCKING", "every launch syncs"),
    ("TORCH_NCCL_BLOCKING_WAIT", "NCCL waits block the host"),
)


def _env_violations(env) -> list:
    bad = []
    for name, why in _MUST_BE_OFF:
        if _on(env, name):
            bad.append("%s must be unset (%s)" % (name, why))
    try:
        bsi = float(env.get("VLLM_LOG_BATCHSIZE_INTERVAL", "-1") or "-1")
    except ValueError:
        bsi = 0.0
    if bsi >= 0:
        bad.append("VLLM_LOG_BATCHSIZE_INTERVAL must be unset / < 0 (its logging syncs the device)")
    return bad


def _offload_is_noop(off) -> bool:
    """Mirrors model_executor/offloader/base.py create_offloader."""
    backend = getattr(off, "offload_backend", "auto")
    if backend == "auto":
        return not (
            getattr(getattr(off, "prefetch", None), "offload_group_size", 0) > 0
            or getattr(getattr(off, "uva", None), "cpu_offload_gb", 0) > 0
        )
    return backend not in ("prefetch", "uva")


def _kv_connector_violations(ktc) -> list:
    """Validate ``kv_transfer_config``: None or the RAM tier connector; legacy switch keys are refused."""
    if ktc is None:
        return []
    bad = []
    name = getattr(ktc, "kv_connector", None)
    path = getattr(ktc, "kv_connector_module_path", None)
    if name != RAM_TIER_CLASS or path != RAM_TIER_MODULE:
        bad.append(
            "the only KV connector is the RAM tier, not kv_connector %r with kv_connector_module_path %r (the "
            "upstream class without the module path is not the tier): use %s" % (name, path, KV_TRANSFER_CONFIG)
        )
    extra = getattr(ktc, "kv_connector_extra_config", None) or {}
    keys = sorted(str(k) for k in extra if str(k).startswith("dsv41_"))
    if keys:
        bad.append(
            "kv_connector_extra_config keys %s were folded into the code: use %s" % (keys, KV_TRANSFER_CONFIG)
        )
    if bool(extra.get("lazy_offload", False)):
        bad.append("kv_connector_extra_config.lazy_offload is not supported")
    if str(extra.get("kv_offload_backend", "cpu")) != "cpu":
        bad.append("only kv_offload_backend 'cpu' is supported")
    n = extra.get("num_cpu_blocks")
    if type(n) is not int or n <= 0:
        bad.append("kv_connector_extra_config.num_cpu_blocks (a positive int, the same on every rank) is required")
    return bad


def _startup_plan() -> bool:
    import vllm.envs as envs

    return bool(envs.VLLM_ENABLE_STARTUP_PLAN)


def check_host(vllm_config) -> None:
    """Engine-process boot refusals of the pipeline runtime; every violation listed at once.

    Then logs ``dsv41 v2 profile: pp=.. partition=.. cuda_max_connections=.. ram_tier=..``, on the first passing call
    of the process only (the executor checks before it spawns the workers, Scheduler.__init__ again).  PP = 1 is
    upstream's shape and is not checked, except that it cannot carry the RAM tier: only the pipeline runtime's
    scheduler drives the tier's stitched plans (``Scheduler._ram``), so the tier would run half-wired.
    """
    global _host_logged
    if ram_tier(vllm_config) and int(vllm_config.parallel_config.pipeline_parallel_size) < 2:
        raise RuntimeError(REFUSED + "the RAM tier (kv_connector_module_path %s) needs the pipeline runtime "
                           "(pipeline_parallel_size >= 2)" % RAM_TIER_MODULE)
    if not resolve(vllm_config):
        return
    env = os.environ
    bad = _env_violations(env)
    if getattr(vllm_config, "ec_transfer_config", None) is not None:
        bad.append("EC connectors are not supported")
    bad.extend(_kv_connector_violations(getattr(vllm_config, "kv_transfer_config", None)))
    off = getattr(vllm_config, "offload_config", None)
    if off is not None and not _offload_is_noop(off):
        bad.append("the weight offloader must be a no-op")
    sc, pc = vllm_config.scheduler_config, vllm_config.parallel_config
    if not sc.async_scheduling:
        bad.append("async scheduling is required")
    # v2: upstream features that break B2's assumptions:
    # a decode MB would interleave with their state.
    if getattr(pc, "use_ubatching", False):
        bad.append("dual batch overlap (ubatching) is not supported")
    if getattr(pc, "prefill_context_parallel_size", 1) != 1:
        bad.append("prefill context parallelism is not supported")
    if getattr(pc, "enable_fault_tolerance", False):
        bad.append("--enable-fault-tolerance is not supported (the B2 id router fails stop on worker errors)")
    aux = getattr(vllm_config, "aux_output_config", None)
    if aux is not None and aux.enabled:
        bad.append("execution auxiliary outputs (aux_output_config) are not supported")
    extra = getattr(vllm_config, "additional_config", None)
    if isinstance(extra, dict) and extra.get("decode_backend", "auto") != "auto":
        bad.append("the specialized decode backend is not supported (its FULL-graph decode step is not B2-aware)")
    if getattr(sc, "prefill_schedule_interval", 1) != 1:
        bad.append("--prefill-schedule-interval must be 1 (the prefill channel has its own pacing)")
    if pc.pipeline_parallel_size < 2 or vllm_config.max_concurrent_batches < 2:
        bad.append("pipeline parallelism (PP >= 2) with a batch queue is required")
    if getattr(pc, "data_parallel_size", 1) != 1 or getattr(pc, "nnodes_within_dp", 1) != 1:
        bad.append("single node and data_parallel_size 1 only")
    # The per-rank KV budget is the profiled one (DSV41_KVX_RANK_UTIL with MEMFLOOR).
    cc = vllm_config.cache_config
    if getattr(cc, "enable_extensible_kv_cache", False):
        bad.append(
            "the extensible KV cache must be off (--no-enable-extensible-kv-cache): it re-measures after warm-up and "
            "caps torch's allocator itself, and the per-rank KV budget is the profiled one"
        )
    if getattr(cc, "kv_cache_memory_bytes", None) is not None:
        bad.append("--kv-cache-memory is not supported (the engine sets the per-rank KV budget)")
    if getattr(cc, "num_gpu_blocks_override", None) is not None:
        bad.append("--num-gpu-blocks-override is not supported (the engine sets the per-rank KV budget)")
    if _startup_plan():
        bad.append("VLLM_ENABLE_STARTUP_PLAN must be off (the engine sets the per-rank KV budget)")
    partition = env.get("VLLM_PP_LAYER_PARTITION")
    if not (partition or "").strip():
        bad.append(
            "VLLM_PP_LAYER_PARTITION must be set (the decoder-side trim needs its cut layer to open a stage; "
            "production 12,8,7,7,6)"
        )
    connections = env.get("CUDA_DEVICE_MAX_CONNECTIONS")
    if connections != "32":
        bad.append("CUDA_DEVICE_MAX_CONNECTIONS must be 32, not %r (it clears a slow state)" % (connections,))
    if bad:
        raise RuntimeError(REFUSED + "; ".join(bad))
    with _lock:
        log, _host_logged = not _host_logged, True
    if log:
        _log_info(
            "dsv41 v2 profile: pp=%d partition=%s cuda_max_connections=%s ram_tier=%d"
            % (pc.pipeline_parallel_size, partition, connections, ram_tier(vllm_config))
        )


def _device_type(device):
    t = getattr(device, "type", None)
    if t is None and isinstance(device, str):
        t = device.split(":", 1)[0]
    return t


def _capability(device):
    import torch

    return tuple(torch.cuda.get_device_capability(device))


def _overlay_violation() -> str:
    try:
        import humming.transform as transform
    except ImportError as e:
        return "humming is not importable on an sm80 rank (%s)" % (e,)
    mark = getattr(transform, "DSV41_OVERLAY", None)
    if mark != OVERLAY_MARK:
        return (
            "humming.transform.DSV41_OVERLAY is %r, not %r: the image does not carry the humming overlay "
            "(humming_overlay/), so the sm80 MoE would run the stock dequantization" % (mark, OVERLAY_MARK)
        )
    return ""


def check_worker(vllm_config, *, rank: int, device) -> None:
    """Worker boot refusals, once its device is up; every violation listed at once."""
    bad = []
    dev_type = _device_type(device)
    if resolve(vllm_config):
        bad.extend(_env_violations(os.environ))
        pc = vllm_config.parallel_config
        model_config = getattr(vllm_config, "model_config", None)
        # The copy-engine hops carry a whole tensor per rank pair: no TP / PCP sharding, CUDA only (which also rules
        # out the CPU custom PP send / recv), a non-pooling runner.
        if (
            pc.tensor_parallel_size != 1
            or getattr(pc, "prefill_context_parallel_size", 1) != 1
            or dev_type != "cuda"
            or getattr(model_config, "runner_type", None) == "pooling"
        ):
            bad.append("the copy-engine hops need TP=1, PCP=1, CUDA and a non-pooling runner")
    if dev_type == "cuda" and _capability(device) == (8, 0):
        why = _overlay_violation()
        if why:
            bad.append(why)
    if bad:
        raise RuntimeError(REFUSED + "rank %d: " % rank + "; ".join(bad))


def _log_info(msg: str) -> None:
    from vllm.logger import init_logger

    init_logger(__name__).info("%s", msg)
