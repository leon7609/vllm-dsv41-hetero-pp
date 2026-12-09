# SPDX-License-Identifier: Apache-2.0
# dsv41 B2 / T1 -- worker-side pipeline methods extracted from vllm/v1/worker/gpu_worker.py
"""B2WorkerMixin: the Worker methods of the two-channel pipeline runtime.

Moved verbatim from ``gpu_worker.py`` (OLD v2: ``_refresh_device_constants`` 141-183, the methods 378-591,
``_dsv41_rank_budget`` 912-924; the edits are the folds listed in the v2 report's move table,
docs/ARCHITECTURE.md).  The structure round moved the rest of
gpu_worker.py's blocks here too: the Worker calls one lifecycle hook per point (``_dsv41_boot`` ... ``_dsv41_shutdown``,
each a ``# dsv41 v2:`` line), and execute_model's first statement hands B2 MBs and the copy-engine steps to
``_dsv41_execute``.  ``Worker`` inherits this class first; it defines no
``__init__``; its class attributes are the immutable initial values.  ``execute_decode`` stays a Worker attribute
(the executor's RPC and B2 handshake look it up with getattr).

``AsyncIntermediateTensors`` is gpu_worker.py's own class: gpu_worker imports this module right after defining it,
and this module binds the name at its end, so either module may be imported first.
"""
import os
import sys
from types import NoneType

import torch

from vllm.distributed.parallel_state import get_pp_group
from vllm.dsv41 import config, profile  # dsv41 v2: the parameter registry and the runtime shape
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils import dsv41_replay_pp as _dsv41_rpp  # dsv41 RPP
from vllm.utils.dsv41_ht_switch import boot_runner as _dsv41_ht_boot_runner  # dsv41 HT
from vllm.utils.gpu_sync_debug import with_gpu_sync_check
from vllm.utils.mem_utils import MemorySnapshot
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.gpu import dsv41_kvx as _KVX  # dsv41 KVX

logger = init_logger(__name__)


def _refresh_device_constants() -> None:
    """Re-evaluate import-time device-capability constants for this worker.

    Worker processes import many modules before ``set_device``, and module-level
    constants or caches computed then reflect device 0. In a mixed-architecture
    pipeline (SM120 + SM80) that picks the wrong Triton fp8 path and compiles the
    wrong TileLang/PDL variant. Must run before any kernel reading them compiles.
    No-op in effect on homogeneous GPUs: the recomputed values are the same.
    """
    from vllm.utils import deep_gemm
    from vllm.utils.import_utils import is_cutedsl_supported

    for cached in (
        is_cutedsl_supported,
        deep_gemm.is_deep_gemm_supported,
        deep_gemm.is_deep_gemm_e8m0_used,
        deep_gemm.mqa_logits_use_mx_scales,
        current_platform.is_arch_support_pdl,
    ):
        getattr(cached, "cache_clear", lambda: None)()

    fp8 = sys.modules.get("vllm.v1.attention.ops.fp8_sm80")
    if fp8 is not None:
        fp8._NATIVE_FP8_CAST = fp8.tl.constexpr(fp8.native_fp8_cast_supported())
    mqa = sys.modules.get("vllm.v1.attention.ops.mqa_logits_triton")
    if mqa is not None:
        mqa._IS_SM80 = (
            current_platform.is_cuda() and current_platform.get_device_capability() == (8, 0)
        )
    mhc = sys.modules.get("vllm.model_executor.kernels.mhc.tilelang_kernels")
    if mhc is not None:
        mhc.ENABLE_PDL = (
            current_platform.is_arch_support_pdl() and current_platform.is_cuda()
        )
    logger.info(
        "Device-capability constants for device %d (%s): fp8_sm80 native cast=%s, "
        "mqa_logits_triton is_sm80=%s, deep_gemm=%s",
        torch.cuda.current_device(),
        current_platform.get_device_capability(),
        getattr(fp8, "_NATIVE_FP8_CAST", None) if fp8 is not None else None,
        getattr(mqa, "_IS_SM80", None) if mqa is not None else None,
        deep_gemm.is_deep_gemm_supported(),
    )


class B2WorkerMixin:
    # dsv41 v2: the initial values the Worker used to set in __init__ (immutable: class attributes)
    _dsv41_ce = None  # dsv41 T1 / 1019 CD: the copy-engine PP hop, built post-KV (PP >= 2)
    _dsv41_b2_ce = None  # dsv41 B2: lane-B copy-engine hop (close / counters), built post-KV
    _dsv41_memfloor = None  # dsv41 MEMFLOOR: DSV41_MEM_FLOOR_MB, set after warm-up

    # dsv41 v2: the lifecycle hooks, in the order of one start-up.  Each is called once, where its
    # body used to stand in gpu_worker.py; the body is that block, statements and order unchanged.
    def _dsv41_boot(self, vllm_config) -> None:
        """Worker.__init__, first statement."""
        config.boot_check()  # dsv41 v2: unknown DSV41_* names refuse the worker; the config line
        profile.resolve(vllm_config)  # dsv41 v2: PP >= 2 = the two-channel runtime
        # dsv41 B2: decode micro-batches nested into prefill: the PP >= 2 runtime.
        self._dsv41_b2 = profile.pipeline()

    def _dsv41_device_ready(self) -> None:
        """init_device, right after the device is set: the import-time device constants re-read for this device,
        then the boot refusals."""
        _refresh_device_constants()
        profile.check_worker(self.vllm_config, rank=self.rank, device=self.device)  # dsv41 v2: boot refusals

    def _dsv41_kv_budget(self, init_snapshot, external_weight_memory) -> None:
        """init_device, right after request_memory: this rank's share of the budget."""
        self.requested_memory = self._dsv41_rank_budget(
            self.requested_memory,
            init_snapshot,
            external_weight_memory,
        )

    def _dsv41_after_load(self) -> None:
        """load_model, right after the weights are loaded."""
        # dsv41 KVX S3: embedding table to page-locked host memory, before profiling.
        _KVX.k3_setup(self)

    def _dsv41_post_kv_setup(self) -> None:
        """initialize_from_config, after the KV pool and before warm-up / capture: the copy-engine hops, the replay
        batch's builders, the KVX scratch -- in this order (STRUCTURE I5: the allocations after the KV pool)."""
        self._dsv41_ce_setup()  # dsv41 T1: post-KV, before warm-up/capture
        # dsv41 RPP: the replay batch's metadata builders, post-KV, before warm-up/capture
        _rpp_boot = getattr(self.model_runner.model_state, "dsv41_rpp_boot", None)
        if _rpp_boot is not None:
            _rpp_boot(self.model_runner.attn_groups)
        _KVX.scratch_setup(  # dsv41 KVX S1: post-KV, before warm-up/capture
            self.model_runner.model,
            self.vllm_config,
            self.device,
            get_pp_group().rank_in_group,
        )

    def _dsv41_after_kernel_warmup(self) -> None:
        """compile_or_warm_up_model, right after kernel_warmup."""
        # dsv41 HT: boot line + scatter warm-up / self-test before any capture.
        _dsv41_ht_boot_runner(self.model_runner)

    def _dsv41_after_capture(self) -> None:
        """compile_or_warm_up_model, right after the graph capture."""
        _KVX.k3_report("after capture")  # dsv41 KVX S3: must be 0 under capture

    def _dsv41_after_warmup(self) -> None:
        """compile_or_warm_up_model, once all warm-up is done."""
        # dsv41 MEMFLOOR: the allocator cap starts once warm-up is done.
        _mf_rank = get_pp_group().rank_in_group
        self._dsv41_memfloor = _KVX.memfloor_setup(_mf_rank, self.device)

    def _dsv41_shutdown(self) -> None:
        """shutdown, after the upstream engines: the lane-B ring, T1's ring, the SR ring."""
        if getattr(self, "_dsv41_memfloor", None) is not None:
            self._dsv41_memfloor.log_alloc("shutdown")
        if getattr(self, "_dsv41_b2_ce", None) is not None:  # dsv41 B2: the lane-B ring, like T1's
            self._dsv41_b2_ce.close()
            self._dsv41_b2_ce = None
        if getattr(self, "_dsv41_ce", None) is not None:  # dsv41 T1
            self._dsv41_ce.close()  # error word, poison, drain copy streams, unregister
            self._dsv41_ce = None
        _sr_pp = getattr(getattr(self, "model_runner", None), "pp_handler", None)
        if getattr(_sr_pp, "_sr", None) is not None:  # dsv41 SR: poison, drain, unmap
            _sr_pp.close()

    # dsv41 B2 / T1: the steps -----------------------------------------------------------------------------------
    def _dsv41_execute(self, scheduler_output):
        """Worker.execute_model, first statement.  A B2 prefill-channel MB runs the B2 path; any other step ticks the
        allocator lines, then runs over the copy engine once it is built (_dsv41_t1_execute: the warm-up and capture
        steps before serving).  NotImplemented: the upstream body runs, unchanged (no CE yet -- the memory-profile
        steps -- or PP = 1).  The result of a step that ran here is returned as it is, None included."""
        if self._dsv41_b2 and self.model_runner._dsv41_b2_step(scheduler_output):  # dsv41 B2: P-channel MBs
            return self._dsv41_b2_execute(scheduler_output)  # (decode MBs: execute_decode; warmup: the plain path)
        self._dsv41_mem_tick()  # dsv41 MEMFLOOR
        if self._dsv41_ce is None:
            return NotImplemented
        return self._dsv41_t1_execute(scheduler_output)

    def _dsv41_t1_execute(self, scheduler_output):
        """dsv41 T1: a step once the copy engine is built and before the nester serves.  Upstream
        execute_model's body (a guarded copy) with the hop over the CE: the previous step's NCCL sends drained (the
        memory-profile steps leave handles), the rings' event queries, CE receive, forward, CE send.  A step with
        tokens hops over the CE (_dsv41_ce_step); a zero-token step returns from the runner before its forward, with
        nothing received or sent.  Replaced, against upstream: `forward_pass = ...` and its NCCL receive by the CE
        receive, the NCCL send and its handles by the CE send; added: step_begin."""
        # Wait for the previous step's sends so this forward pass cannot
        # overwrite buffers they are still reading.
        if self._pp_send_work:
            for handle in self._pp_send_work:
                handle.wait()
            self._pp_send_work = []
        self._dsv41_ce.step_begin()  # dsv41 T1: event queries only

        intermediate_tensors = None
        dsv41_ce = self._dsv41_ce_step(scheduler_output.total_num_scheduled_tokens)
        if dsv41_ce and not get_pp_group().is_first_rank:  # dsv41 T1
            intermediate_tensors = self._dsv41_ce_recv()

        with self.annotate_profile(scheduler_output):
            output = self.model_runner.execute_model(
                scheduler_output, intermediate_tensors
            )
            if self.model_runner.is_pooling_model and output is None:
                output = self.model_runner.pool()
            if isinstance(
                output, ModelRunnerOutput | AsyncModelRunnerOutput | NoneType
            ):
                return output

        assert isinstance(output, IntermediateTensors)
        parallel_config = self.vllm_config.parallel_config
        assert (
            parallel_config.distributed_executor_backend != "external_launcher"
            and not get_pp_group().is_last_rank
        )

        # dsv41 T1: no NCCL op, nothing for the next drain
        self._dsv41_ce.send(
            get_pp_group(),
            self._dsv41_ce_send_tensors(
                output.tensors, scheduler_output.total_num_scheduled_tokens
            ),
        )

        if self.model_runner.is_pooling_model:
            return self.model_runner.pool()
        return None

    def _dsv41_ce_setup(self) -> None:
        """dsv41 T1: build the copy-engine hop (dsv41 v2: always, with PP >= 2).

        Runs inside initialize_from_config, a collective RPC on every worker, after the
        KV cache is allocated and before warm-up / graph capture: the device landing
        ring (one slot shaped like the runner's persistent PP buffers) is never charged
        to the KV pool. The ring handshake is blocking gloo send/recv_object over the
        PP group; nothing else is in flight on that group here. Logged on every rank.
        """
        pp = get_pp_group()
        if pp.world_size <= 1:  # dsv41 v2: no hop without PP (the CE switches and the ce=off line are gone)
            return
        if self._dsv41_ce is not None:
            raise RuntimeError("dsv41 runbook T1: copy-engine hop set up twice")
        # The ring carries a whole tensor per rank pair: TP=1, PCP=1, CUDA, a non-pooling runner (dsv41 v2:
        # profile.check_worker refuses the rest at init_device).
        from vllm.distributed.parallel_state import _split_tensor_dict
        from vllm.v1.worker.gpu import ce_hop as _ce
        from vllm.v1.worker.gpu import dsv41_ce as _t1

        cc = self.vllm_config.compilation_config
        cfg = _t1.make_config(cc.max_cudagraph_capture_size or 0)
        transport = _ce.CeHopTransport(
            device=self.device,
            pp_rank=pp.rank_in_group,
            pp_world=pp.world_size,
            persistent=None
            if pp.is_first_rank
            else self.model_runner.intermediate_tensors.tensors,
            cfg=cfg,
            send_obj=lambda obj, dst: pp.send_object(obj, dst=dst),
            recv_obj=lambda src: pp.recv_object(src=src),
            log=logger.info,
            tag="dsv41-%d-" % os.getppid(),
        )
        self._dsv41_ce = _t1.Dsv41Ce(
            transport, pp.rank_in_group, cfg, logger.info, _split_tensor_dict
        )
        logger.info(
            "dsv41 T1 rank %d: prefill hop=ce (%s), decode hop=%s",
            pp.rank_in_group,
            self._dsv41_ce.describe(),
            "ce (dsv41 1019 CD)",  # dsv41 v2: DSV41_CE_DECODE is always on
        )
        if self._dsv41_b2:  # dsv41 B2: the lane-B hop + both lanes' R-d wrappers
            self._dsv41_b2_setup(cfg, _ce, _t1, _split_tensor_dict)
            self.model_runner._dsv41_b2_boot_checks()

    def _dsv41_b2_setup(self, cfg, _ce, _t1, split) -> None:  # dsv41 B2
        """dsv41 B2: lane A = T1's ring (prefill-sized slots), lane B = a second copy-engine ring per adjacent
        pair with slots for at most max_cudagraph_capture_size rows.  Both are driven by dsv41_b2_hop.CeLane under
        the R-d gate (no gloo metadata, no M2 host wait).  Post-KV, like T1: nothing is charged to the KV pool."""
        from vllm.v1.worker.gpu import dsv41_b2_hop as _b2h

        pp = get_pp_group()
        cap = int(self.vllm_config.compilation_config.max_cudagraph_capture_size or 0)
        if cap <= 0:
            raise RuntimeError("dsv41 1020 B2: needs decode cudagraphs (max_cudagraph_capture_size > 0)")
        cfg_b = _ce.CeConfig(
            nslots=max(int(cfg.nslots), 8),  # dsv41 v2: DSV41_B2_LANE_B_SLOTS folded to 8
            landing=2,  # dsv41 v2: DSV41_B2_LANE_B_LANDING folded to 2
            npieces=1,  # <= 72 rows: one piece per key (pieces only buy overlap on prefill-sized payloads)
            min_tokens=0,
            timeout_s=cfg.timeout_s,
            poll_s=cfg.poll_s,
            directory=cfg.directory,
            log_first=cfg.log_first,
            log_every=cfg.log_every,
            mode="gpu",
        )
        pers = None
        if not pp.is_first_rank:
            pers = {k: v[:cap] for k, v in self.model_runner.intermediate_tensors.tensors.items()}
        t_b = _ce.CeHopTransport(
            device=self.device,
            pp_rank=pp.rank_in_group,
            pp_world=pp.world_size,
            persistent=pers,
            cfg=cfg_b,
            send_obj=lambda obj, dst: pp.send_object(obj, dst=dst),
            recv_obj=lambda src: pp.recv_object(src=src),
            log=logger.info,
            tag="dsv41b2b-%d-" % os.getppid(),
        )
        self._dsv41_b2_ce = _t1.Dsv41Ce(t_b, pp.rank_in_group, cfg_b, logger.info, split)
        be = _b2h.TorchBackend(self.device)
        mr = self.model_runner
        mr.b2_lane_a = _b2h.CeLane(_b2h.LANE_A, self._dsv41_ce.t, pp.rank_in_group, None, be, "pp", logger.info)
        mr.b2_lane_b = _b2h.CeLane(_b2h.LANE_B, t_b, pp.rank_in_group, None, be, "all", logger.info)
        mr.b2_lane_a.rpp_tag = True  # dsv41 RPP: the replay batch's tag rides lane A's slot headers
        mr.b2_pp_world = pp.world_size
        # Bind next-rank landing schema (one gloo message per pair in ring handshake
        # order) and the buffers an uncloned output must not alias (this rank's two landings, the persistent buffers)
        _b2h.bind_lane_contracts(
            (mr.b2_lane_a, mr.b2_lane_b), pp.rank_in_group, pp.world_size,
            lambda obj, dst: pp.send_object(obj, dst=dst), lambda src: pp.recv_object(src=src),
            [t for rx in (self._dsv41_ce.t.rx, t_b.rx) if rx is not None for t in rx.landing]
            + list((pers or {}).values()))
        logger.info("[B2] rank %d hops: lane A = T1 ring (%s), lane B = %s", pp.rank_in_group,
                    self._dsv41_ce.describe(), self._dsv41_b2_ce.describe())

    def _dsv41_b2_execute(self, scheduler_output):  # dsv41 B2
        """A prefill-channel MB under B2: lane-A hop receive (deferred take, landing polled by B0w), forward, lane-A
        hop send (deferred submit); no gloo metadata, no drain, no handles kept."""
        mr = self.model_runner
        pp = get_pp_group()
        self._dsv41_mem_tick()  # dsv41 MEMFLOOR
        for lane in (mr.b2_lane_a, mr.b2_lane_b):
            lane.step_begin()
        it = None
        if scheduler_output.total_num_scheduled_tokens > 0 and not pp.is_first_rank:
            box = mr.b2_lane_a.recv(scheduler_output)
            from vllm.dsv41.b2.runner_mixin import _Dsv41B2BoxHandle

            it = AsyncIntermediateTensors(box.tensors, comm_handles=[_Dsv41B2BoxHandle(box)], comm_postprocess=None)
            it.b2_box = box
            it.b2_landed_query = box.query
        with self.annotate_profile(scheduler_output):
            output = mr.execute_model(scheduler_output, it)
        if isinstance(output, ModelRunnerOutput | AsyncModelRunnerOutput | NoneType):
            return output
        assert isinstance(output, IntermediateTensors) and not pp.is_last_rank
        # dsv41 RPP: the lane has no metadata channel; the replay batch's tag rides the slot header.
        _rpp_tag = output.tensors.pop(_dsv41_rpp.TAG_KEY, None)
        mr.b2_lane_a.send(scheduler_output, output.tensors, _rpp_tag)
        return None

    @torch.inference_mode()
    @with_gpu_sync_check
    def execute_decode(self, scheduler_output, grammar_output):  # dsv41 B2
        """One decode-channel MB (B2Nester, top level or nested): lane-B take -> forward -> send -> sample."""
        self._dsv41_mem_tick()  # dsv41 MEMFLOOR
        return self.model_runner._dsv41_b2_unit().run_decode_mb(scheduler_output, grammar_output)

    def _dsv41_mem_tick(self) -> None:  # dsv41 MEMFLOOR (None before warm-up or where off)
        if self._dsv41_memfloor is not None:
            self._dsv41_memfloor.tick()

    def _dsv41_ce_recv(self) -> "AsyncIntermediateTensors":
        """dsv41 T1: receive a prefill-sized hop through the copy engine.

        Same blocking gloo metadata message as irecv_tensor_dict. take() only enqueues
        on the receive copy stream; the compute stream waits on its landing event at
        the first `.tensors` touch (wait_for_comm). The `dsv41_overlap` tag routes the
        runner's consumed-event hook into the landing-slot release (ConsumedSink).
        """
        pp = get_pp_group()
        meta = pp.recv_object(src=pp.rank_in_group - 1)
        tensors, handle, sink = self._dsv41_ce.recv(meta)
        intermediate_tensors = AsyncIntermediateTensors(
            tensors, comm_handles=[handle], comm_postprocess=None
        )
        intermediate_tensors.dsv41_overlap = True
        intermediate_tensors.dsv41_recv_consumed = sink
        return intermediate_tensors

    def _dsv41_ce_step(self, num_scheduled_tokens: int) -> bool:
        """dsv41 T1: does this step's hop go over the copy engine?

        Every step with tokens, once the CE is built (dsv41 CD; was DSV41_CE_DECODE,
        always on in v2). T1 alone took only the steps above the largest captured cudagraph
        size (eager, so the forward's outputs are fresh allocations, safe for the send to
        outlive the next forward). Derived from the broadcast SchedulerOutput alone, so
        every rank decides identically; the receiver checks the wire seq.
        """
        return self._dsv41_ce is not None and num_scheduled_tokens > 0

    def _dsv41_ce_send_tensors(
        self, tensors: dict[str, torch.Tensor], num_scheduled_tokens: int
    ) -> dict[str, torch.Tensor]:
        """dsv41 T1: the tensors a copy-engine send ships.

        The pp_share extras (pp_kv*/pp_ik*/pp_topk/pp_cand) and relayed aux hidden
        states are slices of persistent buffers the next forward overwrites, so the
        send reads a clone (issued on the compute stream, after the forward that
        filled them). hidden_states and pre_mix are fresh eager allocations, except
        on a decode-sized step (dsv41 CD): a cudagraph replay's outputs are
        static buffers the next replay overwrites while the copy engine may still
        wait for a free host slot, so everything is cloned there.
        """
        cap = self.vllm_config.compilation_config.max_cudagraph_capture_size or 0
        graph_step = num_scheduled_tokens <= cap
        pp_handler = self.model_runner.pp_handler
        relay_keys = pp_handler.aux_hidden_state_relay_keys if pp_handler else ()
        return {
            k: v.clone()
            if isinstance(v, torch.Tensor)
            and (graph_step or k.startswith("pp_") or k in relay_keys)
            else v
            for k, v in tensors.items()
        }

    def _dsv41_rank_budget(
        self, requested: int, snapshot: MemorySnapshot, external_weight_memory: int
    ) -> int:
        """dsv41 KVX S2: per-PP-rank gpu_memory_utilization."""
        pp = get_pp_group()
        return _KVX.apply_rank_util(
            self.cache_config,
            snapshot,
            requested,
            pp.rank_in_group,
            external_weight_memory,
        )


# gpu_worker.py defines AsyncIntermediateTensors before it imports this module (see the module docstring).
from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors  # noqa: E402
