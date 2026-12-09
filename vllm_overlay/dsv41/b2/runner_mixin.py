# SPDX-License-Identifier: Apache-2.0
# dsv41 B2 -- the runner's B2 method block, moved out of vllm/v1/worker/gpu/model_runner.py
"""B2RunnerMixin: the GPUModelRunner methods of the two-channel pipeline runtime.

Moved verbatim from ``model_runner.py`` (OLD v2 lines 1287-1566 and ``_Dsv41B2BoxHandle`` 2945-2958; the edits
are the folds listed in the v2 report's move table, docs/ARCHITECTURE.md).  The structure
round moved the runner's inline B2 blocks here too: ``__init__`` sizes the buffer
pools with ``_dsv41_b2_init``, ``execute_model`` calls ``_dsv41_b2_enter`` / ``_dsv41_b2_tag`` / ``_dsv41_b2_b0`` /
``_dsv41_hop_rows`` where the blocks stood, ``_remove_request`` its two relay hooks;
the lines that rewrite upstream expressions or sit in upstream control flow stay there.  ``GPUModelRunner`` inherits
this class first; it defines no ``__init__`` and no class attributes.
"""
import torch

from vllm.dsv41 import profile  # dsv41 v2: the runtime shape (PP >= 2 = B2)
from vllm.logger import init_logger
from vllm.utils import dsv41_replay_pp as _dsv41_rpp  # dsv41 RPP
from vllm.v1.worker.gpu import dsv41_ht as _ht  # dsv41 HT

logger = init_logger(__name__)

# SR-K relay keys of pre-serving steps (kernel warmup); scheduler MB ids stay far below
_DSV41_B2_PRE_MB = 1 << 62


class B2RunnerMixin:
    # dsv41 v2: the hooks of model_runner.py, in the order of construction and of one step.  Each is
    # called once, where its block used to stand; the body is that block, statements and order unchanged.
    def _dsv41_b2_init(self, vllm_config) -> int:
        """GPUModelRunner.__init__, sizing the UVA buffer pools: the concurrency the pipeline runtime adds.  Also
        records the runtime shape for the runner's life (STRUCTURE P10 / rule H9: resolved in Worker.__init__
        before the runner exists, fixed afterwards), read per step instead of profile.pipeline()."""
        self._dsv41_b2_on = profile.pipeline()  # dsv41 v2 P10: the shape, per instance
        return (  # dsv41 B2: decode MBs are in flight beside the prefill batch queue
            profile.quotas(vllm_config)[1] + 2
            if self._dsv41_b2_on
            else 0
        )

    def _dsv41_b2_enter(self, scheduler_output, intermediate_tensors, dummy_run) -> bool:
        """execute_model, first statements (invariant I1: this order): whether this step is a B2 micro-batch, and for a P the RAM tier's evict-time stores, B0w, the RAM fence.  Returns that flag."""
        _b2 = self._dsv41_b2_on and not dummy_run and self._dsv41_b2_step(scheduler_output)  # dsv41 B2: this step
        if _b2:  # dsv41 KVOX: a P's evict-time stores read their blocks before the P writes any (hidden by B0w)
            self.kv_connector.ram_issue(scheduler_output)
        if _b2:  # dsv41 B2: B0w -- a P waits here (decode heads run)
            self._dsv41_b2_b0w(scheduler_output, intermediate_tensors)
            self.kv_connector.ram_fence(scheduler_output)  # dsv41 KVOX: P only; before zeroing / CoW / loads / forward
        return _b2

    def _dsv41_b2_tag(self, input_batch, scheduler_output, _b2) -> None:
        """execute_model, right after prepare_inputs: the batch's SR-K key, channel and B2 flag."""
        if self._dsv41_b2_on:  # dsv41 B2: SR-K keys every relay entry (lane: diagnostics)
            if _b2:
                input_batch.b2_mb_id = int(getattr(scheduler_output, "b2_mb_id", 0) or 0)
                input_batch.b2_chan = int(getattr(scheduler_output, "b2_chan", 0) or 0)
            else:  # pre-serving (warmup): a reserved key, identical on every rank (same step sequence)
                self._dsv41_b2_pre_n = self.__dict__.get("_dsv41_b2_pre_n", 0) + 1
                input_batch.b2_mb_id = _DSV41_B2_PRE_MB + self._dsv41_b2_pre_n
                input_batch.b2_chan = 0
            input_batch.b2_active = _b2

    def _dsv41_b2_b0(self, intermediate_tensors) -> None:
        """execute_model, the model inputs built (a B2 MB): B0 -- prologue done, before the hop-landing touch."""
        _b2n = self.__dict__.get("b2_nester")
        if _b2n is not None:
            _b2n.b0(intermediate_tensors)

    def _dsv41_hop_rows(self, intermediate_tensors, n, input_batch, _b2):
        """execute_model on a non-first rank, a real step (not a dummy run): the previous rank's rows into this
        rank's buffers.  A B2 MB takes its lane's landing (real rows only) and, on the prefill channel, checks the
        replay tag; any other step copies through the replay receive.  Then a copy-engine hop's landing slot is
        released once the compute stream has run the copies.  Production's three branches with the dummy one left
        upstream (the `not dummy_run` terms are true here)."""
        if _b2:  # dsv41 B2: real rows only (R-a); lane A reads its landing
            new_tensors = self._dsv41_b2_intermediates(intermediate_tensors, n, input_batch.num_tokens)
            if input_batch.b2_chan == 0:
                # dsv41 RPP: the previous rank's replay batch of this prefill (lane-A slot header)
                # against the one this rank built; a decode carries none and builds none.
                _dsv41_rpp.check_tag(
                    getattr(getattr(intermediate_tensors, "b2_box", None), "rpp_tag", None),
                    self.model_state,
                )
        else:
            # dsv41 RPP: the same copy, after checking that this rank built the replay batch the previous
            # rank computed on; its rows only for the keys the rows wire shrinks.
            new_tensors = _dsv41_rpp.receive(
                self.intermediate_tensors.tensors,
                intermediate_tensors.tensors,
                n,
                self.model_state,
            )
        if getattr(intermediate_tensors, "dsv41_overlap", False):
            # dsv41 T1: the landing slot of this copy-engine hop may be
            # reused once the compute stream has run the copies enqueued above.
            ev = torch.cuda.Event(blocking=True)
            ev.record(torch.cuda.current_stream())
            intermediate_tensors.dsv41_recv_consumed.append(ev)
        return new_tensors

    # dsv41 B2 ---------------------------------------------------------------------------------------------
    def _dsv41_b2_boot_checks(self) -> None:
        """Model adapter present where nesting can happen, and a drafter nesting does not protect refused: at boot
        (Worker.initialize_from_config, every rank), so a model without the adapter never starts serving."""
        from vllm.v1.worker.gpu import dsv41_b2_lanes as _lanes

        if self.adaptive_verification is not None:
            raise RuntimeError("[B2] the pipeline runtime does not support adaptive verification")
        backbone = self._dsv41_b2_backbone()
        # dsv41 v2: every rank nests (the nester's NEST_MAX is 1, NEST_RANKS was removed)
        if backbone is None:
            raise RuntimeError(
                "[B2] the pipeline runtime needs the model's B2 adapter (b2_nest_buffers / "
                "b2_after_nest / b2_quiesce_rank / b2_aux_states_local / b2_layer_hook on the backbone, see "
                "dsv41_b2_lanes.B2NestAdapter); %s does not implement it" % type(self.model).__name__
            )
        # every member, not only the one the backbone is found by (review_1116 item 9: an adapter written from the
        # old four-member text booted and then failed mid-request -- or, stubbed, kept the top-k memo bug)
        missing = _lanes.adapter_missing(backbone)
        if missing:
            raise RuntimeError("[B2] the B2 adapter of %s is incomplete: %s missing (dsv41_b2_lanes.B2NestAdapter)"
                               % (type(backbone).__name__, ", ".join(missing)))
        self._dsv41_b2_check_drafter(backbone)

    def _dsv41_b2_activate(self) -> None:
        """Lane layer + lane-A builders + NEST' stash: post-KV, after warm-up / capture (the nester's construction)."""
        if self.__dict__.get("b2_lanes") is not None:
            return
        from vllm.v1.worker.gpu import dsv41_b2_lanes as _lanes

        lanes = _lanes.activate(self)
        added = lanes.add_lane_a_builders(self.attn_groups, self.vllm_config, self.device)
        self.b2_lanes = lanes
        backbone = self._dsv41_b2_backbone()
        if backbone is None:  # nesting is off on this rank (boot checks passed): an empty stash protects nothing
            self.b2_stash = None
            self.b2_quiesce_rank = False
            logger.info("[B2] rank lanes active: lane-A builders %d (%.1f MiB), no nest adapter (nesting off here)",
                        lanes.builders_added, added / 2**20)
            return
        self._dsv41_b2_check_drafter(backbone)
        # W covers a nested D's padded graph rows and the indexer's (num_reqs, 1 + k) padded top-k layout
        cap = int(getattr(self.compilation_config, "max_cudagraph_capture_size", 0) or 0)
        rows = max(_lanes.STASH_ROWS, cap, self.max_num_reqs * (1 + int(self.num_speculative_steps or 0)))
        self.b2_stash = self._dsv41_b2_make_stash(backbone, rows)
        self.b2_quiesce_rank = bool(backbone.b2_quiesce_rank())
        logger.info(
            "[B2] rank lanes active: lane-A builders %d (%.1f MiB), stash %s (%.2f MiB, %d rows), quiesce rank %s",
            lanes.builders_added,
            added / 2**20,
            self.b2_stash.names(),
            self.b2_stash.nbytes() / 2**20,
            self.b2_stash.rows,
            self.b2_quiesce_rank,
        )

    def _dsv41_b2_make_stash(self, backbone, rows):
        """NEST' stash of this rank: the backbone's cross-layer token-row buffers and (dsv41 RPP; was
        DSV41_REPLAY_B2, always on in v2) the model state's replay rows and replay batch."""
        from vllm.v1.worker.gpu import dsv41_b2_lanes as _lanes

        state = self.model_state  # dsv41 v2: DSV41_REPLAY_B2 is always on
        if state is None or not hasattr(state, "b2_nest_buffers"):
            return _lanes.NestStash(backbone.b2_nest_buffers(), rows, after_restore=backbone.b2_after_nest)

        def after_restore():
            backbone.b2_after_nest()
            state.b2_after_nest()

        return _lanes.NestStash(
            backbone.b2_nest_buffers() + state.b2_nest_buffers(),
            rows,
            after_restore=after_restore,
            before_stash=state.b2_before_nest,
        )

    def _dsv41_b2_backbone(self):
        """The decoder stack implementing dsv41_b2_lanes.B2NestAdapter (the VL wrapper's language_model.model, the
        text-only LLM's model), or None."""
        m = self.model
        for attr in ("language_model", "model"):
            if hasattr(m, "b2_nest_buffers"):
                break
            m = getattr(m, attr, m)
        return m if hasattr(m, "b2_nest_buffers") else None

    def _dsv41_b2_check_drafter(self, backbone) -> None:
        """DSpark co-sign 2: NEST' leaves drafter-only target state (e.g. V4.1's _mtp_hidden_buffer) out of the
        stash because the drafter reads aux hidden states allocated afresh per layer in the eager lane-A forward;
        the model adapter pins that precondition (R9).  Co-sign 5: other drafters (autoregressive)
        read target_input_buffers, which stays bound to lane B: refused.  Co-sign 10 (revised 10-21): one D per
        request in flight with a drafter.  GLM's pre-sent second D (DSV41_B2_N = 2: on PP0-PP3 only after the first
        D's relay landed and was applied, on the last rank only after the first D's sample / propose) never ran
        here; its 1..2 check went with the constant (dsv41 v2)."""
        method = getattr(self.speculative_config, "method", None)
        if self.speculator is None:
            return
        if method not in ("dflash", "dspark"):
            raise RuntimeError("[B2] drafter %s is not lane-aware (B2 supports DFlash / DSpark only)" % method)
        why = backbone.b2_aux_states_local(self.speculative_config, self.use_aux_hidden_state_outputs)
        if why:
            raise RuntimeError("[B2] %s: %s" % (method, why))

    def _dsv41_b2_unit(self):
        u = self.__dict__.get("b2")
        if u is None:
            from vllm.v1.worker.gpu import dsv41_b2_lanes as _lanes
            from vllm.v1.worker.gpu import dsv41_b2_unit as _b2u
            from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors as _ait

            self._dsv41_b2_activate()  # dsv41 v2: adaptive verification is refused once, by _dsv41_b2_boot_checks
            lanes = self.b2_lanes

            def make_it(box):
                it = _ait(box.tensors, comm_handles=[_Dsv41B2BoxHandle(box)], comm_postprocess=None)
                it.b2_box = box
                return it

            u = _b2u.B2Unit(
                self,
                self.pp_handler,
                self.max_num_reqs,
                self.is_first_pp_rank,
                self.is_last_pp_rank,
                self.__dict__.get("b2_lane_a"),
                self.__dict__.get("b2_lane_b"),
                _lanes.lane_scope,
                lambda: lanes.idle(_lanes.LANE_B),
                make_it,
                self._dsv41_b2_apply_relay,
            )
            self.b2 = u
        return u

    def _dsv41_b2_step(self, scheduler_output) -> bool:
        """A B2 micro-batch (built by step_b2: b2_chan_seq >= 1) runs the B2 protocol.  Pre-serving steps -- the
        hand-built SchedulerOutputs of kernel warmup, chan seq 0, before the nester (and its gate) exists -- run the
        plain T1 / CD / SR path on the same rings; once serving started a chan-seq-0 step is a protocol error."""
        if int(getattr(scheduler_output, "b2_chan_seq", 0) or 0) > 0:
            return True
        if self.__dict__.get("b2_nester") is not None:
            from vllm.v1.worker.gpu.dsv41_b2_hop import B2ProtocolError

            raise B2ProtocolError("[B2] execute_model without a channel seq after serving started")
        return False

    def _dsv41_b2_eager(self) -> bool:
        from vllm.v1.worker.gpu import dsv41_b2_lanes as _lanes

        return _lanes.active() and _lanes.current_lane() == _lanes.LANE_A

    def _dsv41_b2_b0w(self, scheduler_output, intermediate_tensors) -> None:
        nester = self.__dict__.get("b2_nester")
        if nester is not None:
            nester.b0w(scheduler_output, intermediate_tensors)

    def _dsv41_b2_entry(self, scheduler_output) -> None:
        """Replaces update_pp_decode_requests + finish_requests: apply the keyed relays this MB's slots wait for
        (host-landed: checked before entry), then -- prefill channel only -- the d-fenced lifecycle."""
        from vllm.v1.worker.gpu import dsv41_b2_unit as _b2u

        u = self._dsv41_b2_unit()
        chan = int(getattr(scheduler_output, "b2_chan", 0))
        if chan == 1:
            _b2u.check_decode_so(scheduler_output)
        if not self.is_last_pp_rank:
            idx = self.req_states.req_id_to_index
            slots = [idx[r] for r in scheduler_output.num_scheduled_tokens if r in idx]
            u.relay.apply(slots, self._dsv41_b2_apply_relay)
        if chan == 0:
            u.lifecycle.on_p(scheduler_output)

    def _dsv41_b2_apply_relay(self, outputs) -> None:
        """One keyed relay entry: the work update_pp_decode_requests does for one FIFO entry.

        postprocess_sampled's post_update scatters the relayed drafts with a mask-free Triton kernel (negative
        slots are skipped): on this tree that kernel is D49's formula (dsv41 v2: the HT scatter was removed)."""
        dec_host = outputs.pop("dsv41_dec_host", None)  # dsv41 neon-engram
        self.postprocess_sampled(**outputs)
        if dec_host is not None:  # dsv41 neon-engram
            feed = getattr(self.model_state, "dsv41_neon_engram_feed", None)
            if feed is not None:
                feed(*dec_host)

    def dsv41_ht_boot(self) -> None:  # dsv41 HT
        """Worker._compile_or_warm_up_model, every rank and cudagraph mode, before any capture: the boot line and the
        scatter warm-up / self-test (a non-last rank hands its draft table; the last rank never applies a relay)."""
        _ht.HT.boot(None if self.is_last_pp_rank else self.req_states.draft_tokens)

    def _dsv41_b2_received(self, input_batch) -> None:
        """Non-last rank sample(X): X's relay entry (SR-K, keyed by MB id) is now expected; record its owners."""
        u = self.__dict__["b2"]  # built at execute_model entry / nester construction, never in sample_tokens
        assert u is not None
        got = self.pp_handler.b2_last_received()
        if got is not None:
            mb, rows_np, mask_np = got
            u.relay.note_received(int(mb), rows_np, mask_np)
        self._dsv41_b2_note_sampled(input_batch)

    def _dsv41_b2_note_sampled(self, input_batch) -> None:
        produces = (
            input_batch.num_computed_tokens_np + input_batch.num_scheduled_tokens
            >= input_batch.prefill_len_np
        )
        u = self.__dict__["b2"]  # DSpark co-sign 1: sample_tokens never builds the unit (lane-A switch)
        assert u is not None
        u.relay.note_sampled(input_batch.idx_mapping_np, produces, int(getattr(input_batch, "b2_mb_id", 0)))

    def _dsv41_b2_slot_freed(self, req_idx) -> None:
        u = self.__dict__.get("b2")
        if u is not None:
            u.relay.on_slot_freed(req_idx)

    def _dsv41_b2_flush_relay(self, req_id) -> None:
        u = self.__dict__.get("b2")
        if u is None or self.is_last_pp_rank:
            return
        idx = self.req_states.req_id_to_index.get(req_id)
        if idx is not None:
            u.relay.flush(idx, self._dsv41_b2_apply_relay)

    def _dsv41_b2_intermediates(self, intermediate_tensors, n, real):
        """Lane A (eager, n == real rows): the landing views themselves, released after the forward.  Lane B (FULL
        graph, n = padded size): the real rows are copied into the graph's persistent inputs; padding rows stay
        local (stale, finite); the landing slot is released right after the copy.  Every key carries exactly the
        real rows, token-major (DSpark co-sign 12: a short key would otherwise be copied in part, silently)."""
        from vllm.v1.worker.gpu import dsv41_b2_lanes as _lanes

        box = getattr(intermediate_tensors, "b2_box", None)
        got = intermediate_tensors.tensors  # the compute stream waits on the landing (host-confirmed: B0w / clean)
        want = self.intermediate_tensors.tensors
        if set(got) != set(want):
            raise RuntimeError("[B2] hop keys %s, this rank expects %s" % (sorted(got), sorted(want)))
        bad = {k: tuple(t.shape) for k, t in got.items() if int(t.shape[0]) != real}
        if bad:
            raise RuntimeError("[B2] hop tensors without exactly %d token rows: %s" % (real, bad))
        if _lanes.current_lane() == _lanes.LANE_A:
            if real != n:
                raise RuntimeError("[B2] lane-A hop carries %d rows, the eager batch has %d" % (real, n))
            if self.__dict__.get("_dsv41_b2_release_a") is not None:
                raise RuntimeError("[B2] a lane-A landing is still unreleased (two lane-A forwards overlap)")
            self._dsv41_b2_release_a = box  # released after THIS lane-A forward (not a nested D's)
            return dict(got)
        out = {}
        for k, v in want.items():
            v[:real].copy_(got[k])
            out[k] = v[:n]
        if box is not None:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream())
            box.sink.append(ev)  # the landing slot may be refilled once the copies above ran
        return out

    def _dsv41_b2_after_forward(self) -> None:
        from vllm.v1.worker.gpu import dsv41_b2_lanes as _lanes

        if _lanes.current_lane() != _lanes.LANE_A:  # a nested decode MB's forward ended, not the outer P's
            return
        box = self.__dict__.pop("_dsv41_b2_release_a", None)
        if box is not None:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream())
            box.sink.append(ev)

    def _dsv41_b2_eager_forward(self, model_inputs, input_batch):
        nester = self.__dict__.get("b2_nester")
        armed = nester is not None and nester.arm(input_batch)
        try:
            return self.model(**model_inputs)
        finally:
            if armed:
                nester.disarm()

    def b2_needs_quiesce(self, so) -> bool:  # dsv41 neon-engram-no-quiesce
        """Whether nesting decode MB `so` on this Engram rank still needs to drain the
        outer prefill's layers first. Returns False when `NeonEngramHost` proves all
        decode rows are sync-free and staged through the dedicated decode host ring."""
        if not self.__dict__.get("b2_quiesce_rank", False):
            return False
        state = getattr(self, "model_state", None)
        host = getattr(state, "_neon_engram", None) if state is not None else None
        if host is None:
            return True
        u = self.__dict__.get("b2")
        if u is None:
            return True
        idx = self.req_states.req_id_to_index
        nst = getattr(so, "num_scheduled_tokens", None) or {}
        if not nst:
            return True
        slots = [idx[r] for r in nst if r in idx]
        if len(slots) != len(nst):
            return True
        pending = u.relay.peek_host(slots)
        if pending is None:
            return True
        if getattr(self, "lora_config", None) or getattr(self, "pcp_manager", None):
            return True
        num_reqs = len(nst)
        max_q = max(int(v) for v in nst.values())
        t = int(getattr(so, "total_num_scheduled_tokens", 0) or sum(int(v) for v in nst.values()))
        cgm = getattr(self, "cudagraph_manager", None)
        if cgm is None:
            cc = getattr(self, "compilation_config", None)
            if getattr(cc, "cudagraph_capture_sizes", None):
                return True
            padded_t = t
        else:
            dql = getattr(self, "decode_query_len", None)
            eligible = dql is None or max_q <= dql
            uniform_q = max_q if (eligible and t == num_reqs * max_q) else None
            desc = cgm.dispatch(num_reqs, t, uniform_q, 0, max_query_len=max_q)
            padded_t = max(t, int(desc.num_tokens))
        return not host.can_prove_decode(so, idx, pending, padded_tokens=padded_t)


class _Dsv41B2BoxHandle:  # dsv41 B2
    """Handle for AsyncIntermediateTensors over a B2 lane receive box: wait() is the compute stream's device wait on
    the copy-engine landing (a no-op when the host saw it land; a real device wait for an R-b' early decode MB)."""

    __slots__ = ("box",)

    def __init__(self, box):
        self.box = box

    def wait(self):
        self.box.handle().wait()

    def is_completed(self):
        return self.box.query()
