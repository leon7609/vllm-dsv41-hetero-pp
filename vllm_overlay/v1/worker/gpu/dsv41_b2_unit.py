# SPDX-License-Identifier: Apache-2.0
# dsv41 B2 -- port of GLM's g143 b2_unit.py (GLM N5 tree, B2 v1.0); DSV deltas are marked dsv41 B2
"""B2 relay bookkeeping / lifecycle / decode unit on the worker.

KeyedRelay -- replaces the positional FIFO consume (`update_pp_decode_requests`) under DSV41_B2=1:
  * the relay transport is SR-K (dsv41 B2: the shared-memory ring keyed by MB id, `PPHandler.b2_*`), one ring for
    both channels; entries are keyed by MB id (`so.b2_mb_id`); `owner[slot] = mb_id` is set at sample(X) for X's rows
    that need the sampled output (non-last ranks).  Slots are RANK-LOCAL: nothing crosses ranks by slot;
  * an MB applies, at entry, every entry that owns one of its slots -- only after the host saw the entry land
    (`ready`, checked by the clean predicate / B0w before entry), each entry once, all its rows;
  * before a slot is freed (finish / preempt / streaming re-add) the entry it still waits for is APPLIED (`flush`), so
    non-last ranks run postprocess_sampled exactly like the legacy FIFO did;
  * GC drops landed entries no slot owns any more;
  * final_sampled[slot]: a sample-producing MB of the slot's request has been sampled on this rank -- a decode MB may
    run only when every row has it (D_1 of a request may reach a rank before its final prefill chunk P_last did);
  * last_mb[slot] + `so.b2_relay_src` tell a re-admitted request from its old incarnation (sim_b2 seed 169).

Lifecycle: finished / preempted ids ride the prefill channel only, each with `b2_d_fence[r]` = the D-channel seq of r's
last scheduled decode MB.  They are applied only at top level once this rank has executed D seq >= fence; otherwise they
stay pending and are retried -- the worker never waits.  A nested decode never applies lifecycle.

B2Unit.run_decode_mb: one decode MB = lane-B take -> execute_model -> lane-B send -> sample_tokens, inside
lane_scope(LANE_B); exec and sample are one unit, so lane B's static FULL-graph outputs are consumed before any other
lane-B replay.
"""
from vllm.v1.worker.gpu import dsv41_b2_hop as _hop

B2ProtocolError = _hop.B2ProtocolError


def _sched_req_ids(so):
    return list(so.num_scheduled_tokens.keys())


class KeyedRelay:
    """Owner map + final-sample flags of one non-last rank (inert bookkeeping on the last rank).

    `relay` is the PPHandler with the SR-K API (dsv41 B2): b2_landed(mb), b2_take(mb) -> outputs | None,
    b2_gc(live) -> int.  One transport carries both channels (no per-lane handler)."""

    def __init__(self, max_num_reqs, relay, is_last=False):
        self.relay = relay
        self.is_last = bool(is_last)
        self.owner = {}  # slot -> mb_id
        self.final_sampled = [False] * int(max_num_reqs)
        self.last_mb = [None] * int(max_num_reqs)
        self.n_applied = 0
        self.n_unlanded = 0
        self.n_gc = 0
        self.n_flushed = 0

    # ---- bookkeeping at sample(X) ------------------------------------------------------------------------------
    def note_received(self, mb_id, rows_np, mask_np):
        """X's relay entry is expected under `mb_id`: its rows that need the output now wait for it."""
        if rows_np is None:
            return 0
        n = 0
        for s, m in zip(rows_np, mask_np):
            if not m:
                continue
            s = int(s)
            prev = self.owner.get(s)
            if prev is not None and prev != mb_id:
                # Y of a request runs only after X's relay was applied at Y's entry (which clears the owner).
                raise B2ProtocolError("relay owner of slot %d is mb %r while mb %r is received" % (s, prev, mb_id))
            self.owner[s] = mb_id
            n += 1
        return n

    def note_sampled(self, rows_np, produces_np, mb_id=None):
        for s, p in zip(rows_np, produces_np):
            if p:
                self.final_sampled[int(s)] = True
                self.last_mb[int(s)] = mb_id

    def on_slot_freed(self, slot):
        self.owner.pop(int(slot), None)
        self.final_sampled[int(slot)] = False
        self.last_mb[int(slot)] = None

    # ---- readiness / apply ---------------------------------------------------------------------------------------
    def needed(self, slots):
        out, seen = [], set()
        for s in slots:
            o = self.owner.get(int(s))
            if o is not None and o not in seen:
                seen.add(o)
                out.append(o)
        return out

    def landed(self, mb_id):
        return bool(self.relay.b2_landed(mb_id))

    def ready(self, slots):
        """Every relay these slots wait for has landed (host query, no sync)."""
        if self.is_last:
            return True
        for mb in self.needed(slots):
            if not self.landed(mb):
                return False
        return True

    def peek_host(self, slots):
        """Read-only list of pending `dsv41_dec_host` tuples `apply(slots)` will feed,
        or None if any needed entry lacks a host copy (dsv41 neon-engram-no-quiesce)."""
        if self.is_last:
            return []
        fn = getattr(self.relay, "b2_peek_host", None)
        if fn is None:
            return None
        out = []
        for mb in self.needed(slots):
            h = fn(mb)
            if h is None:
                return None
            if h is not False:
                out.append(h)
        return out

    def apply(self, slots, apply_fn):
        """At MB entry: apply each needed entry once (all its rows), clear its owners.  `apply_fn(outputs)` is the
        runner's postprocess + D49 draft scatter + D61 hook.  An entry that has not landed is a protocol slip (the
        clean predicate checks first): counted, then raised (dsv41 v2: always; production ran DSV41_B2_STRICT=1)."""
        if self.is_last:
            return 0
        n = 0
        for mb in self.needed(slots):
            if not self.landed(mb):
                self.n_unlanded += 1
                raise B2ProtocolError("relay mb %d applied before it landed" % mb)
            outputs = self.relay.b2_take(mb)
            for s in [s for s, o in self.owner.items() if o == mb]:
                del self.owner[s]
            if outputs is not None:
                apply_fn(outputs)
            n += 1
        self.n_applied += n
        return n

    def flush(self, slot, apply_fn):
        """The slot is about to be freed: apply the entry it still waits for (all its rows)."""
        if self.is_last or int(slot) not in self.owner:
            return 0
        n = self.apply([int(slot)], apply_fn)
        self.n_flushed += n
        return n

    def gc(self):
        """Drop landed entries no slot owns (their requests finished or were preempted)."""
        if self.is_last:
            return 0
        n = int(self.relay.b2_gc(set(self.owner.values())) or 0)
        self.n_gc += n
        return n

    def state(self):
        return ("owners=%d applied=%d unlanded=%d flushed=%d gc=%d"
                % (len(self.owner), self.n_applied, self.n_unlanded, self.n_flushed, self.n_gc))


class Lifecycle:
    """d-fenced application of finished / preempted ids (prefill channel only; verbatim from GLM g143).

    `ready_fn(req_id)`: at top-level polls a fence-met removal also waits until the slot's pending relay entry has
    landed, so the flush that precedes the removal never parks the compute stream on a remote event.  At a P's top
    the removals the engine counted as free rows for that P are forced: exactly the entries with fence <=
    `b2_d_processed`; B0w has already waited (B2Unit.p_ready) until their relays landed."""

    def __init__(self, remove_fn, ready_fn=None):
        self.remove_fn = remove_fn
        self.ready_fn = ready_fn
        self.pending = []  # [(req_id, fence)] in arrival order
        self.d_seq_done = 0  # last decode-channel seq executed (enqueued) on this rank
        self.n_deferred = 0
        self.n_applied = 0

    def note_d_done(self, seq):
        if seq != self.d_seq_done + 1:
            raise B2ProtocolError("decode MB seq %d executed after %d (channel order)" % (seq, self.d_seq_done))
        self.d_seq_done = seq

    def apply_ready(self, force_upto=-1):
        """Top level only: applies EVERY pending entry whose own fence this rank has passed (arrival order among
        them) if its relay landed (ready_fn) or its fence is <= `force_upto` (a P's top: rows the engine counts as
        free)."""
        if not self.pending:
            return 0
        keep, n = [], 0
        for req_id, fence in self.pending:
            if fence <= self.d_seq_done and (fence <= force_upto or self.ready_fn is None or self.ready_fn(req_id)):
                self.remove_fn(req_id)
                n += 1
            else:
                keep.append((req_id, fence))
        self.pending = keep
        self.n_applied += n
        return n

    def force_upto(self, so):
        dp = getattr(so, "b2_d_processed", None)
        if dp is None:
            return self.d_seq_done
        if int(dp) > self.d_seq_done:
            # processed by the engine = answered by the last rank = executed on every rank before that
            raise B2ProtocolError("P says decode seq %d was processed; this rank executed %d"
                                  % (int(dp), self.d_seq_done))
        return int(dp)

    def on_p(self, so):
        """Prefill-channel MB entry (always top level): register its lifecycle, apply what is ready."""
        fence = getattr(so, "b2_d_fence", None) or {}
        fin = so.finished_req_ids or ()
        pre = so.preempted_req_ids or ()
        for r in list(fin) + [r for r in pre if r not in fin]:
            f = int(fence.get(r, 0))
            self.pending.append((r, f))
            if f > self.d_seq_done:
                self.n_deferred += 1
        self.apply_ready(force_upto=self.force_upto(so))  # before this P's adds: rows the engine counts as free
        if self.pending and so.scheduled_new_reqs:
            pend = {r for r, _ in self.pending}
            for nr in so.scheduled_new_reqs:
                if nr.req_id in pend:
                    raise B2ProtocolError(
                        "request %s is (re-)added while its finish/preempt waits for D seq %d (have %d)"
                        % (nr.req_id, max(f for r, f in self.pending if r == nr.req_id), self.d_seq_done))


_D_FORBIDDEN = ("finished_req_ids", "preempted_req_ids", "scheduled_new_reqs", "kv_cache_block_copies",
                "free_encoder_mm_hashes", "scheduled_encoder_inputs")


def check_decode_so(so):
    """A decode MB carries no lifecycle, admissions, resumptions, block copies, mm frees or encoder inputs."""
    if int(getattr(so, "b2_chan", 1)) != 1:
        raise B2ProtocolError("decode unit got a channel-%r MB" % (getattr(so, "b2_chan", None),))
    if so.total_num_scheduled_tokens <= 0:
        raise B2ProtocolError("empty decode MB (seq %r)" % (getattr(so, "b2_chan_seq", None),))
    bad = [n for n in _D_FORBIDDEN if getattr(so, n, None)]
    cached = getattr(so, "scheduled_cached_reqs", None)
    if cached is not None and getattr(cached, "resumed_req_ids", None):
        bad.append("resumed_req_ids")
    if bad:
        raise B2ProtocolError("decode MB seq %r carries %s" % (getattr(so, "b2_chan_seq", None), bad))


class B2Unit:
    """Runner-attached B2 worker state (one per rank).

    `lane_a` / `lane_b`: the two CeLane hops (dsv41_b2_hop); `lane_scope(lane)`: context manager of the runner's lane
    resource layer; `lane_b_idle()`: lane B has no half-done MB; `make_it(box)`: AsyncIntermediateTensors for a
    lane-B landing box; `apply_fn(outputs)`: the runner's relay apply."""

    def __init__(self, runner, relay, max_num_reqs, is_first, is_last, lane_a, lane_b, lane_scope, lane_b_idle,
                 make_it, apply_fn):
        self.runner = runner
        self.relay = KeyedRelay(max_num_reqs, relay, is_last)
        self.pp_relay = relay
        sr = getattr(relay, "_sr", None)
        if sr is not None and hasattr(sr, "want_host"):
            ms = getattr(runner, "model_state", None)
            sr.want_host = getattr(ms, "_neon_engram", None) is not None
        self.lifecycle = Lifecycle(runner._remove_request, self.removal_ready)
        self.is_first, self.is_last = bool(is_first), bool(is_last)
        self.lane_a, self.lane_b = lane_a, lane_b
        self.lane_scope, self.lane_b_idle, self.make_it, self.apply_fn = lane_scope, lane_b_idle, make_it, apply_fn
        self.d_boxes = {}  # lane-B receive boxes by D seq (non-first ranks), registered at intake
        self.gate = None
        self.n_decode = 0

    def bind_gate(self, gate):
        """Serving starts here (the nester's construction, at the first scheduled MB).  Pre-serving steps (kernel
        warmup) ran the plain T1 / SR path: carry their CE seqs into the board; their relay registrations are dead."""
        self.gate = gate
        for lane in (self.lane_a, self.lane_b):
            if lane is not None:
                lane.gate = gate
                lane.seed_taken()
        bind = getattr(self.pp_relay, "b2_bind_gate", None)
        if bind is not None:
            bind(gate)  # SR-K: its harvest / deferred publish is a gate poller
        if not self.is_last:  # warmup entries: registered, never applied; SR-K drops the landed ones now, the
            self.pp_relay.b2_gc(set())  # rest go with the nester's regular gc once they land

    def lanes_state(self):
        return "; ".join(x.state() for x in (self.lane_a, self.lane_b) if x is not None) + \
            "; d_boxes=%d" % len(self.d_boxes)

    # ---- lane-B hop state for the nester ------------------------------------------------------------------------
    def register_decode(self, seq, so):
        """Intake (channel order): register the D's lane-B take; the gate posts it once the sender submitted."""
        if self.is_first:
            return
        if seq in self.d_boxes:
            raise B2ProtocolError("decode MB seq %d registered twice" % seq)
        self.d_boxes[seq] = self.lane_b.recv(so)

    def d_landed(self, seq):
        return self.is_first or self.d_boxes[seq].query()

    def d_posted(self, seq):
        return self.is_first or self.d_boxes[seq].posted()

    def d_send_free(self):
        """C8: no lane-B submit of this rank is still deferred (bounds the clones held for the downstream rank)."""
        if self.is_last or self.gate is None:
            return True
        q = self.gate.queues.get((_hop.LANE_B, "tx"))
        return not q

    # ---- clean-head ingredients --------------------------------------------------------------------------------
    def removal_ready(self, req_id):
        """The request's slot waits for no relay that has not landed (its flush will not wait on the stream)."""
        if self.is_last:
            return True
        s = self.runner.req_states.req_id_to_index.get(req_id)
        o = None if s is None else self.relay.owner.get(int(s))
        return o is None or self.relay.landed(o)

    def decode_slots(self, so):
        idx = self.runner.req_states.req_id_to_index
        out = []
        for r in _sched_req_ids(so):
            s = idx.get(r)
            if s is None:
                return None
            out.append(s)
        return out

    def decode_ready(self, so):
        """(ok, reason): every row present here, its final prefill chunk sampled here, its relay landed (C6)."""
        slots = self.decode_slots(so)
        if slots is None:
            return False, "absent"
        fs = self.relay.final_sampled
        for s in slots:
            if not fs[s]:
                return False, "prefill"
        src = getattr(so, "b2_relay_src", None)
        if src:
            lm = self.relay.last_mb
            for r, s in zip(_sched_req_ids(so), slots):
                want = src.get(r)
                if want is not None and lm[s] != want:
                    return False, "src"
        if not self.relay.ready(slots):
            return False, "relay"
        return True, ""

    def p_ready(self, so):
        """(ok, reason) for a prefill-channel MB's top (B0w): every relay its top applies or flushes has landed."""
        if self.is_last:
            return True, ""
        idx = self.runner.req_states.req_id_to_index
        slots = [idx[r] for r in _sched_req_ids(so) if r in idx]
        if slots and not self.relay.ready(slots):
            return False, "relay"
        upto = self.lifecycle.force_upto(so)
        fence = getattr(so, "b2_d_fence", None) or {}
        ids = [r for r, f in self.lifecycle.pending if f <= upto]
        for r in list(so.finished_req_ids or ()) + list(so.preempted_req_ids or ()):
            if int(fence.get(r, 0)) <= upto:
                ids.append(r)
        ids.extend(nr.req_id for nr in (getattr(so, "scheduled_new_reqs", None) or ()))
        for r in ids:
            if not self.removal_ready(r):
                return False, "removal"
        return True, ""

    # ---- the decode unit ---------------------------------------------------------------------------------------
    def run_decode_mb(self, so, grammar_output):
        check_decode_so(so)
        seq = int(so.b2_chan_seq)
        if seq != self.lifecycle.d_seq_done + 1:
            raise B2ProtocolError("decode MB seq %d out of order (done %d)" % (seq, self.lifecycle.d_seq_done))
        if not self.lane_b_idle():
            raise B2ProtocolError("lane B has a half-done micro-batch (C7)")
        ok, why = self.decode_ready(so)
        if not ok:
            raise B2ProtocolError("decode MB seq %d not ready on this rank (%s)" % (seq, why))
        r = self.runner
        with self.lane_scope(_hop.LANE_B):
            it = None
            if not self.is_first:
                box = self.d_boxes.pop(seq)
                it = self.make_it(box)  # top level under R-b': its .tensors touch is a device wait on the landing
            out = r.execute_model(so, it)
            if not self.is_last:
                self.lane_b.send(so, out.tensors)
            res = r.sample_tokens(grammar_output)
        self.lifecycle.note_d_done(seq)
        self.n_decode += 1
        return res
