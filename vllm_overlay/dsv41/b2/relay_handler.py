# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 B2: the SR-K relay half of ``PPHandler`` (``v1/worker/gpu/pp_utils.py``; the v2 design, 3.1).

``PPHandler`` inherits ``SrkHandlerMixin``.  Upstream's handler relays the sampled tokens with NCCL broadcasts; on the
pipeline runtime (PP >= 2) the relay is SR-K, the host shared-memory ring keyed by micro-batch id
(``v1/worker/gpu/dsv41_shm_relay.py``).  The hooks in ``pp_utils.py``:

  __init__          ``self._srk_setup(max_num_reqs, device)`` in place: the runtime shape decides whether the ring is
                    built (``profile.pipeline()``); ``_sr`` / ``_b2`` are per instance (``_b2`` is the MB-id registry)
  receive           clearing ``_b2_last`` stays upstream, before the "no sample" early return; then
                    ``if self._sr is not None: return self._srk_receive(..., PendingRecv)``
  broadcast         ``if self._sr is not None: return self._srk_broadcast(...)``
  broadcast_drafts  ``if self._sr is not None: return self._srk_draft(draft_tokens)``

The rest is the B2 unit's relay API (``b2_*``), ``finish_no_drafts`` (the runner's "no drafts this step") and
``close`` (worker shutdown), moved verbatim.  ``PendingRecv`` is defined in ``pp_utils.py``: ``receive`` passes the
class in (rule H8: no import back from the host module).
"""
import numpy as np
import torch

from vllm.distributed.parallel_state import get_pp_group
from vllm.dsv41 import profile
from vllm.platforms import current_platform
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.input_batch import InputBatch


class SrkHandlerMixin:
    """``PPHandler``'s SR-K relay (no ``__init__``: ``_srk_setup`` builds the per-instance state)."""

    def _srk_setup(self, max_num_reqs: int, device: torch.device) -> None:
        # dsv41 SR: the shared-memory relay replaces every broadcast of PPHandler (its
        # broadcast group is created as before but never used, so its NCCL communicator
        # is never initialized). Collective over the PP gloo group.
        self._sr = None
        self._b2 = None
        if profile.pipeline():  # dsv41 v2: SR-K always (no positional ring, no switch)
            if not current_platform.is_cuda():
                raise RuntimeError("dsv41 1019 SR: the shared-memory relay needs CUDA")
            from vllm.v1.worker.gpu import dsv41_shm_relay as _sr

            self._sr = _sr.build(
                get_pp_group(),
                max_num_reqs,
                self.max_sample_len,
                device,
                self.main_stream,
            )
            # dsv41 SRK: the entries are registered by MB id, not the FIFO.
            self._b2 = {}  # mb id -> PendingRecv
            self._b2_last = None  # (mb id, rows_np, mask_np) of the last receive
            self.b2_mb_id = None  # fallback key when input_batch carries no b2_mb_id
            self.b2_lane = 0

    def _srk_draft(self, draft_tokens: torch.Tensor) -> None:
        """broadcast_drafts' SR-K part: D2H the drafts into the open keyed entry and publish it."""
        draft_tokens = draft_tokens.to(torch.int64).contiguous()
        # dsv41 SRK: the open keyed entry
        self._sr.draft_k(self.main_stream, draft_tokens, None)
        return

    def _srk_receive(self, input_batch: InputBatch, recv_drafts: bool, need_sampled_mask: np.ndarray,
                     gen_at_receive_np: np.ndarray, PendingRecv) -> bool:  # noqa: N803 (the class, rule H8)
        """receive's SR-K part: no device op; the entry is registered by MB id and landed at its apply."""
        pending = PendingRecv(
            None,
            None,
            None,
            None,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            need_sampled_mask,
            gen_at_receive_np,
        )
        # Whether this entry's drafts are real (the ring always has the columns).
        pending.dsv41_recv_drafts = recv_drafts
        # dsv41 SRK: registered by MB id
        mb, lane = self._b2_key(input_batch)
        if mb in self._b2:
            raise RuntimeError("dsv41 1020 SRK: relay receive of MB %d twice" % mb)
        pending.dsv41_sr_fp = self._sr.fp(input_batch)
        pending.dsv41_b2_lane = lane
        self._b2[mb] = pending
        self._b2_last = (mb, input_batch.idx_mapping_np, need_sampled_mask)
        return bool(need_sampled_mask.all())

    def _srk_broadcast(self, sampled_token_ids: torch.Tensor, num_sampled: torch.Tensor,
                       num_rejected: torch.Tensor, input_batch: InputBatch) -> None:
        """broadcast's SR-K part: D2H the sample into the ring on the main stream, keyed by the producing MB."""
        padded = self._sr_pad(sampled_token_ids)
        mb, lane = self._b2_key(input_batch)  # dsv41 SRK: keyed by the producing MB
        self._sr.sampled_k(
            self.main_stream,
            padded,
            num_sampled,
            num_rejected,
            input_batch,
            mb,
            lane,
        )
        return

    def close(self) -> None:
        """dsv41 SR: poison the ring (releases any parked waiter on any rank),
        drain this rank's main stream (bounded), unmap. Worker shutdown."""
        if self._sr is not None:
            self._sr.close(self.main_stream)

    def finish_no_drafts(self) -> None:
        """dsv41 SR: this step proposed no drafts (`num_spec_tokens == 0`, e.g.
        skip_drafts), so upstream sends no draft part. The ring entry opened by
        `broadcast` is published here instead (its draft bytes are never read:
        the consumers' `recv_drafts` is False). A no-op without SR."""
        if self._sr is None or not self.sampled_tokens_broadcast:
            return
        assert self.is_last_rank
        if self.max_sample_len == 1:  # already published by `broadcast`
            return
        self._sr.no_draft_k(self.main_stream)  # dsv41 SRK

    def _sr_pad(self, sampled_token_ids: torch.Tensor) -> torch.Tensor:
        """dsv41 SR: the ring's width is fixed at max_sample_len. Trailing -1
        columns are ignored: post_update reads num_sampled entries per row, with the
        tensor's stride (the consumers hand the full-width view to it)."""
        width = sampled_token_ids.shape[-1]
        if width == self.max_sample_len:
            return sampled_token_ids
        assert width < self.max_sample_len
        padded = sampled_token_ids.new_full(
            (sampled_token_ids.shape[0], self.max_sample_len), -1
        )
        padded[:, :width] = sampled_token_ids
        return padded

    # dsv41 SRK: the keyed relay's handler API (the B2 unit, R3).
    def _b2_key(self, input_batch: InputBatch) -> tuple[int, int]:
        """(mb id, lane) of the MB being sampled: input_batch.b2_mb_id / b2_chan when
        the runner sets them, else this handler's b2_mb_id / b2_lane."""
        mb = getattr(input_batch, "b2_mb_id", None)
        if mb is None:
            mb = self.b2_mb_id
        lane = getattr(input_batch, "b2_chan", None)
        if lane is None:
            lane = self.b2_lane
        if mb is None:
            raise RuntimeError("dsv41 1020 SRK: relay of an MB without b2_mb_id")
        return int(mb), int(lane)

    def b2_last_received(self):
        """dsv41 SRK: (mb id, rows_np, mask_np) registered by the last receive(),
        or None when it registered nothing."""
        return self._b2_last

    def b2_poll(self) -> bool:
        """dsv41 SRK: harvest newly published entries (non-last ranks) or post
        the backlog (last rank). Host loads and enqueues only, never waits."""
        return self._sr.poll() > 0

    def b2_bind_gate(self, gate) -> None:
        """dsv41 SRK: register b2_poll as a poller of the nester's B2Gate (once
        per relay and gate: the handlers of one rank share the relay)."""
        gates = self._sr.__dict__.setdefault("dsv41_b2_gates", [])
        if not any(g is gate for g in gates):
            gates.append(gate)
            gate.pollers.append(self.b2_poll)

    def b2_landed(self, mb_id: int) -> bool:
        """dsv41 SRK: registered here, harvested and its copy complete."""
        if mb_id not in self._b2:
            raise KeyError(
                "dsv41 1020 SRK: relay entry of MB %r was never received" % (mb_id,)
            )
        return self._sr.landed(mb_id)

    def b2_peek_host(self, mb_id: int):
        """dsv41 neon-engram-no-quiesce: read-only peek at the `dsv41_dec_host` tuple
        `b2_take(mb_id)` will deliver; returns False when all rows are excluded (no-op),
        or None if unavailable."""
        e = self._b2.get(mb_id)
        if e is None:
            return None
        rows = e.idx_mapping_np
        freed = self.req_idx_gen_np[rows] != e.gen_at_receive_np
        exclude = freed | ~e.need_sampled_mask
        if exclude.all():
            return False
        peek = getattr(self._sr, "peek_host", None)
        dec_host = peek(mb_id) if peek is not None else None
        if dec_host is None:
            return None
        return (np.where(exclude, -1, rows), *dec_host)

    def b2_take(self, mb_id: int, stream=None):
        """dsv41 SRK: apply once (popped) -> get_prev_sampled_outputs' dict, after
        the same freed-row filter, or None when no row is still valid (the entry is
        then released unread). `stream` (default main_stream) waits on the harvest."""
        e = self._b2.pop(mb_id)
        rows = e.idx_mapping_np
        freed = self.req_idx_gen_np[rows] != e.gen_at_receive_np
        exclude = freed | ~e.need_sampled_mask
        if exclude.all():
            self._sr.drop(mb_id)
            return None
        idx_mapping = e.idx_mapping
        if exclude.any():
            idx_mapping = async_tensor_h2d(
                np.where(exclude, -1, rows), device=self.device
            )
        stream = self.main_stream if stream is None else stream
        sampled_tokens, combined, draft_tokens = self._sr.take(
            stream, mb_id, len(rows), e.dsv41_sr_fp
        )
        num_sampled, num_rejected = combined.unbind(dim=0)
        dec_host = getattr(self._sr, "last_host", None)  # dsv41 neon-engram
        extra = (
            {"dsv41_dec_host": (np.where(exclude, -1, rows), *dec_host)}
            if dec_host is not None
            else {}
        )
        return dict(
            sampled_tokens=sampled_tokens,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            idx_mapping=idx_mapping,
            draft_tokens=draft_tokens if e.dsv41_recv_drafts else None,
            **extra,
        )

    def b2_gc(self, live) -> int:
        """dsv41 SRK: drop the landed registrations no live MB owns (and their
        ring data); one not landed yet stays for a later gc."""
        n = 0
        for mb in list(self._b2):
            if mb not in live and self._sr.landed(mb):
                del self._b2[mb]
                self._sr.drop(mb)
                n += 1
        return n
