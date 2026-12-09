# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 RPP -- decoder-side SWA bounded replay across pipeline-parallel ranks.

Upstream runs the layers from the last KV-source layer (the cut) on each prefill's trailing window only when one
pipeline stage holds the cut and every later layer.  This module is the rank-independent part of running the same
sub-batch over several stages when the cut is a stage's first layer (12,8,7,7,6: layer 20 opens rank 2).  Design,
row tables and the GPU checks: docs/ARCHITECTURE.md

dsv41 v2: fixed behaviour, no switches (route C: no prefix replay).  The cut rank writes the cut layer's KV for every
row and runs on the sub-batch; later ranks run all their layers on it (was DSV41_REPLAY_PP=1).  Every hop keeps every
row: the replay batch's rows in place, zeros elsewhere, so no transport code path differs from upstream's (was
DSV41_REPLAY_PP_WIRE=full; the rows wire is deleted).  The two-channel runtime runs with the trim: a nested decode does not disturb the outer prefill's replay starts and replay batch, B2 prefill
micro-batches trim at every size, and the agreement tag rides the lane hop's slot header (was DSV41_REPLAY_B2=1).
The trim runs with the RAM tier (was DSV41_REPLAY_KVO=1; profile.check_host checks the connector).

No torch import at module level: the model, the model state, the runner and the worker all import this.
"""
import zlib
from dataclasses import dataclass

MARK = "dsv41 1110 RPP"
# Non-tensor entry of the hop dict: (rows of the step, rows of the sub-batch, crc32 of the per-request kept lengths).
TAG_KEY = "dsv41_replay_pp"



@dataclass(frozen=True)
class RankPlan:
    """One rank's part.  ``mode``: "cut" holds the cut as its first layer, "after" lies wholly past it."""

    mode: str

    @property
    def expects_tag(self) -> bool:
        return self.mode == "after"


def rank_mode(ranges, pp_rank: int, cut: int) -> str | None:
    """"cut" / "after" for a rank that replays, None for a rank before the cut.

    ``ranges`` are every rank's [start, end) layers.  Raises ValueError unless the cut is some rank's first layer:
    the same answer on every rank, since all of them read the same partition.
    """
    if not any(start == cut and end > start for start, end in ranges):
        raise ValueError(
            "layer %d (the last KV source) is not the first layer of a pipeline stage (stages %s)"
            % (cut, ",".join("%d-%d" % (s, e - 1) for s, e in ranges))
        )
    start, end = ranges[pp_rank]
    if end <= start or end <= cut:
        return None
    return "cut" if start == cut else "after"


def tag(num_tokens: int, kept_lens) -> tuple[int, int, int]:
    """What every rank must agree on for one step: rows, sub-batch rows, the per-request kept lengths."""
    lens = [int(x) for x in kept_lens]
    crc = zlib.crc32(b"".join(n.to_bytes(4, "little") for n in lens))
    return int(num_tokens), sum(lens), crc


def check_tag(sent, model_state) -> None:
    """Raises unless the previous rank computed this step on the replay batch this rank built."""
    expect = getattr(model_state, "dsv41_rpp_expect", None)
    expect = expect() if expect is not None else None
    sent = None if sent is None else tuple(int(x) for x in sent)
    if sent != expect:
        raise RuntimeError(
            "%s: ranks disagree on the replay sub-batch of a step: the previous rank sent %r, this rank built %r "
            "(rows of the step, kept rows, crc32 of the kept lengths)" % (MARK, sent, expect)
        )


def no_batch_kv(*_args) -> None:
    """``write_batch_kv`` of a rank past the cut: its layers own sliding-window KV only, written by the kept rows."""


def receive(persistent, got, num_tokens: int, model_state):
    """The runner's copy of a hop into its persistent PP buffers, on a real step of a non-first rank.

    Checks the sender's agreement tag against this rank's own sub-batch first (host integers; a mismatch raises
    before the forward).  The copy is the runner's original expression (the full wire: every key has the step's
    rows; dsv41 v2: the rows wire's per-key row counts are gone with it).
    """
    check_tag(got.get(TAG_KEY), model_state)
    n = num_tokens
    return {k: v[:n].copy_(got[k][:n]) for k, v in persistent.items()}
