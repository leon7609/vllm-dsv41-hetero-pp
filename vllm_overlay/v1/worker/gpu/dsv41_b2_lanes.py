# SPDX-License-Identifier: Apache-2.0
# dsv41 B2
"""dsv41 B2: the lane resource layer (single stream, "bind" mode) and the NEST' stash.

The DSV counterpart of GLM's `lane_exec` LaneResources in its NESTED / g136c-bind form, reduced to what the NEST'
audit found DSV needs.  There is ONE CUDA stream; correctness comes from in-order execution plus private per-lane
copies of the runner state an outer lane-A micro-batch still reads after a nested lane-B one ran:

  lane B (decode channel) keeps the runner's ORIGINAL objects -- every FULL / breakable CUDA graph was captured on
          them: InputBuffers, the BlockTables per-batch destinations, attention metadata builder #0, the persistent
          PP receive buffers.  Boot, profiling, warm-up and capture all run "as lane B" (nothing changes then).
  lane A (prefill channel) gets private copies once B2 is activated (post-KV, after capture): InputBuffers,
          input_block_tables / input_block_table_ptrs / slot_mappings, metadata builder #1 per attention group, its
          own execute_model_state slot.  Lane A always runs eager (the runner dispatches it with need_eager) and
          reads its PP hop straight from its copy-engine landing views.

`activate(runner)` makes lane A the base lane (the busy loop's execute_model / sample_tokens are prefill-channel
messages); `lane_scope(LANE_B)` swaps the originals in for one decode unit and back.  `builder_for(group, ubatch_idx)` is what the attention-metadata build uses.

NestStash: the model's token-row buffers that live across a layer boundary (shared top-k, L20 candidates, runner-
staged Engram rows: the model adapter's `b2_nest_buffers`, B2NestAdapter below).  `stash()` copies their first W rows to a private area
before a nested decode unit (before its prologue, which writes the Engram rows), `restore()` copies them back after
the whole unit (after its send clone, since pp_topk / pp_cand are views of those buffers).  Same stream: no sync.
"""
import contextlib
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

LANE_A, LANE_B = 0, 1
STASH_ROWS = 128  # W floor; the runner raises it to the capture size and max_num_reqs * (1 + k); checked per nest


@runtime_checkable
class B2NestAdapter(Protocol):
    """Model adapter of B2 nesting (implemented by the backbone: DeepseekV4Model for DSV4.1).

    A decode micro-batch nested between two layers of a prefill forward shares the backbone with it.  What would
    conflict is model-specific; the engine asks the model through these five members (ADAPTER_MEMBERS), and refuses
    to boot when a model does not implement every one of them.  This is the seam for the next model, not a
    framework: everything else about nesting (lanes, hops, relay, lifecycle) is model-independent.
    """

    b2_layer_hook: list[Callable[[int], None] | None]
    """One-element list the layer loop reads: non-None while nesting is armed, called as hook(layer_id) after
    each decoder layer (the only place a nested decode can start)."""

    def b2_nest_buffers(self) -> list[tuple[str, Any]]:
        """Token-row buffers an outer prefill forward writes in one layer and reads in a later one, on this
        rank: their first W rows are stashed around a nested decode unit. An empty list states "none"."""
        ...

    def b2_after_nest(self) -> None:
        """Called after every nested decode unit, once the buffers are restored: drop any per-forward host state the
        unit rewrote and the stash cannot see (memos built from those buffers).  The outer prefill rebuilds them."""
        ...

    def b2_quiesce_rank(self) -> bool:
        """True on a rank whose decode prologue host-syncs the stream (the outer layers must finish first)."""
        ...

    def b2_aux_states_local(self, speculative_config, use_aux_hidden_state_outputs) -> str:
        """"" or a refusal: a drafter on this rank must not read target state nesting does not protect."""
        ...

ADAPTER_MEMBERS = ("b2_layer_hook", "b2_nest_buffers", "b2_after_nest", "b2_quiesce_rank", "b2_aux_states_local")


def adapter_missing(backbone) -> list:
    """The B2NestAdapter members `backbone` lacks (review_1116 item 9): the four methods must be callable and
    b2_layer_hook a one-element list."""
    out = []
    for name in ADAPTER_MEMBERS:
        v = getattr(backbone, name, None)
        ok = (isinstance(v, list) and len(v) == 1) if name == "b2_layer_hook" else callable(v)
        if not ok:
            out.append(name)
    return out


_state = {"lane": LANE_B, "lanes": None}


def current_lane():
    return _state["lane"]


def active():
    return _state["lanes"] is not None


def builder_for(attn_group: "AttentionGroup", ubatch_idx: int) -> int:
    """dsv41 B2: `ubatch_idx`, or 1 on lane A when the group has its lane-A builder (the drafter's groups keep
    one builder and share it: DSpark's propose is never nested).

    dsv41 v2: no shape read, so no profile.resolve is needed in the process.  The lanes are
    active only under the pipeline runtime (`activate` is reached through B2 only); while they are inactive (PP = 1;
    the pipeline runtime's profile / warm-up / capture steps) the answer is `ubatch_idx` -- under the pipeline runtime
    that is 0, production's builder there, because profile.check_host refuses ubatching.  The lane is read on every
    call: it switches between A and B while serving (rule H9)."""
    if _state["lanes"] is None:
        return ubatch_idx
    return 1 if _state["lane"] == LANE_A and len(attn_group.metadata_builders) > 1 else 0


class LaneResources:
    """The per-lane runner objects swapped by `Lanes.switch`."""

    __slots__ = ("input_buffers", "input_block_tables", "input_block_table_ptrs", "slot_mappings",
                 "execute_model_state", "num_dirty_rows")

    def __init__(self, input_buffers, input_block_tables, input_block_table_ptrs, slot_mappings):
        self.input_buffers = input_buffers
        self.input_block_tables = input_block_tables
        self.input_block_table_ptrs = input_block_table_ptrs
        self.slot_mappings = slot_mappings
        self.execute_model_state = None
        self.num_dirty_rows = 0  # BlockTables._num_dirty_rows: per forward-pass table, so per lane


class Lanes:
    def __init__(self, runner):
        import torch

        from vllm.v1.worker.gpu.input_batch import InputBuffers

        self.runner = runner
        bt = runner.block_tables
        ib = runner.input_buffers
        self.res = {
            LANE_B: LaneResources(ib, bt.input_block_tables, bt.input_block_table_ptrs, bt.slot_mappings),
            LANE_A: LaneResources(
                InputBuffers(max_num_reqs=ib.max_num_reqs, max_num_tokens=ib.max_num_tokens, device=ib.device),
                [torch.zeros_like(t) for t in bt.input_block_tables],
                None,
                torch.zeros_like(bt.slot_mappings),
            ),
        }
        a = self.res[LANE_A]
        a.input_block_table_ptrs = bt._make_ptr_tensor(a.input_block_tables)
        self.builders_added = 0

    def add_lane_a_builders(self, attn_groups, vllm_config, device):
        """Metadata builder #1 of every attention group, built post-KV with the arguments create_metadata_builders
        used for #0 (AttentionGroup in vllm/v1/worker/utils.py: builder spec from `g.kernel_block_size`, block table
        width from `get_block_table_width`), sharing #0's workspace buffer.  Returns the bytes allocated."""
        import torch

        from vllm.v1.kv_cache_interface import get_block_table_width

        m0 = torch.cuda.memory_allocated(device)
        for groups in attn_groups:
            for g in groups:
                if len(g.metadata_builders) != 1:
                    raise RuntimeError("[B2] attention group %s already has %d builders" % (g.layer_names[:1],
                                                                                         len(g.metadata_builders)))
                spec = g.kv_cache_spec
                kbs = g.kernel_block_size  # None: the builders use the manager block size (no packed kernel split)
                spec_b = spec if kbs is None else spec.copy_with_new_block_size(kbs)
                cls = g.backend.get_builder_cls()
                kw = {}
                if cls.requires_block_table_width:
                    width = get_block_table_width(
                        spec.max_num_blocks_per_req(vllm_config, vllm_config.model_config.max_model_len),
                        spec.block_size)
                    if kbs is not None:
                        width *= spec.block_size // kbs
                    kw["block_table_width"] = width
                b1 = cls(spec_b, g.layer_names, vllm_config, device, **kw)
                b0 = g.metadata_builders[0]
                if hasattr(b0, "_get_workspace_buffer") and hasattr(b1, "set_workspace_buffer"):
                    b1.set_workspace_buffer(b0._get_workspace_buffer())
                g.metadata_builders.append(b1)
                if g.kernel_block_table is not None:  # builder #0's table row is bound into lane B's captured graphs
                    g.dsv41_b2_kernel_block_table = torch.zeros_like(g.kernel_block_table)
                self.builders_added += 1
        return torch.cuda.memory_allocated(device) - m0

    def switch(self, lane):
        """Point the runner at `lane`'s objects (host-side attribute swaps only)."""
        r, bt = self.runner, self.runner.block_tables
        cur = self.res[_state["lane"]]
        cur.execute_model_state = r.execute_model_state
        cur.num_dirty_rows = bt._num_dirty_rows
        nxt = self.res[lane]
        r.input_buffers = nxt.input_buffers
        bt.input_block_tables = nxt.input_block_tables
        bt.input_block_table_ptrs = nxt.input_block_table_ptrs
        bt.slot_mappings = nxt.slot_mappings
        bt._num_dirty_rows = nxt.num_dirty_rows
        r.execute_model_state = nxt.execute_model_state
        _state["lane"] = lane

    def idle(self, lane):
        """No half-done micro-batch on `lane` (execute_model ran, sample_tokens not yet)."""
        if lane == _state["lane"]:
            return self.runner.execute_model_state is None
        return self.res[lane].execute_model_state is None


def activate(runner):
    """Build the lane layer (post-KV, post-capture) and make lane A the base lane."""
    if _state["lanes"] is not None:
        return _state["lanes"]
    lanes = Lanes(runner)
    _state["lanes"] = lanes
    lanes.switch(LANE_A)
    return lanes


@contextlib.contextmanager
def lane_scope(lane):
    lanes = _state["lanes"]
    if lanes is None:
        raise RuntimeError("[B2] lane_scope before the lane layer was activated")
    prev = _state["lane"]
    if lane == prev:
        yield
        return
    lanes.switch(lane)
    try:
        yield
    finally:
        lanes.switch(prev)


def res(lane):
    return _state["lanes"].res[lane]


class NestStash:
    """Copies of the first W rows of the model's cross-layer token-row buffers, around one nested decode unit."""

    def __init__(self, named_buffers, rows=STASH_ROWS, after_restore=None, before_stash=None):
        import torch

        self.rows = int(rows)
        self.after_restore = after_restore
        # dsv41 RPP: host state the unit's prologue rewrites and after_restore puts back (None: nothing).
        self.before_stash = before_stash
        self.bufs = []
        for name, buf in named_buffers:
            n = min(self.rows, int(buf.shape[0]))
            self.bufs.append((name, buf, torch.empty((n,) + tuple(buf.shape[1:]), dtype=buf.dtype,
                                                     device=buf.device)))
        self.depth = 0
        self.n = 0

    def nbytes(self):
        return sum(a.numel() * a.element_size() for _, _, a in self.bufs)

    def names(self):
        return [n for n, _, _ in self.bufs]

    def stash(self):
        if self.depth:
            raise RuntimeError("[B2] nested stash (a nested decode unit cannot nest again)")
        if self.before_stash is not None:  # dsv41 RPP
            self.before_stash()
        from vllm.models.deepseek_v41.common import engram_neon as _engram_neon  # dsv41 neon-engram
        _engram_neon.flush_async_h2d()  # dsv41 v2: DSV41_NEON_ENGRAM_ASYNC_H2D is always on (a no-op without tables)
        for _, buf, area in self.bufs:
            area.copy_(buf[:area.shape[0]])
        self.depth = 1
        self.n += 1

    def restore(self):
        if not self.depth:
            raise RuntimeError("[B2] restore without stash")
        for _, buf, area in self.bufs:
            buf[:area.shape[0]].copy_(area)
        try:
            if self.after_restore is not None:
                self.after_restore()
        finally:
            self.depth = 0
