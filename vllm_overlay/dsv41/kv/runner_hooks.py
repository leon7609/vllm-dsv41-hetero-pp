# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 kv: the model runner's RAM-tier hooks on the worker's KV connector wrapper.

``v1/worker/gpu/kv_connector.py``'s two wrappers inherit these: ``KVConnector(RamRunnerNoop)`` (no KV connector is
configured: the runner's calls do nothing) and ``ActiveKVConnector(RamRunnerHooks, KVConnector)``.  The runner calls
``ram_issue`` at a B2 P's entry (before B0w) and ``ram_fence`` after B0w (before the P's zeroing / CoW / loads /
forward); the nester polls the pump ``ram_pump_fn()`` returns.  A D's entry only pumps one chunk and never reads the
connector metadata; a D never fences (``vllm.dsv41.kv.worker``'s module docstring says why).  The bodies are the
wrapper's, moved verbatim; ``_ram_init`` is the two statements ``ActiveKVConnector.__init__`` ran last.
"""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput


class RamRunnerNoop:
    """``KVConnector`` (no KV connector configured): the runner's RAM-tier calls do nothing."""

    def ram_issue(self, scheduler_output: "SchedulerOutput") -> None:
        pass  # dsv41 v2: RAM tier, a P's entry (vllm.dsv41.kv.worker)

    def ram_fence(self, scheduler_output: "SchedulerOutput") -> None:
        pass  # dsv41 v2: RAM tier, a P's fence after B0w

    def ram_pump_fn(self):
        return None  # dsv41 v2: RAM tier, the paced-copy pump (None: no paced copies)


class RamRunnerHooks:
    """``ActiveKVConnector``: the RAM tier's entry, fence and chunk pump through the connector (``ram_issue`` /
    ``ram_fence`` / ``ram_pump_fn`` of ``vllm.dsv41.kv.connector``; a connector without them is left alone)."""

    def _ram_init(self) -> None:
        fn = getattr(self.kv_connector, "ram_pump_fn", None)  # dsv41 v2: the RAM tier's chunk pump (or None)
        self._kvo_pump = fn() if fn is not None else None  # dsv41 v2

    def ram_issue(self, scheduler_output: "SchedulerOutput") -> None:
        """dsv41 v2: a B2 P's entry, before B0w: the RAM tier's copies (vllm.dsv41.kv.worker); a D pumps a chunk."""
        if self._kvo_pump is not None and not self._disabled and getattr(scheduler_output, "b2_chan", 0) == 1:
            self._kvo_pump()  # dsv41 KVOX2: a D's entry issues the next paced KV chunk
        if self._disabled or getattr(scheduler_output, "b2_chan", 0) == 1:
            return
        meta = scheduler_output.kv_connector_metadata
        issue = getattr(self.kv_connector, "ram_issue", None)
        if meta is not None and issue is not None:
            issue(meta)

    def ram_fence(self, scheduler_output: "SchedulerOutput") -> None:
        """dsv41 v2: after B0w, before the P's zeroing / CoW / loads / forward; never a D (vllm.dsv41.kv.worker)."""
        if self._disabled or getattr(scheduler_output, "b2_chan", 0) == 1:
            return
        fence = getattr(self.kv_connector, "ram_fence", None)
        if fence is not None:
            fence()

    def ram_pump_fn(self):
        """dsv41 v2: for the B2 nester's poll (None: no paced copies); a later set_disabled() reaches it."""
        return self._ram_pump if self._kvo_pump is not None else None

    def _ram_pump(self) -> None:  # dsv41 v2
        if self._kvo_pump is not None and not self._disabled:
            self._kvo_pump()
