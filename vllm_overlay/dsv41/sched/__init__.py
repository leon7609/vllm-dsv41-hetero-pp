# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 sched: the engine process's local scheduling code.

  channels.py    B2ChannelsMixin: the two channels (P, D), D43 / D44, V1; Knobs
  admission.py   AdmissionMixin: U1 (AdmitState, plan)
  ram_hooks.py   RamHooksMixin: the scheduler's side of the RAM tier, route C's row rule, the COLDDIAG boot
  engine.py      B2EngineMixin: the two-channel engine step (step_b2) and the quiesced control calls

``Scheduler`` (``v1/core/sched/scheduler.py``) inherits the first three, ``EngineCore`` (``v1/engine/core.py``) the
last; the methods kept their names.  ``d62_open`` below opens the D62 request log for ``Scheduler.__init__``.
Nothing is imported here at module level.
"""


def d62_open(path: str, call):
    """dsv41 D62: ``(recorder, call)`` for ``Scheduler.__init__``.

    ``path`` is the diagnostic ``DSV41_REQ_LOG``; empty or ``"0"`` = off: ``(None, call)`` and
    ``vllm.v1.metrics.request_log`` is not imported.  On: ``request_log.call`` and the recorder it builds (None if
    D62 is latched off).  An import failure disables D62 for this process with one warning (was the import-time
    block of ``scheduler.py``): ``(None, call)``.  ``call`` is the caller's current binding, returned unchanged when
    nothing was opened.
    """
    if path == "0":
        path = ""
    if not path:
        return None, call
    try:
        from vllm.v1.metrics.request_log import RequestRecorder, call as _d62_call
    except BaseException:
        import os

        _d62_failure = os.__dict__.setdefault("_dsv41_d62_failure", {})
        _d62_marker = object()
        if _d62_failure.setdefault("first", _d62_marker) is _d62_marker:
            _d62_failure["errors"] = 1
            try:
                from vllm.logger import init_logger

                init_logger(__name__).warning("D62 disabled after internal error")
            except BaseException:
                _d62_failure["warning_errors"] = 1
        return None, call
    return _d62_call(RequestRecorder, "__call__", path), _d62_call
