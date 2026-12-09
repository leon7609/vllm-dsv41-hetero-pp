# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 frontend/d62: the D62 request-log hook of chat serving.

``OpenAIServingChat`` (``entrypoints/openai/chat_completion/serving.py``) calls ``attach_metadata`` once per request
before handing it to the engine; the Anthropic adapter inherits that path, and the URL selects the endpoint.  D62 is
on when the diagnostic ``DSV41_REQ_LOG`` is set (not "" / "0"), read through ``config.get`` on every request.
``vllm.v1.metrics.request_log`` is imported on the first request with D62 on, never at import, so with D62 off it is
not imported at all.  Only that import's result is kept (rule H9 / review SD-10): a ``config.override`` in the same
process takes effect on the next request.
"""
import os
from typing import Any

from vllm.dsv41 import config

# dsv41 D62: inherited by the Anthropic adapter; URL selects endpoint.
_d62_log: Any = None  # dsv41 v2: request_log once imported, False if that failed


def _d62_enabled() -> bool:
    # dsv41 v2: DSV41_REQ_LOG (not "" / "0") is read per request, not at import.
    global _d62_log
    if config.get("DSV41_REQ_LOG") in ("", "0"):
        return False
    if _d62_log is None:
        try:
            from vllm.v1.metrics import request_log as _d62_log
        except BaseException:
            _d62_log = False
            _d62_failure = os.__dict__.setdefault("_dsv41_d62_failure", {})
            _d62_marker = object()
            if _d62_failure.setdefault("first", _d62_marker) is _d62_marker:
                _d62_failure["errors"] = 1
                try:
                    # Written to stderr as when this ran at import (before logging).
                    os.write(2, b"WARNING D62 disabled after internal error\n")
                except BaseException:
                    _d62_failure["warning_errors"] = 1
    return _d62_log is not False


def attach_metadata(sampling_params, request, raw_request) -> None:
    """The request's D62 metadata into ``sampling_params.extra_args`` (``request_log.attach_metadata``), D62 on."""
    if _d62_enabled():
        _d62_log.call(_d62_log, "attach_metadata", sampling_params,
                      request, raw_request)
