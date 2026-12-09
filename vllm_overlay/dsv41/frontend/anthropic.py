# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 frontend/anthropic: the guaranteed thinking block of the Anthropic adapter.

``AnthropicServingMessages`` (``entrypoints/anthropic/serving.py``) inherits ``EmptyThinkingMixin``: a thinking-mode
answer always carries a thinking block, empty (signature only) when the model closed ``<think>`` at once, as the
official API does.  The adapter's ``__init__`` ends with ``_dsv41_init_empty_thinking()``, which sets the flag
``_dsv41_empty_thinking`` (deepseek_v41 tokenizer mode only); the two converters there take the decision as an
argument.  The two decision methods kept their names.
"""
from typing import Any


class EmptyThinkingMixin:
    def _dsv41_init_empty_thinking(self) -> None:
        # dsv41 D56 / S14: mirror the official API's response shape -- a
        # thinking-mode answer always carries a thinking block, empty
        # (signature only) when the model closed <think> at once.
        self._dsv41_empty_thinking = (
            getattr(getattr(self, "model_config", None), "tokenizer_mode", None)
            == "deepseek_v41"
        )  # dsv41 v2: always on in deepseek_v41 mode

    def _dsv41_emit_empty_thinking(self, chat_req: Any) -> bool:
        """dsv41 D56 / S14: whether this answer gets a guaranteed thinking block."""
        return bool(
            getattr(self, "_dsv41_empty_thinking", False)
            and chat_req is not None
            and self._dsv41_thinking_on(chat_req)
        )

    @staticmethod
    def _dsv41_thinking_on(chat_req: Any) -> bool:
        """dsv41 D56: same decision as the V4.1 tokenizer wrapper (deepseek_v41.py)."""
        kwargs = dict(getattr(chat_req, "chat_template_kwargs", None) or {})
        effort = getattr(chat_req, "reasoning_effort", None)
        if effort is not None and "enable_thinking" not in kwargs:
            kwargs["enable_thinking"] = effort != "none"
        thinking = bool(kwargs.get("thinking") or kwargs.get("enable_thinking"))
        if "thinking" not in kwargs and "enable_thinking" not in kwargs:
            thinking = True
        if (effort or kwargs.get("reasoning_effort")) == "none":
            thinking = False
        return thinking
