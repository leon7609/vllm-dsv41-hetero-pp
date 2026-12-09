# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 frontend/billing: Claude Code's billing header in system / developer text.

The V4.1 tokenizer wrapper (``tokenizers/deepseek_v41.py``, ``_normalize_messages``) strips the header from every
system and developer message with ``strip_cc_billing_header``, and marks a developer message the strip emptied with
``HEADER_ONLY``; before encoding, ``drop_header_only_developers`` removes such a message where the vendor encoder
would render it (it asserts on an empty developer turn).  Moved here unchanged; the names lost their underscore
(they are imported across modules).
"""
import re
from typing import Any

from vllm.tokenizers.deepseek_v41_encoding import find_last_user_index

# dsv41 D53: Claude Code's first system block carries a per-request hash
# ("x-anthropic-billing-header: cc_version=...; cch=<hash>;"). Upstream drops it only
# from system text that starts with it; a router can also glue it into a line or send
# it as developer text, which leaves the hash at the head of the prompt.
CC_BILLING_HEADER = "x-anthropic-billing-header:"
_CC_BILLING_HEADER_RE = re.compile(
    r"[ \t]*x-anthropic-billing-header:(?:[ \t]*[A-Za-z_][\w.\-]*=[^;\n]*;)+[ \t]*\n*"
)
_CC_BILLING_HEADER_LINE_RE = re.compile(
    r"(?m)^[ \t]*x-anthropic-billing-header:[^\n]*(?:\n+|$)"
)


def strip_cc_billing_header(text: str) -> str:
    if CC_BILLING_HEADER not in text:
        return text
    text = _CC_BILLING_HEADER_RE.sub("", text)
    if CC_BILLING_HEADER in text:
        text = _CC_BILLING_HEADER_LINE_RE.sub("", text)
    return text


# dsv41 v2 (D9): marks a developer message whose only content was the billing header.
HEADER_ONLY = "_dsv41_header_only"


def drop_header_only_developers(
    conversation: list[dict[str, Any]], encoder_drops_early: bool
) -> list[dict[str, Any]]:
    # dsv41 v2 (D9): the encoder asserts on an empty developer turn it renders, so a
    # message the header strip emptied goes where the encoder would render it. Where
    # the encoder drops developer messages itself (thinking mode without tools, before
    # the last user turn), they stay for it to drop: those prompts keep every token.
    if not any(m.get(HEADER_ONLY) for m in conversation):
        return conversation
    last = -1
    if encoder_drops_early and not any(m.get("tools") for m in conversation):
        last = find_last_user_index(
            [{"role": "assistant"} if m.get(HEADER_ONLY) else m for m in conversation]
        )
    kept = []
    for i, m in enumerate(conversation):
        if m.pop(HEADER_ONLY, False) and i > last:
            continue
        kept.append(m)
    return kept
