# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by vllm-dsv41-hetero-pp contributors (Apache-2.0).

import copy
from collections.abc import Iterator
from typing import Any

from transformers import TokenizersBackend

from vllm.dsv41.frontend.billing import (  # dsv41 v2: D53 / D9, the billing header
    CC_BILLING_HEADER as _CC_BILLING_HEADER,
    HEADER_ONLY as _HEADER_ONLY,
    drop_header_only_developers as _drop_header_only_developers,
    strip_cc_billing_header as _strip_cc_billing_header,
)
from vllm.dsv41.frontend.images import (  # dsv41 v2: the one image-token refusal
    reject_more_image_tokens_than_images as _reject_more_image_tokens_than_images,
)
from vllm.renderers.chat_utils import ChatCompletionMessageParam

from .deepseek_v41_encoding import (
    IMAGE_PLACEHOLDER,
    REASONING_EFFORT_MAPPINGS,
    encode_messages,
)
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike


def _reject_image_placeholder(text: Any) -> None:
    # dsv41 v2: text that spells the image token is accepted, as in 1109b (upstream
    # answers 400); _reject_more_image_tokens_than_images is the one refusal left.
    return


def _normalize_messages(
    messages: list[ChatCompletionMessageParam],
) -> list[dict[str, Any]]:
    # vLLM additions to the reference: Responses API part types, image_pil,
    # tool_reference, and ValueError (400) instead of the reference's asserts.
    result: list[dict[str, Any]] = []
    for original_message in messages:
        content = original_message.get("content")
        if isinstance(content, Iterator):
            original_message["content"] = list(content)
        result.append(dict(copy.deepcopy(original_message)))
    image_idx = 0
    for message in result:
        image_indices = message["_image_indices"] = []
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError(f"Invalid role: {role}")
        if "reasoning" in message:
            message["reasoning_content"] = message["reasoning"]
        _reject_image_placeholder(message.get("reasoning_content"))
        strip_header = role in ("system", "developer")  # dsv41 v2: always on
        content = message.get("content")
        if isinstance(content, str):
            if strip_header:
                stripped = _strip_cc_billing_header(content)
                if role == "developer" and content and not stripped:  # dsv41 v2: D9
                    message[_HEADER_ONLY] = True
                message["content"] = content = stripped
            _reject_image_placeholder(content)
        elif isinstance(content, list):
            parts = []
            header_stripped = False  # dsv41 v2: D9
            for block in content:
                part_type = block.get("type")
                if part_type in ("text", "input_text", "output_text"):
                    text = block.get("text", "")
                    if strip_header and text and _CC_BILLING_HEADER in text:
                        text = _strip_cc_billing_header(text)
                        header_stripped = True  # dsv41 v2: D9
                        if not text.strip():
                            continue
                    _reject_image_placeholder(text)
                    parts.append(text)
                elif part_type in (
                    "image_url",
                    "input_image",
                    "image_pil",
                    "image_embeds",
                ):
                    parts.append(IMAGE_PLACEHOLDER)
                    image_indices.append(image_idx)
                    image_idx += 1
                elif part_type == "tool_reference":
                    # The system prompt already lists every tool, deferred
                    # ones included, so the name is all the model needs.
                    _reject_image_placeholder(block.get("name"))
                    parts.append(block.get("name", ""))
                else:
                    raise ValueError(
                        "DeepSeek V4.1 supports text and image content only; "
                        f"got {part_type!r}"
                    )
            if image_indices:  # dsv41 v2: the one image-token refusal, always on
                _reject_more_image_tokens_than_images(parts, len(image_indices))
            message["content"] = "\n\n".join(parts)
            if role == "developer" and header_stripped and not message["content"]:
                message[_HEADER_ONLY] = True  # dsv41 v2: D9

    return result


def get_deepseek_v41_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """Wrap an HF tokenizer with the V4.1 prompt encoder."""
    wrapped = copy.copy(tokenizer)
    added_vocab = tokenizer.get_added_vocab()

    class _DeepseekV41Tokenizer(tokenizer.__class__):  # type: ignore
        def apply_chat_template(
            self,
            messages: list[ChatCompletionMessageParam],
            tools: list[dict[str, Any]] | None = None,
            image_order: list[int] | None = None,
            **kwargs,
        ) -> str | list[int]:
            # The generic renderer's conversation has already flattened text
            # parts with '\n'. V4.1 encodes the original messages with '\n\n'.
            conversation = _normalize_messages(messages)
            if tools:
                system = next((m for m in conversation if m["role"] == "system"), None)
                if system is None:
                    system = {"role": "system", "content": ""}
                    conversation.insert(0, system)
                system["tools"] = tools

            thinking = bool(kwargs.get("thinking") or kwargs.get("enable_thinking"))
            if "thinking" not in kwargs and "enable_thinking" not in kwargs:
                thinking = True
            effort = kwargs.get("reasoning_effort")
            if effort == "none":
                thinking = False
                effort = None
            if effort is None:
                effort = "high"
            if not (
                (type(effort) is int and 1 <= effort <= 100)
                or (isinstance(effort, str) and effort in REASONING_EFFORT_MAPPINGS)
            ):
                raise ValueError(
                    "DeepSeek V4.1 reasoning_effort must be one of "
                    f"{', '.join(REASONING_EFFORT_MAPPINGS)} "
                    "or an integer within [1, 100] in chat_template_kwargs"
                )

            continue_final_message = kwargs.get("continue_final_message", False)
            # Preserve the final role for the encoder's continuation check.
            if not continue_final_message or (
                conversation and conversation[-1]["role"] == "assistant"
            ):
                conversation = _drop_header_only_developers(  # dsv41 v2: D9
                    conversation, thinking and kwargs.get("drop_thinking", True)
                )
            prompt = encode_messages(
                conversation,
                thinking_mode="thinking" if thinking else "chat",
                drop_thinking=kwargs.get("drop_thinking", True),
                reasoning_effort=effort,
                image_order=image_order,
                add_generation_prompt=kwargs.get("add_generation_prompt", True),
                continue_final_message=continue_final_message,
            )
            if kwargs.get("tokenize", True):
                tokenizer_kwargs = {
                    key: kwargs[key]
                    for key in ("truncation", "max_length")
                    if key in kwargs
                }
                return self.encode(prompt, add_special_tokens=False, **tokenizer_kwargs)
            return prompt

        def num_special_tokens_to_add(self) -> int:
            return len(self.encode(""))

        def get_added_vocab(self) -> dict[str, int]:
            return added_vocab.copy()

        def __reduce__(self):
            return get_deepseek_v41_tokenizer, (tokenizer,)

    _DeepseekV41Tokenizer.__name__ = f"DSV41{tokenizer.__class__.__name__}"
    wrapped.__class__ = _DeepseekV41Tokenizer
    return wrapped


class DeepseekV41Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:  # type: ignore[override]
        tokenizer = TokenizersBackend.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_deepseek_v41_tokenizer(tokenizer))
