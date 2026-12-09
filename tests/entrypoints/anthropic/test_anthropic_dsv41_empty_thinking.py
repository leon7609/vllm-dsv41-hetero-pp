# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 D56 / S14: a thinking-mode answer always carries a thinking block."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    ChatMessage,
)
from vllm.entrypoints.serve.engine.protocol import UsageInfo


def _chat_response(reasoning=None, content="Hi"):
    message = ChatMessage(role="assistant", content=content, reasoning=reasoning)
    return ChatCompletionResponse(
        id="chatcmpl-1",
        model="m",
        choices=[
            ChatCompletionResponseChoice(index=0, message=message, finish_reason="stop")
        ],
        usage=UsageInfo(prompt_tokens=1, total_tokens=2, completion_tokens=1),
    )


def _chunk(delta):
    return ChatCompletionStreamResponse(
        id="chatcmpl-1",
        model="m",
        choices=[
            ChatCompletionResponseStreamChoice(
                index=0, delta=delta, finish_reason=None
            )
        ],
    )


def _serving(empty_thinking=True):
    obj = MagicMock(spec=AnthropicServingMessages)
    obj._dsv41_empty_thinking = empty_thinking
    obj.message_stream_converter = (
        AnthropicServingMessages.message_stream_converter.__get__(obj)
    )
    obj.messages_full_converter = (
        AnthropicServingMessages.messages_full_converter.__get__(obj)
    )
    obj._dsv41_emit_empty_thinking = (
        AnthropicServingMessages._dsv41_emit_empty_thinking.__get__(obj)
    )
    obj._dsv41_thinking_on = AnthropicServingMessages._dsv41_thinking_on
    return obj


@pytest.mark.parametrize(
    ("kwargs", "effort", "expected"),
    [
        ({}, None, True),
        ({"thinking": True}, None, True),
        ({"enable_thinking": True}, None, True),
        ({"thinking": False}, None, False),
        ({"enable_thinking": False}, None, False),
        ({}, "none", False),
        ({"reasoning_effort": "none"}, None, False),
        ({}, "low", True),
    ],
)
def test_thinking_on(kwargs, effort, expected):
    chat_req = SimpleNamespace(chat_template_kwargs=kwargs, reasoning_effort=effort)
    assert AnthropicServingMessages._dsv41_thinking_on(chat_req) is expected


def test_full_converter_adds_empty_thinking_block():
    obj = _serving()
    result = obj.messages_full_converter(_chat_response(), True)
    types = [block.type for block in result.content]
    assert types == ["thinking", "text"]
    assert result.content[0].thinking == ""
    assert result.content[0].signature


def test_full_converter_keeps_real_reasoning():
    obj = _serving()
    result = obj.messages_full_converter(_chat_response(reasoning="plan"), True)
    assert result.content[0].type == "thinking"
    assert result.content[0].thinking == "plan"


def test_full_converter_off_by_default():
    obj = _serving()
    result = obj.messages_full_converter(_chat_response())
    assert [block.type for block in result.content] == ["text"]


def _stream_events(obj, deltas, emit, finish_reason=None):
    async def source():
        yield _chunk(DeltaMessage(role="assistant"))
        for delta in deltas:
            yield _chunk(delta)
        if finish_reason is not None:
            last = _chunk(DeltaMessage())
            last.choices[0].finish_reason = finish_reason
            yield last
            yield ChatCompletionStreamResponse(id=last.id, model=last.model, choices=[])

    async def run():
        return [
            event async for event in obj.message_stream_converter(source(), emit)
        ]

    raw = asyncio.run(run())
    events = []
    for item in raw:
        headers = dict(
            line.split(": ", 1) for line in item.strip().split("\n") if ": " in line
        )
        # Several SSE events can travel in one string (D56's empty block).
        if "event" in headers:
            for chunk in item.split("\n\n"):
                if not chunk.strip():
                    continue
                lines = dict(
                    line.split(": ", 1)
                    for line in chunk.strip().split("\n")
                    if ": " in line
                )
                events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_stream_opens_empty_thinking_block_before_text():
    obj = _serving()
    events = _stream_events(obj, [DeltaMessage(content="Hello")], True)
    starts = [
        data["content_block"]["type"]
        for name, data in events
        if name == "content_block_start"
    ]
    assert starts == ["thinking", "text"]


def test_stream_real_reasoning_opens_no_extra_block():
    obj = _serving()
    events = _stream_events(
        obj, [DeltaMessage(reasoning="plan"), DeltaMessage(content="x")], True
    )
    starts = [
        data["content_block"]["type"]
        for name, data in events
        if name == "content_block_start"
    ]
    assert starts == ["thinking", "text"]


def test_stream_without_flag_has_no_thinking_block():
    obj = _serving()
    events = _stream_events(obj, [DeltaMessage(content="Hello")], False)
    starts = [
        data["content_block"]["type"]
        for name, data in events
        if name == "content_block_start"
    ]
    assert starts == ["text"]


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("deepseek_v41", True),
        ("deepseek_v4", False),
        ("auto", False),
    ],
)
def test_model_gate(monkeypatch, mode, expected):
    # dsv41 v2: the switch is gone (always on); only the tokenizer mode gates it.
    from vllm.entrypoints.anthropic import serving as serving_module

    def fake_chat_init(self, **kwargs):
        self.model_config = SimpleNamespace(tokenizer_mode=mode)

    monkeypatch.setattr(serving_module.OpenAIServingChat, "__init__", fake_chat_init)
    monkeypatch.setattr(
        AnthropicServingMessages,
        "_should_merge_inline_system",
        classmethod(lambda cls, online_renderer: False),
    )
    monkeypatch.setattr(
        serving_module, "DisabledThinkingEffortResolver", lambda *args: None
    )
    obj = AnthropicServingMessages(
        MagicMock(),
        MagicMock(),
        "assistant",
        online_renderer=MagicMock(),
        request_logger=None,
        chat_template=None,
        chat_template_content_format="auto",
    )
    assert obj._dsv41_empty_thinking is expected


@pytest.mark.parametrize("chunk_size", [None, 1, 6], ids=["full", "stream1", "stream6"])
def test_only_think_end_at_token_limit(chunk_size):
    """dsv41 v2: a lone closing token produces one signed thinking block."""
    from tests.parser.engine.replay_harness import _test_request, replay_streaming
    from tests.parser.engine.test_deepseek_v41 import parser_for, tokenizer_for

    tokenizer, tokens = tokenizer_for("</think>", True)
    parser = parser_for(tokenizer, {})
    serving = _serving()
    if chunk_size is None:
        reasoning, content, calls = parser.parse("</think>", _test_request())
        assert not calls
        response = _chat_response(reasoning, content)
        response.choices[0].finish_reason = "length"
        result = serving.messages_full_converter(response, True)
        assert result.stop_reason == "max_tokens"
        assert [(b.type, b.thinking) for b in result.content] == [("thinking", "")]
        assert result.content[0].signature
        return

    deltas = replay_streaming(
        parser,
        tokens,
        chunk_size=chunk_size,
        prompt_token_ids=[50],
        finished_on_last=True,
    )
    events = _stream_events(
        serving, [d for d in deltas if d], True, finish_reason="length"
    )
    assert [name for name, _ in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    start, signature, stop, final = [data for _, data in events[1:-1]]
    assert start["index"] == signature["index"] == stop["index"] == 0
    assert start["content_block"] == {"type": "thinking", "thinking": ""}
    assert signature["delta"]["type"] == "signature_delta"
    assert signature["delta"]["signature"]
    assert final["delta"]["stop_reason"] == "max_tokens"
