# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 malformed tool-call recovery (dsv41-specific behaviour).

These semantics are V4.1-only: ``deepseek_v4_config`` keeps upstream's rules
(see the module-level tests at the end).
"""

import json

import pytest

from tests.parser.engine.conftest import make_mock_tokenizer
from tests.parser.engine.streaming_helpers import (
    collect_content,
    collect_function_name,
    collect_tool_arguments,
    simulate_tool_streaming,
)
from vllm.parser.deepseek_v4 import DeepSeekV4Parser, deepseek_v4_config
from vllm.parser.deepseek_v41 import (
    DSML_INVOKE_END,
    DSML_INVOKE_PREFIX,
    DSML_PARAM_CLOSE,
    DSML_PARAM_START,
    DSML_TOOL_END,
    DSML_TOOL_START,
    DeepSeekV41Parser,
    deepseek_v41_config,
)
from vllm.parser.engine.parser_engine_config import ParserState

_THINK_START_ID = 50
_THINK_END_ID = 51
INVOKE_NAME_END = '">'


def _param(name: str, is_str: str, value: str) -> str:
    return f'{DSML_PARAM_START} name="{name}" string="{is_str}">{value}{DSML_PARAM_CLOSE}'


def _make_tool(name, properties):
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionToolsParam,
    )

    return ChatCompletionToolsParam(
        type="function",
        function={
            "name": name,
            "parameters": {"type": "object", "properties": properties},
        },
    )


def _invoke(name, *params):
    body = "\n".join(_param(n, s, v) for n, s, v in params)
    return f"{DSML_INVOKE_PREFIX}{name}{INVOKE_NAME_END}\n{body}\n{DSML_INVOKE_END}"


def _recovery_tool():
    return _make_tool("get_weather", {"city": {"type": "string"}})


def _recovery_invoke(name="get_weather", city="Seoul"):
    return _invoke(name, ("city", "true", city))


@pytest.fixture
def mock_tokenizer():
    return make_mock_tokenizer({"<think>": _THINK_START_ID, "</think>": _THINK_END_ID})


def _content_parser(tokenizer, *tools):
    return DeepSeekV41Parser(
        tokenizer, tools=list(tools), chat_template_kwargs={"thinking": False}
    )


class TestMalformedWrapperRecovery:
    def test_missing_start_wrapper_recovers_declared_tool(
        self, mock_tokenizer, mock_request
    ):
        tool = _recovery_tool()
        mock_request.tools = [tool]
        parser = DeepSeekV41Parser(mock_tokenizer, tools=[tool])

        result = parser.extract_tool_calls(
            _recovery_invoke() + DSML_TOOL_END, mock_request
        )

        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].function.name == "get_weather"
        assert json.loads(result.tool_calls[0].function.arguments) == {"city": "Seoul"}

    def test_corrupted_start_wrapper_still_recovers_invoke(
        self, mock_tokenizer, mock_request
    ):
        tool = _recovery_tool()
        mock_request.tools = [tool]
        parser = DeepSeekV41Parser(mock_tokenizer, tools=[tool])
        text = "<｜DSML｜ toolcalls>\n" + _recovery_invoke() + "\n" + DSML_TOOL_END

        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        assert result.tool_calls[0].function.name == "get_weather"

    def test_undeclared_orphan_invoke_stays_content(self, mock_tokenizer, mock_request):
        tool = _recovery_tool()
        mock_request.tools = [tool]
        parser = _content_parser(mock_tokenizer, tool)
        # No parameter of a declared tool, so the headless inference (L2 #17)
        # cannot claim it either: restored as text.
        text = _invoke("not_declared", ("zip", "true", "x")) + DSML_TOOL_END

        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is False
        assert result.tool_calls == []
        assert result.content == text

    def test_undeclared_name_with_identifying_params_is_inferred(
        self, mock_tokenizer, mock_request
    ):
        """1109b behaviour: an undeclared name whose parameters name a declared
        tool uniquely is treated as headless and inferred (L2 #17)."""
        tool = _recovery_tool()
        mock_request.tools = [tool]
        parser = _content_parser(mock_tokenizer, tool)
        text = _recovery_invoke(name="not_declared") + DSML_TOOL_END

        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        assert [call.function.name for call in result.tool_calls] == ["get_weather"]
        assert json.loads(result.tool_calls[0].function.arguments) == {"city": "Seoul"}

    def test_orphan_invoke_without_tools_stays_content(
        self, mock_tokenizer, mock_request
    ):
        parser = _content_parser(mock_tokenizer)
        text = _recovery_invoke() + DSML_TOOL_END

        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is False
        assert result.content == text

    def test_request_without_tools_does_not_reuse_prior_tool_names(
        self, mock_tokenizer, mock_request
    ):
        tool = _recovery_tool()
        parser = _content_parser(mock_tokenizer, tool)
        text = _recovery_invoke() + DSML_TOOL_END

        mock_request.tools = [tool]
        first = parser.extract_tool_calls(text, mock_request)
        mock_request.tools = []
        second = parser.extract_tool_calls(text, mock_request)

        assert first.tools_called is True
        assert second.tools_called is False
        assert second.tool_calls == []
        assert second.content == text

    def test_tool_choice_none_disables_recovery(self, mock_tokenizer, mock_request):
        tool = _recovery_tool()
        mock_request.tools = [tool]
        mock_request.tool_choice = "none"
        parser = _content_parser(mock_tokenizer, tool)
        text = _recovery_invoke() + DSML_TOOL_END

        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is False
        assert result.content == text

    def test_truncated_candidate_flushes_as_content(self, mock_tokenizer, mock_request):
        tool = _recovery_tool()
        mock_request.tools = [tool]
        parser = _content_parser(mock_tokenizer, tool)
        text = "Docs quote " + DSML_INVOKE_PREFIX + "get_wea"

        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is False
        assert result.content == text

    def test_valid_name_without_invoke_end_stays_content(
        self, mock_tokenizer, mock_request
    ):
        """L2 #4: a provisional call commits only at the invoke end."""
        tool = _recovery_tool()
        mock_request.tools = [tool]
        parser = _content_parser(mock_tokenizer, tool)
        text = (
            f"{DSML_INVOKE_PREFIX}get_weather{INVOKE_NAME_END}\n"
            f"{_param('city', 'true', 'Seoul')}"
        )

        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is False
        assert result.content == text

    def test_truncated_recovery_drops_eos_special_token(self, mock_request):
        """L2 #6: a dropped special token never enters the recovery buffer."""
        eos_text = "<｜end▁of▁sentence｜>"
        eos_id = 128801
        tokenizer = make_mock_tokenizer(
            {"<think>": _THINK_START_ID, "</think>": _THINK_END_ID, eos_text: eos_id}
        )
        tool = _recovery_tool()
        mock_request.tools = [tool]
        parser = _content_parser(tokenizer, tool)
        text = (
            f"{DSML_INVOKE_PREFIX}get_weather{INVOKE_NAME_END}\n"
            f"{_param('city', 'true', 'Seoul')}"
        )

        assert parser._engine.feed(text, []) == []
        events = parser._engine.feed(eos_text, [eos_id])
        events.extend(parser._engine.finish())

        assert "".join(event.value for event in events if event.value) == text

    def test_tool_end_without_invoke_end_stays_content(
        self, mock_tokenizer, mock_request
    ):
        tool = _recovery_tool()
        mock_request.tools = [tool]
        parser = _content_parser(mock_tokenizer, tool)
        text = (
            f"{DSML_INVOKE_PREFIX}get_weather{INVOKE_NAME_END}\n"
            f"{_param('city', 'true', 'Seoul')}\n"
            f"{DSML_TOOL_END}"
        )

        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is False
        assert result.content == text

    def test_recovered_invoke_preserves_trailing_content_without_tool_end(
        self, mock_tokenizer, mock_request
    ):
        """L2 #5: text after a recovered invoke stays content."""
        tool = _recovery_tool()
        mock_request.tools = [tool]
        parser = _content_parser(mock_tokenizer, tool)

        result = parser.extract_tool_calls(_recovery_invoke() + " Done.", mock_request)

        assert result.tools_called is True
        assert [call.function.name for call in result.tool_calls] == ["get_weather"]
        assert result.content == " Done."

    def test_recovered_parallel_invokes_validate_each_declared_tool(
        self, mock_tokenizer, mock_request
    ):
        weather = _recovery_tool()
        forecast = _make_tool("get_forecast", {"city": {"type": "string"}})
        tools = [weather, forecast]
        mock_request.tools = tools
        parser = _content_parser(mock_tokenizer, *tools)
        text = (
            _recovery_invoke()
            + _recovery_invoke(name="get_forecast")
            + DSML_TOOL_END
        )

        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        assert [call.function.name for call in result.tool_calls] == [
            "get_weather",
            "get_forecast",
        ]

    def test_recovered_parallel_invoke_rejects_undeclared_second_tool(
        self, mock_tokenizer, mock_request
    ):
        tool = _recovery_tool()
        mock_request.tools = [tool]
        parser = _content_parser(mock_tokenizer, tool)
        rejected = _invoke("not_declared", ("zip", "true", "x"))
        text = _recovery_invoke() + rejected + DSML_TOOL_END

        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        assert [call.function.name for call in result.tool_calls] == ["get_weather"]
        assert result.content == rejected

    def test_streaming_orphan_invoke_recovers_after_split_marker(
        self, mock_tokenizer, mock_request
    ):
        tool = _recovery_tool()
        mock_request.tools = [tool]
        parser = _content_parser(mock_tokenizer, tool)
        chunks = [
            "Checking.\n",
            "<｜DSML",
            '｜ invoke name="get_weather">',
            f"\n{_param('city', 'true', 'Seoul')}\n",
            DSML_INVOKE_END,
            DSML_TOOL_END,
        ]

        results = simulate_tool_streaming(parser, mock_request, chunks)

        assert collect_function_name(results) == "get_weather"
        assert json.loads(collect_tool_arguments(results)) == {"city": "Seoul"}
        assert collect_content(results) == "Checking.\n"

    def test_streaming_tool_end_without_invoke_end_stays_content(
        self, mock_tokenizer, mock_request
    ):
        tool = _recovery_tool()
        mock_request.tools = [tool]
        parser = _content_parser(mock_tokenizer, tool)
        chunks = [
            f"{DSML_INVOKE_PREFIX}get_weather{INVOKE_NAME_END}\n",
            f"{_param('city', 'true', 'Seoul')}\n",
            DSML_TOOL_END,
        ]

        results = simulate_tool_streaming(parser, mock_request, chunks)

        assert collect_function_name(results) is None
        assert collect_tool_arguments(results) == ""
        assert collect_content(results) == "".join(chunks)

    def test_reasoning_invoke_ends_reasoning_and_recovers(
        self, mock_tokenizer, mock_request
    ):
        """L2 #3: a bare invoke while still reasoning (upstream: CONTENT only)."""
        tool = _recovery_tool()
        mock_request.tools = [tool]
        parser = DeepSeekV41Parser(mock_tokenizer, tools=[tool])

        chunks = ["still thinking ", _recovery_invoke()]
        results = simulate_tool_streaming(parser, mock_request, chunks)

        assert collect_function_name(results) == "get_weather"
        assert json.loads(collect_tool_arguments(results)) == {"city": "Seoul"}
        assert collect_content(results) == ""


class TestLenientWrapperSpelling:
    """L2 #12: near-miss outer wrapper spellings parse like the exact one."""

    @pytest.mark.parametrize("wrapper", ["<｜DSML｜calls>", "<｜DSML｜_calls>"])
    def test_near_miss_wrapper_parses_like_exact(
        self, mock_tokenizer, mock_request, wrapper
    ):
        tool = _recovery_tool()
        mock_request.tools = [tool]
        parser = _content_parser(mock_tokenizer, tool)
        end_wrapper = "</" + wrapper[1:]
        text = wrapper + "\n" + _recovery_invoke() + "\n" + end_wrapper

        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        assert json.loads(result.tool_calls[0].function.arguments) == {"city": "Seoul"}
        assert not (result.content or "").strip()

    @pytest.mark.parametrize("wrapper", ["<｜DSML｜calls>", "<｜DSML｜_calls>"])
    def test_near_miss_wrapper_streaming_no_leak(
        self, mock_tokenizer, mock_request, wrapper
    ):
        tool = _recovery_tool()
        mock_request.tools = [tool]
        parser = _content_parser(mock_tokenizer, tool)
        end_wrapper = "</" + wrapper[1:]
        chunks = [wrapper, "\n", _recovery_invoke(), "\n", end_wrapper]

        results = simulate_tool_streaming(parser, mock_request, chunks)

        assert collect_function_name(results) == "get_weather"
        assert json.loads(collect_tool_arguments(results)) == {"city": "Seoul"}
        assert "DSML" not in collect_content(results)

    @pytest.mark.parametrize(
        "spelling", ["<｜DSML｜calls>", "<｜DSML｜_calls>", "</｜DSML｜calls>"]
    )
    def test_lenient_spelling_is_a_v41_terminal_only(self, spelling):
        assert spelling in deepseek_v41_config().terminal_literals
        assert spelling not in deepseek_v4_config().terminal_literals


def test_content_after_wrapper_stays_content_on_v41(mock_tokenizer, mock_request):
    """L2 #5 / upstream #55954: V4.1 keeps text after the closing wrapper."""
    tool = _recovery_tool()
    mock_request.tools = [tool]
    parser = _content_parser(mock_tokenizer, tool)
    text = (
        DSML_TOOL_START
        + "\n"
        + _recovery_invoke()
        + "\n"
        + DSML_TOOL_END
        + "trailing text"
    )

    result = parser.extract_tool_calls(text, mock_request)

    assert result.tools_called is True
    assert result.content == "trailing text"


def test_v4_config_keeps_upstream_rules():
    """The V4.1 rules are scoped: upstream's V4 table is untouched."""
    config = deepseek_v4_config()
    assert (ParserState.REASONING, "INVOKE_PREFIX") not in config.transitions
    assert not config.transitions[
        (ParserState.CONTENT, "INVOKE_PREFIX")
    ].provisional_tool_call
    assert not config.transitions[
        (ParserState.TOOL_ARGS, "INVOKE_END")
    ].commit_provisional_tool_call
    assert (
        config.transitions[(ParserState.TOOL_ARGS, "TOOL_END")].next_state
        == ParserState.TOOL_BETWEEN
    )
    assert (ParserState.TOOL_BETWEEN, "TOOL_START") in config.transitions


def test_v4_parser_has_no_recovery_validator(mock_tokenizer):
    parser = DeepSeekV4Parser(mock_tokenizer, tools=[_recovery_tool()])
    assert parser._engine.recovery_tool_name_validator is None


def test_v41_recovery_transitions():
    config = deepseek_v41_config()
    assert config.transitions[
        (ParserState.REASONING, "INVOKE_PREFIX")
    ].provisional_tool_call
    assert config.transitions[
        (ParserState.CONTENT, "INVOKE_PREFIX")
    ].provisional_tool_call
    assert config.transitions[
        (ParserState.TOOL_ARGS, "INVOKE_END")
    ].commit_provisional_tool_call
    assert (
        config.transitions[(ParserState.TOOL_ARGS, "TOOL_END")].next_state
        == ParserState.CONTENT
    )
    assert (ParserState.TOOL_BETWEEN, "TOOL_START") not in config.transitions


# Hybrid Anthropic-XML / DSML tool-call recovery fixtures (synthetic examples).
_BASH_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {
                "type": "object",
                "required": ["command", "i"],
                "properties": {
                    "command": {"type": "string"},
                    "i": {"type": "string"},
                    "timeout": {"type": "number"},
                },
            },
        },
    }
]
# Variant A: the invoke is a plain ``<parameter name="bash">`` with a real
# ``<parameter name="command">`` child.
_HYBRID_A = (
    "Checking configuration files:\n\n"
    '<parameter name="bash">\n'
    '<parameter name="command">cd /workspace && grep -rn app.conf . | head</parameter>\n'
    '<parameter name="i">Searching app.conf entries</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="timeout" string="false">60</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
)
# Variant B: invoke and command fused into
# ``<parameter name="bash">COMMAND</…parameter>``.
_HYBRID_B = (
    "Restarting the service:\n\n"
    '<parameter name="bash">systemctl restart demo-worker; echo done</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="i" string="true">Restarting demo worker</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="timeout" string="false">200</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
)
_HYBRID_CASES = [
    (
        _HYBRID_A,
        "Checking configuration files:",
        {
            "command": "cd /workspace && grep -rn app.conf . | head",
            "i": "Searching app.conf entries",
            "timeout": 60,
        },
    ),
    (
        _HYBRID_B,
        "Restarting the service:",
        {
            "command": "systemctl restart demo-worker; echo done",
            "i": "Restarting demo worker",
            "timeout": 200,
        },
    ),
]


@pytest.fixture
def harness():
    from tests.parser.engine.replay_harness import (
        MockTokenizer,
        _test_request,
        collect_output,
        replay_streaming,
    )

    def tokens_for(text):
        vocab = {"<think>": 50, "</think>": 51}
        tokens = []
        while text:
            special = next((m for m in vocab if text.startswith(m)), None)
            piece = special or text[0]
            tokens.append((vocab[piece] if special else 100 + len(tokens), piece))
            text = text[len(piece) :]
        return MockTokenizer(vocab, tokens), tokens

    def parse(text, tools):
        tokenizer, tokens = tokens_for(text)
        parser = DeepSeekV41Parser(
            tokenizer, tools=tools, chat_template_kwargs={"thinking": False}
        )
        return parser.parse(
            text,
            _test_request(tools=tools),
            enable_auto_tools=True,
            model_output_token_ids=[tid for tid, _ in tokens],
        )

    def stream(text, tools, chunk_size):
        tokenizer, tokens = tokens_for(text)
        parser = DeepSeekV41Parser(
            tokenizer, tools=tools, chat_template_kwargs={"thinking": False}
        )
        return collect_output(
            replay_streaming(
                parser,
                tokens,
                chunk_size=chunk_size,
                finished_on_last=True,
                tools=tools,
                prompt_token_ids=[51],
            )
        )

    return parse, stream


class TestHybridHealing:
    @pytest.mark.parametrize(("text", "preamble", "expected"), _HYBRID_CASES)
    def test_hybrid_call_is_healed(self, harness, text, preamble, expected):
        parse, _ = harness
        _reasoning, content, calls = parse(text, _BASH_TOOL)
        assert [call.name for call in calls] == ["bash"]
        assert json.loads(calls[0].arguments) == expected
        assert (content or "").strip() == preamble
        for marker in ("DSML", "<parameter", "<invoke", "</invoke>", "</calls>"):
            assert marker not in (content or "")

    @pytest.mark.parametrize("chunk_size", [1, 7, 10000])
    def test_hybrid_call_is_healed_streaming(self, harness, chunk_size):
        _, stream = harness
        output = stream(_HYBRID_A, _BASH_TOOL, chunk_size)
        assert [call["name"] for call in output.tool_calls] == ["bash"]
        assert json.loads(output.tool_calls[0]["arguments"]) == _HYBRID_CASES[0][2]
        for marker in ("DSML", "<parameter", "<invoke"):
            assert marker not in output.content

    def test_plain_markup_in_prose_is_not_a_tool_call(self, harness):
        parse, _ = harness
        text = 'Use it like <parameter name="foo">bar</parameter> in your prompt.'
        _reasoning, content, calls = parse(text, _BASH_TOOL)
        assert not calls
        assert content == text

    def test_hybrid_terminals_are_v41_only(self):
        assert '<invoke name="' in deepseek_v41_config().terminal_literals
        assert '<parameter name="' in deepseek_v41_config().terminal_literals
        assert '<invoke name="' not in deepseek_v4_config().terminal_literals

    def test_open_value_extender_refuses_hybrid_blobs(self):
        """#58780's extender: not for a blob the healer reshapes."""
        extender = deepseek_v41_config().arg_value_extender
        hybrid = '<parameter name="command">ls</parameter>'
        assert extender(hybrid) is None

    def test_open_value_extender_stops_at_a_plain_opener(self):
        """A plain opener inside a streamed value holds, and the next delta
        with a ``>`` goes through the conversion (hence None)."""
        extender = deepseek_v41_config().arg_value_extender
        extend = extender('<｜DSML｜ parameter name="text" string="true">abc')
        assert extend is not None
        assert extend("def") == "def"
        assert extend('<parameter name="') == ""
        assert extend('x">') is None

    def test_hybrid_opener_inside_streamed_value_keeps_valid_json(
        self, harness, mock_request, mock_tokenizer
    ):
        """dsv41 v2: a closed DSML value retains its literal XML."""
        tools = [_make_tool("write", {"content": {"type": "string"}})]
        mock_request.tools = tools
        parser = _content_parser(mock_tokenizer, *tools)
        value = "x" * 20 + '<parameter name="z">q</parameter>' + "y" * 20
        text = (
            f'{DSML_TOOL_START}\n{DSML_INVOKE_PREFIX}write{INVOKE_NAME_END}\n'
            + _param("content", "true", value)
            + f"\n{DSML_INVOKE_END}\n{DSML_TOOL_END}"
        )
        chunks = [text[i : i + 4] for i in range(0, len(text), 4)]
        results = simulate_tool_streaming(parser, mock_request, chunks)
        args = collect_tool_arguments(results)
        assert json.loads(args) == {"content": value}


# Headless calls (L2 #17): no invoke opener and no tool name, only parameters.
_HEADLESS_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {
                "type": "object",
                "required": ["command", "i"],
                "properties": {"command": {"type": "string"}, "i": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "proc",
            "parameters": {
                "type": "object",
                "required": ["op", "i"],
                "properties": {
                    "i": {"type": "string"},
                    "op": {"type": "string"},
                    "name": {"type": "string"},
                    "application": {"type": "string"},
                    "args": {"type": "array"},
                },
            },
        },
    },
]
# The command is the fused first parameter; `command` belongs only to `bash`.
_HEADLESS_BASH = (
    "Now fixing your device:\n\n"
    '<parameter name="command" string="true">cd /srv && ls</parameter>\n'
    '<parameter name="i">Listing the tree</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
)
# The first parameter is the shared `i`; the tool resolves on `op`/`application`.
_HEADLESS_PROC = (
    "Starting the build:\n\n"
    '<parameter name="i">Starting the image build</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="op" string="true">start</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="name" string="true">build-x</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="application" string="true">./b.sh</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="args" string="false">["x"]</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
)


class TestHeadless:
    @pytest.mark.parametrize(
        ("text", "preamble", "tool", "expected"),
        [
            (
                _HEADLESS_BASH,
                "Now fixing your device:",
                "bash",
                {"command": "cd /srv && ls", "i": "Listing the tree"},
            ),
            (
                _HEADLESS_PROC,
                "Starting the build:",
                "proc",
                {
                    "i": "Starting the image build",
                    "op": "start",
                    "name": "build-x",
                    "application": "./b.sh",
                    "args": ["x"],
                },
            ),
        ],
    )
    def test_headless_call_recovered(self, harness, text, preamble, tool, expected):
        parse, _ = harness
        _reasoning, content, calls = parse(text, _HEADLESS_TOOLS)
        assert [call.name for call in calls] == [tool]
        assert json.loads(calls[0].arguments) == expected
        assert (content or "").strip() == preamble
        for marker in ("DSML", "<parameter", "</invoke>", "</calls>"):
            assert marker not in (content or "")

    @pytest.mark.parametrize("chunk_size", [1, 7, 10000])
    def test_headless_call_recovered_streaming(self, harness, chunk_size):
        _, stream = harness
        output = stream(_HEADLESS_PROC, _HEADLESS_TOOLS, chunk_size)
        assert [c["name"] for c in output.tool_calls] == ["proc"]
        assert json.loads(output.tool_calls[0]["arguments"])["op"] == "start"
        for marker in ("DSML", "<parameter"):
            assert marker not in output.content

    def test_unidentifiable_headless_block_is_restored_as_text(self, harness):
        parse, _ = harness
        text = (
            "Doing it:\n\n"
            '<parameter name="zzz" string="true">v</｜DSML｜ parameter>\n'
            '<｜DSML｜ parameter name="qqq" string="true">w</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        )
        _reasoning, content, calls = parse(text, _HEADLESS_TOOLS)
        assert not calls
        assert "zzz" in (content or "") and "qqq" in (content or "")

    def test_headless_flag_is_v41_parser_only(self, mock_tokenizer):
        v41 = DeepSeekV41Parser(mock_tokenizer, tools=[_recovery_tool()])
        v4 = DeepSeekV4Parser(mock_tokenizer, tools=[_recovery_tool()])
        assert v41._engine.recovery_headless_enabled is True
        assert v4._engine.recovery_headless_enabled is False
