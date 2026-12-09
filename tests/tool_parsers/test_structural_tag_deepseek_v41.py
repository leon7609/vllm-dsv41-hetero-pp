# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 L2 #16: our DeepSeek V4.1 structural tag (strict parameter schemas).

Ported from the L2 patch's tests onto the ``deepseek_v41`` key this tree
registers next to upstream's xgrammar builtin ``deepseek_v4_1``.
"""

import pytest
from xgrammar import Grammar
from xgrammar.testing import _is_grammar_accept_string

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedFunction,
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionToolsParam,
)
from vllm.tool_parsers.deepseekv41_engine_tool_parser import DeepSeekV41EngineToolParser
from vllm.tool_parsers.structural_tag_registry import (
    VLLM_BUILTIN_STRUCTURAL_TAG_MODELS,
    XGRAMMAR_BUILTIN_STRUCTURAL_TAG_MODELS,
    get_model_structural_tag,
)

_V41_BEGIN = '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
_V41_END = "</｜DSML｜ invoke>\n</｜DSML｜ calls>"


@pytest.fixture
def v41_schema_tools() -> list[ChatCompletionToolsParam]:
    return [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "get_weather",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["C", "F"]},
                        "days": {"type": "integer", "minimum": 1},
                        "zip": {"type": "string", "pattern": "[0-9]{5}"},
                    },
                    "required": ["city"],
                    "additionalProperties": False,
                },
            },
        )
    ]


def _v41_param(name: str, value: str, string: str = "true") -> str:
    return (
        f'<｜DSML｜ parameter name="{name}" string="{string}">{value}'
        "</｜DSML｜ parameter>\n"
    )


def test_v41_parser_uses_the_registered_builder():
    assert DeepSeekV41EngineToolParser.structural_tag_model == "deepseek_v41"
    assert "deepseek_v41" in VLLM_BUILTIN_STRUCTURAL_TAG_MODELS
    # Upstream's builtin key stays available unchanged for anything else.
    assert "deepseek_v4_1" in XGRAMMAR_BUILTIN_STRUCTURAL_TAG_MODELS


@pytest.mark.parametrize("choice", ["required", "get_weather"])
def test_strict_tools_constrain_parameter_schema(choice, v41_schema_tools):
    tool_choice = (
        ChatCompletionNamedToolChoiceParam(
            function=ChatCompletionNamedFunction(name=choice)
        )
        if choice == "get_weather"
        else choice
    )
    tag = get_model_structural_tag(
        "deepseek_v41", v41_schema_tools, tool_choice, reasoning=False
    )
    grammar = Grammar.from_structural_tag(tag)
    city = _v41_param("city", "Lisbon")

    def accept(body):
        return _is_grammar_accept_string(grammar, _V41_BEGIN + body + _V41_END)

    assert accept(city)
    assert accept(city + _v41_param("unit", "C") + _v41_param("days", "3", "false"))
    assert accept(city + _v41_param("zip", "12345"))
    # the string flag is accepted in either spelling for typed parameters
    assert accept(_v41_param("city", "Lisbon", "false"))
    # rejected: missing required, wrong enum value, bad pattern, non-integer
    # days, unknown parameter name, wrong order, malformed marker
    assert not accept("")
    assert not accept(city + _v41_param("unit", "K"))
    assert not accept(city + _v41_param("zip", "1234"))
    assert not accept(city + _v41_param("days", "three", "false"))
    assert not accept(city + _v41_param("undeclared", "x"))
    assert not accept(_v41_param("unit", "C") + city)
    assert not accept(city.replace("｜ parameter", "｜parameter"))
    assert not _is_grammar_accept_string(
        grammar,
        (_V41_BEGIN + city + _V41_END).replace(
            'name="get_weather"', 'name="unknown"'
        ),
    )


@pytest.mark.parametrize("strict", [False, None])
def test_non_strict_tools_keep_unconstrained_parameters(strict):
    function = {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }
    if strict is not None:
        function["strict"] = strict
    tools = [ChatCompletionToolsParam(type="function", function=function)]
    tag = get_model_structural_tag("deepseek_v41", tools, "required", reasoning=False)
    grammar = Grammar.from_structural_tag(tag)
    parameter = (
        '<｜DSML｜ parameter name="undeclared" string="false">'
        '{"nested": [true, null, 1.5]}</｜DSML｜ parameter>\n'
    )
    # Required city omitted; extra and repeated fields remain unconstrained.
    assert _is_grammar_accept_string(grammar, _V41_BEGIN + _V41_END)
    assert _is_grammar_accept_string(grammar, _V41_BEGIN + parameter * 2 + _V41_END)
    assert not _is_grammar_accept_string(
        grammar,
        _V41_BEGIN
        + parameter.replace('{"nested": [true, null, 1.5]}', "invalid")
        + _V41_END,
    )


def test_strict_tool_with_nested_object_and_ref():
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "book",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "$defs": {
                        "Span": {
                            "type": "object",
                            "properties": {
                                "start": {"type": "integer"},
                                "end": {"type": "integer"},
                            },
                            "required": ["start", "end"],
                            "additionalProperties": False,
                        }
                    },
                    "properties": {"span": {"$ref": "#/$defs/Span"}, "note": {}},
                    "required": ["span"],
                    "additionalProperties": False,
                },
            },
        )
    ]
    tag = get_model_structural_tag("deepseek_v41", tools, "required", reasoning=False)
    grammar = Grammar.from_structural_tag(tag)
    begin = '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="book">\n'
    span = _v41_param("span", '{"start": 1, "end": 2}', "false")
    assert _is_grammar_accept_string(grammar, begin + span + _V41_END)
    # untyped parameter: raw text or any JSON
    assert _is_grammar_accept_string(
        grammar, begin + span + _v41_param("note", "free text") + _V41_END
    )
    assert _is_grammar_accept_string(
        grammar, begin + span + _v41_param("note", "[1, 2]", "false") + _V41_END
    )
    assert not _is_grammar_accept_string(
        grammar, begin + _v41_param("span", '{"start": 1}', "false") + _V41_END
    )


def test_named_choice_emits_one_call(v41_schema_tools):
    tag = get_model_structural_tag(
        "deepseek_v41",
        v41_schema_tools,
        ChatCompletionNamedToolChoiceParam(
            function=ChatCompletionNamedFunction(name="get_weather")
        ),
        reasoning=False,
    )
    grammar = Grammar.from_structural_tag(tag)
    call = _V41_BEGIN + _v41_param("city", "Paris") + _V41_END
    assert _is_grammar_accept_string(grammar, call)
    double = _V41_BEGIN + _v41_param("city", "Paris")
    double += '</｜DSML｜ invoke>\n<｜DSML｜ invoke name="get_weather">\n'
    double += _v41_param("city", "Rome") + _V41_END
    assert not _is_grammar_accept_string(grammar, double)
