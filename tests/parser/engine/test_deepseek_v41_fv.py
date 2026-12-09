# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 v2: replay through the registered reasoning and tool adapters."""

import json
import re

import pytest

from tests.parser.engine.replay_harness import (
    MockTokenizer,
    _test_request,
    collect_output,
    replay_streaming,
)
from tests.parser.engine.test_deepseek_v41 import parser_for, tokenizer_for

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Write",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["file_path", "content"],
            },
        },
    }
]


def _param(name, value):
    return (
        f'<｜DSML｜ parameter name="{name}" string="true">{value}</｜DSML｜ parameter>'
    )


def _wrap(
    body, closer="</｜DSML｜ invoke>", calls_closer="</｜DSML｜ calls>", name="Write"
):
    return (
        f'<｜DSML｜ calls>\n<｜DSML｜ invoke name="{name}">\n'
        f"{body}{closer}\n{calls_closer}"
    )


_HEADLESS = (
    '<parameter name="file_path">a</parameter>'
    '<parameter name="content">value</parameter></invoke>'
)
_BARE = '<invoke name="Write">' + _HEADLESS
_ARGS = {"file_path": "a", "content": "value"}
_EXAMPLE = (
    'Here is the XML:\n```xml\n<invoke name="Write"><parameter name="content">'
    'example</parameter><parameter name="file_path">example.xml</parameter>'
    "</invoke>\n```"
)
_DSML_OPEN = '<｜DSML｜ parameter name="content" string="true">'
_NESTED = '<config><parameter name="mode">fast</parameter></config>'
_XMLCLOSER = '<invoke type="http"><finalize/></invoke>'


def _file_tokens(text, special_calls):
    # dsv41 AF-02: tokenize the 6,144-row file in one pass, keeping special IDs.
    special = tokenizer_for("", special_calls)[0].get_vocab()
    pattern = "|".join(map(re.escape, special)) + r"|\w+|[^\w]"
    ids = dict(special)
    tokens = []
    for piece in re.findall(pattern, text):
        tokens.append((ids.setdefault(piece, 100 + len(ids)), piece))
    return MockTokenizer(special, tokens), tokens


@pytest.fixture(params=[None, 1, 6], ids=["full", "stream1", "stream6"])
def check(request):
    def replay(
        text,
        *,
        content="",
        reasoning="Plan.",
        args=None,
        tools=_TOOLS,
        tokenize=tokenizer_for,
        special_calls=True,
        name="Write",
    ):
        tokenizer, tokens = tokenize(text, special_calls)
        parser = parser_for(tokenizer, {})
        if request.param is None:
            thought, visible, calls = parser.parse(
                text,
                _test_request(tools),
                enable_auto_tools=True,
                model_output_token_ids=[tid for tid, _ in tokens],
            )
            result = [(call.name, json.loads(call.arguments)) for call in calls or []]
        else:
            deltas = replay_streaming(
                parser,
                tokens,
                chunk_size=request.param,
                finished_on_last=True,
                tools=tools,
                prompt_token_ids=[50],
            )
            output = collect_output(deltas)
            thought, visible = output.reasoning, output.content
            result = [
                (c["name"], json.loads(c["arguments"])) for c in output.tool_calls
            ]
        assert (thought or "") == reasoning
        assert (visible or "") == content
        if isinstance(args, dict):
            args = [args]
        assert result == [(name, fields) for fields in args or []]

    return replay


@pytest.mark.parametrize(
    ("path", "xml"),
    [
        pytest.param("test.xml", _NESTED, id="nested"),
        pytest.param("sample.scxml", _XMLCLOSER, id="xmlcloser"),
        pytest.param("tab.xml", '<parameter\tname="mode">a</parameter>', id="xml-tab"),
    ],
)
def test_dsml_param_preserves_xml(check, path, xml):
    body = _param("file_path", path) + "\n" + _param("content", xml)
    check("Plan.</think>" + _wrap(body), args={"file_path": path, "content": xml})


def test_closed_xml_value_next_to_recovered_parameter(check):
    body = '<parameter name="file_path">a</parameter>' + _param("content", _NESTED)
    check("Plan.</think>" + _wrap(body), args={"file_path": "a", "content": _NESTED})


def test_example(check):
    check("Plan.</think>" + _EXAMPLE, content=_EXAMPLE)


def test_recovery_resumes_after_fence(check):
    check(
        "Plan.</think>" + _EXAMPLE + "\n" + _BARE, content=_EXAMPLE + "\n", args=_ARGS
    )


@pytest.mark.parametrize("tools", [None, _TOOLS], ids=["no-tools", "with-tools"])
def test_quote_think(check, tools):
    quote = 'The XML <invoke name="endpoint">something</invoke> is an example.'
    check(
        quote + "\n</think>Answer here",
        tools=tools,
        reasoning=quote,
        content="Answer here",
    )


def test_quoted_declared_name_with_free_text_body(check):
    quote = 'The XML <invoke name="Write">something</invoke> is an example.'
    check(quote + "</think>Answer here", reasoning=quote, content="Answer here")


def test_long_quoted_fence_contains_short_delimiter(check):
    quote = "> ````xml\n> ```\n> " + _BARE + "\n> ````\n"
    check("Plan.</think>" + quote + _BARE, content=quote, args=_ARGS)


def test_straddle(check):
    quote = 'Compare <parameter name="file_path">.'
    check(quote + "\n</think>Answer here", reasoning=quote, content="Answer here")


@pytest.mark.parametrize(
    ("boundary", "body"),
    [
        pytest.param("</think>", _HEADLESS, id="headless"),
        pytest.param("</think>", _BARE, id="bare"),
        pytest.param("", _BARE, id="implicit-reasoning-end"),
    ],
)
def test_recover_declared_tool(check, boundary, body):
    check("Plan." + boundary + body, args=_ARGS)


@pytest.mark.parametrize(
    ("body", "args"),
    [
        pytest.param(_BARE, _ARGS, id="bare"),
        pytest.param(
            _wrap(_param("content", "value")), {"content": "value"}, id="dsml"
        ),
    ],
)
def test_call_keeps_following_text(check, body, args):
    check("Plan.</think>" + body + " All done.", content=" All done.", args=args)


def test_mixed_parameters(check):
    body = _DSML_OPEN + 'value</parameter><parameter name="file_path">a</parameter>'
    check("Plan.</think>" + _wrap(body), args=_ARGS)


@pytest.mark.parametrize("closer", ["</invoke>", "</｜DSML｜ invoke>"])
def test_mixed_invoke_closes_parameter(check, closer):
    check(
        "Plan.</think>" + _wrap(_DSML_OPEN + "value", closer), args={"content": "value"}
    )


def test_standalone_xml_closer_finishes_mixed_call_at_eof(check):
    text = _wrap(_DSML_OPEN + "value", "</invoke>").split("\n</｜DSML｜ calls>")[0]
    check("Plan.</think>" + text, args={"content": "value"})


@pytest.mark.parametrize("xml", [_NESTED, _XMLCLOSER, "prefix</invoke>more XML"])
def test_unresolved_xml_at_end_of_request(check, xml):
    text = _wrap(_DSML_OPEN + xml).split("</｜DSML｜ invoke>")[0]
    check("Plan.</think>" + text, args={"content": xml})


def test_real_think_end_aborts_incomplete_dsml_candidate(check):
    quote = '<invoke name="Write">' + _DSML_OPEN + _NESTED
    check(quote + "</think>Answer here", reasoning=quote, content="Answer here")


@pytest.mark.parametrize("chunk_size", [1, 6])
def test_ambiguous_suffix_waits_for_boundary(chunk_size):
    prefix = (
        "Plan.</think>" + _wrap(_DSML_OPEN + "before").split("</｜DSML｜ invoke>")[0]
    )
    text = prefix + _NESTED
    tokenizer, tokens = tokenizer_for(text, True)
    deltas = replay_streaming(
        parser_for(tokenizer, {}),
        tokens,
        chunk_size=chunk_size,
        tools=_TOOLS,
        prompt_token_ids=[50],
    )
    output = collect_output(deltas)
    assert [c["name"] for c in output.tool_calls] == ["Write"]
    # Only the prefix preceding the ambiguous parameter may have reached the client.
    assert output.tool_calls[0]["arguments"] == '{"content": "before<config>'


# dsv41 AF-01 / AF-04: only a declared invocation can end reasoning at EOF.
@pytest.mark.parametrize(
    ("think_end", "wrapper_end"),
    [
        ("", ""),
        ("</think>", "\n</calls>"),
    ],
)
def test_mixed_invoke_at_eof(check, think_end, wrapper_end):
    body = (
        '<invoke name="Write"><parameter name="file_path">a</parameter>'
        + _DSML_OPEN
        + "value</parameter></invoke>"
    )
    check("Plan." + think_end + body + wrapper_end, args=_ARGS)


@pytest.mark.parametrize(
    "params",
    ['<parameter name="content">demo</parameter>', _HEADLESS.removesuffix("</invoke>")],
)
def test_reasoning_keeps_explicit_unknown_invoke(check, params):
    quote = f'Check <invoke name="endpoint">{params}</invoke> still private.'
    check(quote + "</think>Answer here", reasoning=quote, content="Answer here")


def test_parameter_only_call_can_still_end_reasoning(check):
    check("Plan." + _HEADLESS, args=_ARGS)


# dsv41 AF-02: verify the complete file after the DSML boundary resolves the value.
@pytest.mark.parametrize(
    ("path", "header", "line", "footer"),
    [
        ("actions.scxml", "<scxml>\n", _XMLCLOSER + "\n", "</scxml>"),
        ("script.py", "", 'closer = "</invoke>"\n', ""),
        (
            "config.xml",
            "<config>\n",
            '<parameter value="x">abc</parameter>\n',
            "</config>",
        ),
        ("more.py", "", 'closer = "</parameter>"\n', ""),
    ],
)
def test_closed_dsml_preserves_file_content(check, path, header, line, footer):
    rows = 6144 if path == "actions.scxml" else 30
    value = header + line * rows + footer
    check(
        "Plan.</think>" + _wrap(_param("file_path", path) + _param("content", value)),
        args={"file_path": path, "content": value},
        tokenize=_file_tokens,
    )


# dsv41 v2 round 3: a malformed (mixed) close AND the same plain closer as
# literal text in one value cannot be told apart; the first closer wins, as on
# prior release baseline (which fails these too).  Kept as strict xfails.
_MIXED_AMBIGUOUS = pytest.mark.xfail(
    strict=True,
    reason="known limit: mixed DSML/plain close with the same plain closer "
    "inside the value (prior release baseline truncates as well)",
)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(_XMLCLOSER, marks=_MIXED_AMBIGUOUS),
        pytest.param('<parameter value="x">y</parameter>', marks=_MIXED_AMBIGUOUS),
        pytest.param('print("</parameter>")', marks=_MIXED_AMBIGUOUS),
        pytest.param('print("</invoke>")', marks=_MIXED_AMBIGUOUS),
    ],
)
def test_literal_xml_before_a_mixed_boundary(check, value):
    body = _DSML_OPEN + value + '</parameter><parameter name="file_path">a</parameter>'
    check("Plan.</think>" + _wrap(body), args={"file_path": "a", "content": value})


@pytest.mark.parametrize(
    "value",
    [
        pytest.param('<invoke type="http"/>', marks=_MIXED_AMBIGUOUS),
        '<parameter value="x"/>',
        pytest.param(
            '<invoke type="a/>b"><invoke type="c"></invoke></invoke>',
            marks=_MIXED_AMBIGUOUS,
        ),
    ],
)
def test_empty_and_nested_xml_do_not_consume_mixed_invoke_close(check, value):
    text = _wrap(_DSML_OPEN + value, "</invoke>").split("\n</｜DSML｜ calls>")[0]
    check("Plan.</think>" + text, args={"content": value})


@pytest.mark.parametrize(
    "suffix",
    [
        "<invoke t",
        "<parameter v",
        _XMLCLOSER,
        '<parameter value="x"></parameter>',
        '<invoke name="a" t',
        '<parameter name="b" v',
        "</invoke>  ordinary text",
        "</parameter><doc/>",
    ],
)
def test_closed_dsml_preserves_literal_suffix(check, suffix):
    check("Plan.</think>" + _wrap(_param("content", suffix)), args={"content": suffix})


# dsv41 v2: the review tokenizer reads calls wrappers as text.
@pytest.mark.parametrize("special_calls", [False, True], ids=["text", "special"])
def test_mixed_write_followed_by_text_and_write(check, special_calls):
    first = _wrap(
        _param("file_path", "a.txt") + "\n" + _DSML_OPEN + "one</parameter>\n",
        "</invoke>",
        "</calls>",
    )
    second = _wrap(
        _param("file_path", "b.txt") + "\n" + _param("content", "two") + "\n"
    )
    between = "\nNext file.\n"
    check(
        "Plan.</think>" + first + between + second,
        content=between,
        special_calls=special_calls,
        args=[
            {"file_path": "a.txt", "content": "one"},
            {"file_path": "b.txt", "content": "two"},
        ],
    )


# dsv41 v2: an untyped mixed parameter uses the declared string type.
@pytest.mark.parametrize(
    ("path", "value", "closer"),
    [
        ("name.json", '"test"', "</parameter>\n</invoke>"),
        ("config.json", '{"version":1}\n', "</｜DSML｜ invoke>"),
    ],
)
def test_mixed_write_preserves_json_file_as_string(check, path, value, closer):
    body = _param("file_path", path) + '\n<｜DSML｜ parameter name="content">' + value
    check(
        "Plan.</think>" + _wrap(body, closer),
        args={"file_path": path, "content": value},
        special_calls=False,
    )


# dsv41 v2: a literal placeholder may be followed by the real parameter close.
@pytest.mark.parametrize("value", ["Usage: lookup <parameter>", "<!-- <parameter> -->"])
def test_mixed_write_preserves_parameter_placeholder(check, value):
    body = (
        _DSML_OPEN
        + value
        + '</parameter><parameter name="file_path">doc.xml</parameter>\n'
    )
    check(
        "Plan.</think>" + _wrap(body),
        args={"file_path": "doc.xml", "content": value},
        special_calls=False,
    )


# dsv41 AF-03: quote depth and real channel transitions delimit fences.
def test_quoted_delimiter_inside_outer_fence(check):
    example = "```markdown\n> ```\n> " + _BARE + "\n> ```\n```"
    check("Plan.</think>" + example, content=example)


def test_think_end_in_fenced_comment_keeps_call_in_content(check):
    example = "```xml\n<!-- </think> -->\n" + _BARE + "\n```"
    check("Plan.</think>" + example, content=example.replace("</think>", ""))


@pytest.mark.parametrize(
    "prefix",
    [
        "> ```xml\n> <doc/>\n\nNow I will save.\n",
        "> > ```xml\n> > <doc/>\n> ",
    ],
)
def test_real_call_after_leaving_quoted_fence(check, prefix):
    check("Plan.</think>" + prefix + _BARE, content=prefix, args=_ARGS)


_EDIT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Edit",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        },
    }
]


# dsv41 v2 v2: one parameter left unclosed must not re-type a closed
# DSML parameter of the same call (no string attribute = JSON).
def test_unclosed_param_keeps_closed_json_string_path(check):
    body = (
        '<｜DSML｜ parameter name="file_path">"/work/notes.txt"</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="old_string" string="true">old'
        '<｜DSML｜ parameter name="new_string" string="true">new</｜DSML｜ parameter>\n'
    )
    check(
        "Plan.</think>" + _wrap(body, name="Edit"),
        args={"file_path": "/work/notes.txt", "old_string": "old", "new_string": "new"},
        tools=_EDIT_TOOLS,
        name="Edit",
    )


def test_unclosed_param_before_closed_json_string_path(check):
    body = (
        '<｜DSML｜ parameter name="content" string="true">value'
        '<｜DSML｜ parameter name="file_path">"/work/a.txt"</｜DSML｜ parameter>\n'
    )
    check(
        "Plan.</think>" + _wrap(body),
        args={"content": "value", "file_path": "/work/a.txt"},
    )
