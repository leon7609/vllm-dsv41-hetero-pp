# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by vllm-dsv41-hetero-pp contributors (Apache-2.0).
"""DeepSeek V4.1 reasoning and spaced DSML tool calls."""

import functools
import json
from dataclasses import replace

import regex as re

from vllm.parser.deepseek_v4 import (
    DeepSeekV4Parser,
    _dsml_arg_converter,
    _dsml_arg_value_extender,
    _param_patterns,
    _unwrap_wrapper_args,
    deepseek_v4_config,
)
from vllm.parser.engine.events import EventType, SemanticEvent
from vllm.parser.engine.incremental_lexer import CONTENT_TERMINAL, LexToken
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine
from vllm.parser.engine.token_id_scanner import DROP_TERMINAL
from vllm.tool_parsers.utils import find_tool_name, find_tool_properties

DSML_TOOL_START = "<｜DSML｜ calls>"
# V4's ``tool_calls`` wrapper name with V4.1's spacing (#62051).
DSML_TOOL_START_VARIANTS: tuple[str, ...] = ("<｜DSML｜ tool_calls>",)
DSML_TOOL_END = "</｜DSML｜ calls>"
# Near the context limit the model sometimes writes the outer wrapper without
# the space or with an underscore; the invoke markers inside are still spelled
# correctly. Accepting the near-miss wrapper keeps the stray closing tag out of
# the reply text.
DSML_TOOL_START_LENIENT: tuple[str, ...] = ("<｜DSML｜calls>", "<｜DSML｜_calls>")
DSML_TOOL_END_LENIENT: tuple[str, ...] = ("</｜DSML｜calls>", "</｜DSML｜_calls>")
DSML_INVOKE_PREFIX = '<｜DSML｜ invoke name="'
DSML_INVOKE_END = "</｜DSML｜ invoke>"
DSML_PARAM_START = "<｜DSML｜ parameter"
DSML_PARAM_CLOSE = "</｜DSML｜ parameter>"
# In long agentic sessions the model sometimes writes a tool call in the
# generic Anthropic-style XML idiom instead of DSML: the invoke as a plain
# ``<invoke name="…">`` or, more often, fused into the first parameter as
# ``<parameter name="TOOLNAME">``, with plain ``<parameter name="…">…</parameter>``
# children. The opening is not DSML, so the state machine never enters a tool
# call and the whole thing, close tags and all, leaks into the reply. Once one
# call leaks and the harness echoes that turn back in the history, the model
# imitates its own broken format and every later call in the conversation
# leaks the same way. These lenient spellings let the provisional recovery
# path catch such a call; the tool-name validator still gates it, so an
# ``<invoke>``/``<parameter>`` in ordinary prose is restored as text unless its
# name is a declared tool. The arguments are recovered by the healing
# converter below.
DSML_INVOKE_PREFIX_XML = '<invoke name="'
DSML_INVOKE_PREFIX_PARAM = '<parameter name="'
DSML_INVOKE_END_XML = "</invoke>"
DSML_TOOL_END_XML: tuple[str, ...] = ("</calls>", "</function_calls>")
# dsv41 v2: these ordinary markers have two meanings in an open value.
_XML_ARG_MARKERS = frozenset(
    {
        DSML_INVOKE_PREFIX_XML,
        DSML_INVOKE_PREFIX_PARAM,
        DSML_INVOKE_END_XML,
        "</parameter>",
        "<invoke",
        "<parameter",
        *DSML_TOOL_END_XML,
    }
)
# Turn markers, so a prompt-closed reasoning block is only honored in the
# current turn (continue_final_message, or a template that skips thinking).
DEEPSEEK_TURN_BOUNDARY_TOKENS = frozenset({"<｜User｜>", "<｜Assistant｜>"})

_PARAM_RE, _PARTIAL_PARAM_RE = _param_patterns(DSML_PARAM_START, DSML_PARAM_CLOSE)

# Tolerant parameter matchers used only on a call that already tripped the
# hybrid-idiom detector. They accept a DSML, plain, or mixed open/close and an
# optional ``string="…"`` type hint (plain tags omit it).
_HEAL_OPEN = re.compile(
    r'<(?:｜DSML｜ )?parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?\s*>',
    re.DOTALL,
)
_HEAL_CLOSE = re.compile(r"</(?:｜DSML｜ )?parameter>")
_HEAL_INVOKE_CLOSE = re.compile(r"</(?:｜DSML｜ )?(?:invoke|calls|function_calls)>")
# A plain (non-DSML) ``<parameter …>``/``<invoke …>`` open is the signature of
# the hybrid idiom. The negative lookahead keeps a well-formed DSML open
# (``<｜DSML｜ parameter …>``) from matching.
_HEAL_PLAIN_OPEN = re.compile(r'<(?!｜DSML｜ )(?:parameter|invoke)\s+name="')


_HEAL_TAG = re.compile(
    rf"{_HEAL_OPEN.pattern}|{_HEAL_CLOSE.pattern}|{_HEAL_INVOKE_CLOSE.pattern}",
    re.DOTALL,
)


def _argument_tags(raw_args: str):
    """dsv41 v2: yield a normally closed DSML parameter as one token."""
    pos = 0
    while tag := _HEAL_TAG.search(raw_args, pos):
        if tag[0].startswith(DSML_PARAM_START):
            param = _PARAM_RE.match(raw_args, tag.start())
            if param and param[0].endswith(DSML_PARAM_CLOSE):
                tag = param
        yield tag
        pos = tag.end()


def _needs_heal(raw_args: str) -> bool:
    for i, tag in enumerate(_argument_tags(raw_args)):
        if tag.re is _PARAM_RE:
            continue
        if tag[0].startswith(("<parameter", "</parameter")):
            return True
        # A bare leading value is the fused invoke's first argument.
        if i == 0 and tag[0] == DSML_PARAM_CLOSE and raw_args[:tag.start()].strip():
            return True
    return False


def _tool_parameters(tools, name: str | None):
    """Return ``(properties, required)`` for ``name`` across tool shapes."""
    props = (find_tool_properties(tools, name) or {}) if name else {}
    required: list = []
    if name:
        for tool in tools or []:
            if isinstance(tool, dict):
                fn = tool.get("function") or tool
                tname = fn.get("name")
                params = fn.get("parameters")
            else:
                fn = getattr(tool, "function", None)
                if fn is not None:
                    tname = getattr(fn, "name", None)
                    params = getattr(fn, "parameters", None)
                else:
                    tname = getattr(tool, "name", None)
                    params = getattr(tool, "parameters", None)
            if tname == name and isinstance(params, dict):
                required = list(params.get("required") or [])
                break
    return props, required


def _primary_param(props: dict, required: list) -> str | None:
    """The parameter a bare leading value belongs to (the fused-invoke case)."""
    for n in required:
        p = props.get(n)
        if isinstance(p, dict) and p.get("type") in (None, "string"):
            return n
    for n in required:
        if n in props:
            return n
    for n, p in props.items():
        if isinstance(p, dict) and p.get("type") == "string":
            return n
    if props:
        return next(iter(props))
    return required[0] if required else None


def _healed_value(name: str, is_str: str | None, value: str, props: dict):
    if is_str == "true":
        return value
    if is_str == "false":
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return value
    # Plain tag with no type hint: trust the schema, else parse heuristically.
    prop = props.get(name) if isinstance(props, dict) else None
    if isinstance(prop, dict) and prop.get("type") == "string":
        return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, ValueError):
        return value


def _heal_v41_params(raw_args: str, tools, func_name: str | None) -> str:
    """Parse a DSML/plain/hybrid argument blob into a JSON object string."""
    props, required = _tool_parameters(tools, func_name)
    params: dict[str, object] = {}

    # Only unpaired tags participate in hybrid recovery. A DSML value can
    # contain arbitrary ordinary XML even when its neighbours use plain tags.
    pending = None
    first = True
    for tag in _argument_tags(raw_args):
        if pending is not None:
            name, is_str = pending.groups()
            params[name] = _healed_value(
                name, is_str, raw_args[pending.end():tag.start()], props
            )
            pending = None
        if tag.re is _PARAM_RE:
            # dsv41 v2 v2: a closed DSML parameter keeps the regular
            # DSML conversion (no string attribute = JSON first), as streamed.
            name, is_str, value = tag.groups()
            params[name] = _healed_value(name, is_str or "false", value, props)
        elif tag[1] is not None:
            pending = tag
        elif first and _HEAL_CLOSE.fullmatch(tag[0]):
            primary = _primary_param(props, required)
            lead = raw_args[:tag.start()].strip()
            if lead and primary:
                params[primary] = _healed_value(primary, None, lead, props)
        first = False

    if pending is not None:
        name, is_str = pending.groups()
        params[name] = _healed_value(name, is_str, raw_args[pending.end():], props)
    return json.dumps(params, ensure_ascii=False)


# ``_HEAL_PLAIN_OPEN`` matches at most this many characters before its last.
_HEAL_OPEN_TAIL = 32


def _v41_arg_value_extender(raw_args: str):
    """Upstream's open-value extender (#58780), minus blobs the healer reshapes.

    The extender streams the raw text of an open ``string="true"`` value. A
    blob that carries the plain/hybrid idiom is not streamed that way (the
    healing converter decides its shape). Once a plain opener appears in the
    value the extender holds that text and returns None at the next delta
    with a ``>``, so the conversion (which only then sees a complete tag)
    decides how the blob reads.
    """
    if _needs_heal(raw_args):
        return None
    extend_dsml = _dsml_arg_value_extender(
        raw_args,
        param_re=_PARAM_RE,
        partial_param_re=_PARTIAL_PARAM_RE,
        param_start=DSML_PARAM_START,
        param_close=DSML_PARAM_CLOSE,
    )
    if extend_dsml is None:
        return None
    tail = raw_args[-_HEAL_OPEN_TAIL:]
    held = False

    def extend(delta: str) -> str | None:
        nonlocal tail, held
        text = tail + delta
        tail = text[-_HEAL_OPEN_TAIL:]
        if held or "</parameter>" in text or _HEAL_PLAIN_OPEN.search(text):
            held = True
            return None if ">" in delta else ""
        return extend_dsml(delta)

    return extend


def _iter_tool_meta(tools):
    """Yield ``(name, properties, required)`` for each tool, across shapes."""
    for tool in tools or []:
        if isinstance(tool, dict):
            fn = tool.get("function") or tool
            tname = fn.get("name")
            params = fn.get("parameters")
        else:
            fn = getattr(tool, "function", None)
            if fn is not None:
                tname = getattr(fn, "name", None)
                params = getattr(fn, "parameters", None)
            else:
                tname = getattr(tool, "name", None)
                params = getattr(tool, "parameters", None)
        if not tname or not isinstance(params, dict):
            continue
        yield tname, (params.get("properties") or {}), list(params.get("required") or [])


def _infer_tool_from_params(raw_args: str, tools) -> str | None:
    """Infer the tool of a headless call from its parameter names.

    The model sometimes drops the invoke opener and the tool name entirely and
    emits only ``<parameter …>`` tags. The parameters still identify the tool:
    return the single declared tool whose properties cover every parsed
    parameter name. Returns None when nothing matches uniquely, so an
    ambiguous or unrelated block is never misrouted.
    """
    names = {tag[1] for tag in _argument_tags(raw_args) if tag[1] is not None}
    if not names:
        return None
    # Only match on property coverage: a tool always covers its own
    # parameters, so a unique cover is always the right tool, and anything
    # ambiguous defers (returns None) rather than guessing. This also makes
    # partial coverage during streaming safe -- any unique early match is the
    # real tool, and a common-only prefix stays ambiguous until a distinctive
    # parameter arrives.
    candidates = [
        tname
        for tname, props, _required in _iter_tool_meta(tools)
        if props and names <= set(props)
    ]
    if len(candidates) == 1:
        return candidates[0]
    return None


def _v41_transitions(
    base: dict[tuple[ParserState, str], Transition],
) -> dict[tuple[ParserState, str], Transition]:
    """V4.1 transitions: upstream's V4 table with this model's recovery rules.

    DeepSeek V4.1 can intermittently omit or corrupt the outer ``calls``
    wrapper while still emitting a complete invoke (and sometimes opens it
    while still reasoning). Those invokes go through the engine's provisional
    recovery: the events are held until the invoke ends and the name is a
    tool the request declared, otherwise the block is restored as text.

    Text after a tool block stays content on V4.1 (the turn has not
    necessarily ended, and a recovered block has no wrapper to close at
    all); upstream's V4 drops it instead (``TOOL_END`` stays in
    ``TOOL_BETWEEN``). Other models keep ``deepseek_v4_config`` as it is.
    """
    transitions = dict(base)
    transitions[(ParserState.REASONING, "INVOKE_PREFIX")] = Transition(
        ParserState.TOOL_NAME,
        (EventType.REASONING_END, EventType.TOOL_CALL_START),
        provisional_tool_call=True,
    )
    transitions[(ParserState.CONTENT, "INVOKE_PREFIX")] = Transition(
        ParserState.TOOL_NAME,
        (EventType.TOOL_CALL_START,),
        provisional_tool_call=True,
    )
    transitions[(ParserState.TOOL_ARGS, "INVOKE_END")] = Transition(
        ParserState.TOOL_BETWEEN,
        (EventType.TOOL_CALL_END,),
        commit_provisional_tool_call=True,
    )
    transitions[(ParserState.TOOL_ARGS, "TOOL_END")] = Transition(
        ParserState.CONTENT,
        (EventType.TOOL_CALL_END,),
    )
    transitions[(ParserState.TOOL_BETWEEN, "TOOL_END")] = Transition(
        ParserState.CONTENT,
        (),
    )
    transitions.pop((ParserState.TOOL_BETWEEN, "TOOL_START"), None)
    return transitions


@functools.cache
def deepseek_v41_config(thinking: bool = False) -> ParserEngineConfig:
    config = deepseek_v4_config(thinking=thinking)
    terminal_overrides = {
        "TOOL_START": DSML_TOOL_START,
        "TOOL_END": DSML_TOOL_END,
        "INVOKE_PREFIX": DSML_INVOKE_PREFIX,
        "INVOKE_END": DSML_INVOKE_END,
        "PARAM_START": DSML_PARAM_START,
        "PARAM_CLOSE": DSML_PARAM_CLOSE,
    }
    return replace(
        config,
        name="deepseek_v41",
        turn_boundary_tokens=DEEPSEEK_TURN_BOUNDARY_TOKENS,
        transitions=_v41_transitions(config.transitions),
        terminals={
            **config.terminals,
            **terminal_overrides,
            # terminal_overrides keeps a single TOOL_START spelling because
            # token_id_terminals below reuses it; add the variants only here.
            "TOOL_START": (
                DSML_TOOL_START,
                *DSML_TOOL_START_VARIANTS,
                *DSML_TOOL_START_LENIENT,
            ),
            "TOOL_END": (DSML_TOOL_END, *DSML_TOOL_END_LENIENT, *DSML_TOOL_END_XML),
            # Hybrid Anthropic-XML openers and closers: each takes the
            # transitions of the DSML spelling from every state that defines
            # one (the provisional recovery still gates the openers).
            "INVOKE_PREFIX": (
                DSML_INVOKE_PREFIX,
                DSML_INVOKE_PREFIX_XML,
                DSML_INVOKE_PREFIX_PARAM,
            ),
            "INVOKE_END": (DSML_INVOKE_END, DSML_INVOKE_END_XML),
            # dsv41 v2: hold the mixed closer from its first character.
            "XML_PARAM_CLOSE": "</parameter>",
            "XML_INVOKE_START": "<invoke",
            "XML_PARAM_START": "<parameter",
        },
        token_id_terminals={
            key: terminal_overrides.get(key, value)
            for key, value in config.token_id_terminals.items()
        },
        arg_converter=functools.partial(
            _dsml_arg_converter,
            param_re=_PARAM_RE,
            partial_param_re=_PARTIAL_PARAM_RE,
            param_start=DSML_PARAM_START,
        ),
        arg_value_extender=_v41_arg_value_extender,
    )


# dsv41 v2: also recognize fences in quoted and list-indented examples.
_FENCE_LINE = re.compile(
    r"([ \t>]*)(?:(?:[-+*]|[0-9]+[.)])[ \t]+)?(`{3,}|~{3,})(.*)"
)
_QUOTE_PREFIX = re.compile(r"[ \t>]+")


class _V41StreamingEngine(StreamingParserEngine):
    def reset(self, initial_state: ParserState | None = None) -> None:
        super().reset(initial_state)
        self._dsml_param_open = False
        self._pending_xml: list[LexToken] = []
        self._fence = ""
        self._fence_quote_depth = 0
        self._line: list[str] | None = []

    def _leave_exited_quote(self) -> None:
        # dsv41 AF-03: a quoted code block ends with its enclosing quote.
        if self._fence and self._fence_quote_depth:
            prefix = _QUOTE_PREFIX.match("".join(self._line or ()))
            if not prefix or prefix[0].count(">") < self._fence_quote_depth:
                self._fence = ""

    def _track_fence(self, text: str) -> None:
        # dsv41 v2: only line delimiters open or close a Markdown fence.
        if self._line is None and "\n" not in text:
            return
        lines = text.split("\n")
        for i, part in enumerate(lines):
            if self._line is not None and part:
                # Discard an ordinary line as soon as its prefix rules it out.
                if self._line or part[0] in " \t>`~-+*0123456789":
                    self._line.append(part)
                else:
                    self._line = None
            if i == len(lines) - 1:
                break
            self._leave_exited_quote()
            if self._line:
                match = _FENCE_LINE.fullmatch("".join(self._line))
                if match:
                    prefix, run, rest = match.groups()
                    depth = prefix.count(">")
                    if self._fence:
                        if (
                            depth == self._fence_quote_depth
                            and run.startswith(self._fence)
                            and not rest.strip()
                        ):
                            self._fence = ""
                    elif run[0] != "`" or "`" not in rest:
                        self._fence = run
                        self._fence_quote_depth = depth
            self._line = []

    def _emit_for_state(self, text: str, token_count: int = 0) -> list[SemanticEvent]:
        if self._pending_xml:
            # dsv41 AF-01: the lexer can deliver a plain wrapper close as text
            # when the tokenizer reserves TOOL_END for the DSML special token.
            terminal = "TOOL_END" if text in DSML_TOOL_END_XML else CONTENT_TERMINAL
            self._pending_xml.append(LexToken(terminal, text, token_count))
            return []
        if self.state in self._PLAIN_STATES:
            self._track_fence(text)
        return super()._emit_for_state(text, token_count)

    def _on_terminal(
        self, terminal: str, value: str, token_count: int = 0
    ) -> list[SemanticEvent]:
        # dsv41 v2: restore the candidate to its original channel
        # before processing a real reasoning boundary or a new DSML wrapper.
        if self._recovery_hold_active and (
            terminal == "TOOL_START"
            or (
                self._recovery_prior_state == ParserState.REASONING
                and terminal in self._reasoning_markup_terminals
            )
        ):
            if self._pending_xml:
                self._release_suffix(self._pending_xml)
            self._dsml_param_open = False
            events = self._abort_recovery_hold()
            events.extend(self._on_terminal(terminal, value, token_count))
            return events
        if self.state in self._PLAIN_STATES:
            if self._fence and value in (
                DSML_INVOKE_PREFIX_XML,
                DSML_INVOKE_PREFIX_PARAM,
            ):
                self._leave_exited_quote()
                if self._fence:
                    return self._emit_for_state(value, token_count)
            if terminal in ("THINK_START", "THINK_END"):
                previous = self.state
                events = super()._on_terminal(terminal, value, token_count)
                if self.state != previous:
                    self._line = []
                    self._fence = ""
                return events

        if self.state == ParserState.TOOL_ARGS and self._dsml_param_open:
            # dsv41 v2: a plain closer can be literal until the next
            # DSML boundary. Keep only the ambiguous suffix for this request.
            if terminal == DROP_TERMINAL:
                return []
            if terminal == "PARAM_CLOSE":
                self._dsml_param_open = False
                if self._pending_xml:
                    self._pending_xml.append(LexToken(terminal, value, token_count))
                    return self._release_suffix(self._pending_xml)
            elif value in (DSML_PARAM_START, DSML_INVOKE_END) or (
                terminal == "TOOL_END" and value not in DSML_TOOL_END_XML
            ):
                events = self._resolve_mixed_suffix()
                events.extend(self._on_terminal(terminal, value, token_count))
                return events
            elif self._pending_xml or value in _XML_ARG_MARKERS:
                self._pending_xml.append(LexToken(terminal, value, token_count))
                return []

        if terminal == "PARAM_START" and self.state == ParserState.TOOL_ARGS:
            self._dsml_param_open = True
        return super()._on_terminal(terminal, value, token_count)

    def _advance_recovery_hold(
        self, transition: Transition, value: str, token_count: int
    ) -> list[SemanticEvent]:
        # dsv41 v2: a name in the schema does not turn a quoted XML
        # element with a free-text body into a recoverable invocation.
        if (
            transition.commit_provisional_tool_call
            and self._recovery_prior_state == ParserState.REASONING
            and self._recovery_hold_raw.startswith(DSML_INVOKE_PREFIX_XML)
        ):
            body = self._recovery_hold_raw.partition('">')[2]
            # dsv41 AF-04: an explicit unknown invoke cannot be headless.
            if self._recovery_headless or (body.strip() and not _HEAL_TAG.search(body)):
                events = self._abort_recovery_hold()
                events.extend(self._emit_for_state(value, token_count))
                return events
        return super()._advance_recovery_hold(transition, value, token_count)

    def _release_suffix(
        self, suffix: list[LexToken], boundary: str = ""
    ) -> list[SemanticEvent]:
        self._pending_xml = []
        raw = "".join(t.value for t in suffix)
        count = sum(t.token_count for t in suffix)
        # A synthetic boundary belongs to the converter only. On rollback or
        # handoff to the tool adapter the provisional span must remain verbatim.
        events = self._emit_for_state_now(raw + boundary, count)
        if self._recovery_hold_active:
            self._recovery_hold_raw += raw
            self._recovery_hold_token_count += count
            self._recovery_hold_events.extend(events)
            return []
        return events

    def _resolve_mixed_suffix(self) -> list[SemanticEvent]:
        self._dsml_param_open = False
        suffix = self._pending_xml
        for i, t in enumerate(suffix):
            if t.terminal in ("INVOKE_END", "TOOL_END"):
                events = self._release_suffix(suffix[:i], "</parameter>")
                # dsv41 AF-01: these tokens were already classified on input.
                # A second lexer pass would demote wrapper terminals to text.
                for tok in suffix[i:]:
                    if tok.terminal == CONTENT_TERMINAL:
                        events.extend(self._on_content(tok.value, tok.token_count))
                    else:
                        events.extend(
                            self._on_terminal(tok.terminal, tok.value, tok.token_count)
                        )
                return events
        return self._release_suffix(suffix, "</parameter>")

    def _finish_pending_recovery(self) -> list[SemanticEvent]:
        events = []
        if self._pending_xml:
            # A standalone closer can finish a mixed invoke. A quoted invoke
            # or parameter without a decisive outer boundary remains literal.
            last = next(t for t in reversed(self._pending_xml) if t.value.strip())
            if last.terminal in ("INVOKE_END", "TOOL_END") and not any(
                t.terminal == "XML_INVOKE_START" or t.value == DSML_INVOKE_PREFIX_XML
                for t in self._pending_xml
            ):
                events.extend(self._resolve_mixed_suffix())
            else:
                events.extend(self._release_suffix(self._pending_xml, DSML_PARAM_CLOSE))
        events.extend(super()._finish_pending_recovery())
        return events


class DeepSeekV41Parser(DeepSeekV4Parser):
    _streaming_engine_cls = _V41StreamingEngine

    parser_config = staticmethod(deepseek_v41_config)

    def __init__(self, tokenizer, tools=None, **kwargs) -> None:
        super().__init__(tokenizer, tools, **kwargs)
        self._recovery_request_tools: list = list(tools or [])
        self._engine.recovery_tool_name_validator = self._can_recover_tool_name
        # Recover headless tool calls: blocks the model emits with no invoke
        # opener and no tool name, only parameters. The tool is inferred from
        # the parameters, checked at commit so an unidentifiable block is
        # restored as text, and set as the call's name by _try_extract_name.
        self._engine.recovery_headless_enabled = True
        self._engine.recovery_headless_tool_inferrer = self._infer_headless_tool

    def _infer_headless_tool(self, raw_args: str) -> str | None:
        if not self._recovery_request_tools:
            return None
        return _infer_tool_from_params(raw_args, self._recovery_request_tools)

    def _try_extract_name(self, idx: int) -> str | None:
        name = super()._try_extract_name(idx)
        if name:
            return name
        return self._infer_headless_tool(self._tool_slots[idx].args)

    def _convert_args(self, raw_args: str, partial: bool) -> str:
        # A well-formed DSML call keeps the exact base conversion path; only a
        # blob carrying the plain/hybrid idiom is healed, with the tool schema
        # supplying the parameter that a fused invoke's value belongs to and
        # the types that plain tags omit.
        if not _needs_heal(raw_args):
            return super()._convert_args(raw_args, partial)
        func_name = next(
            (s.name for s in self._tool_slots if s.args == raw_args), None
        )
        healed = _heal_v41_params(raw_args, self._tools, func_name)
        return _unwrap_wrapper_args(healed, self._tools, func_name)

    def _check_skip_tool_parsing(self, request) -> None:
        super()._check_skip_tool_parsing(request)
        tools = getattr(request, "tools", None)
        if getattr(request, "tool_choice", None) == "none":
            tools = None
        self._recovery_request_tools = tools or []
        # dsv41 v2: with no eligible tools even an unterminated quote
        # can stream immediately in its original channel.
        self._engine.recovery_tool_name_validator = (
            self._can_recover_tool_name if tools else None
        )

    def _can_recover_tool_name(self, name: str) -> bool:
        return bool(
            name
            and self._recovery_request_tools
            and find_tool_name(self._recovery_request_tools, name)
        )
