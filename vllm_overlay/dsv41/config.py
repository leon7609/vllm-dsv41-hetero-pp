# SPDX-License-Identifier: Apache-2.0
"""Environment registry for the four DSV4.1 diagnostics that vary between runs.

This module is the only reader of DSV41_* and DSV4_* environment names.
Every process resolves its environment on the first boot_check() or get().
Boot logs one ``dsv41 v2 config:`` line and rejects removed or unknown names and
malformed values. Importing this module does not resolve the environment.

Intervals are nonnegative integers or finite floats. The request log path
is taken as written. Diagnostics are excluded from the host/worker digest,
whose parameter section is empty.
"""
import contextlib
import hashlib
import math
import os
import threading
from dataclasses import dataclass
from typing import Any, Callable

PARAM, DIAG = "param", "diag"
API, ENGINE, WORKER = "api", "engine", "worker"
# The DSV prefixes and former local names are checked at boot.
PREFIXES = ("DSV41_", "DSV4_")
HISTORICAL = (
    "DSV41_ADMIT_FLOOR_DIV",
    "DSV41_ADMIT_RESERVE",
    "DSV41_B2_D_B",
    "DSV41_B2_NEST_EWMA_MS",
    "DSV41_B2_PACE_MIN",
    "DSV41_B2_PROG_SHARE",
    "DSV41_B2_P_DEC_CHUNK",
    "DSV41_B2_P_DEC_CTX",
    "DSV41_B2_TRACE",
    "DSV41_B2_TRACE_DIR",
    "DSV41_CE_HOP_LANDING",
    "DSV41_COLD_DIAG",
    "DSV41_COLD_DIAG_LOG_S",
    "DSV41_COLD_DIAG_MIN_TOKENS",
    "DSV41_COLD_DIAG_SHADOW",
    "DSV41_G12A_CHECK",
    "DSV41_IDX_TOPK_BLOCKS_MIN_WIDTH",
    "DSV41_KVX_MEMLOG_S",
    "DSV41_KVX_RANK_UTIL",
    "DSV41_KV_CAPTURE_BUDGET",
    "DSV41_KV_CHUNK_BYTES",
    "DSV41_KV_D_CUSHION",
    "DSV41_KV_D_SKIP",
    "DSV41_KV_FENCE_PROBE",
    "DSV41_KV_LOOKUP_STATS",
    "DSV41_KV_MEMLOG",
    "DSV41_KV_PRECOPY_WINDOW",
    "DSV41_MEMHIST_DIR",
    "DSV41_MEMHIST_RANKS",
    "DSV41_MEM_FLOOR_MB",
    "DSV41_NEON_ENGRAM_CHECK",
    "DSV41_NEON_IDX_DEC_CHECK",
    "DSV41_REPLAY_PP_DUMP",
    "DSV41_SHM_RELAY_RING",
    "DSV41_TOK_SEG_CACHE_MB",
    "DSV4_LOGITS_ROW_CHUNK",
    "VLLM_DSV41_CAND_LOGITS",
    "VLLM_DSV4_PREFILL_TOPK_TORCH",
)
REFUSED = "dsv41 v2 config refused: "


class ConfigError(RuntimeError):
    """The environment holds an unknown name or a bad value: the process must not start."""


@dataclass(frozen=True)
class Item:
    name: str
    kind: str  # PARAM / DIAG
    type: type  # int, float or str
    default: Any
    check: Callable[[Any], bool] | None  # None: any value of the type
    range: str  # the check in words ("" = none)
    procs: tuple[str, ...]  # the processes that read it (API, ENGINE, WORKER)
    doc: str


def _ge(lo):
    return (lambda v: v >= lo), ">= %s" % lo


_E, _W, _EW = (ENGINE,), (WORKER,), (ENGINE, WORKER)
_ITEMS = (
    Item("DSV41_REQ_LOG", DIAG, str, "", None, "a path; empty or 0 = off",
         (API, ENGINE, WORKER), "D62 request-log path ({pid} expands per process)"),
    Item("DSV41_KVO_EVICT_LOG_S", DIAG, float, 60.0, *_ge(0), _EW,
         "RAM tier counter lines' period, s (0 = no lines)"),
    Item("DSV41_KVX_EVICT_S", DIAG, int, 60, *_ge(0), _E,
         "KVX evict line period, s (0 = counter off; COLDDIAG reads the counter)"),
    Item("DSV41_B2_STATS_S", DIAG, float, 60.0, *_ge(0), _W,
         "[g141] nester stats line period, s (0 = off)"),
)
REGISTRY: dict[str, Item] = {it.name: it for it in _ITEMS}
PARAMS = tuple(sorted(it.name for it in _ITEMS if it.kind == PARAM))
DIAGS = tuple(sorted(it.name for it in _ITEMS if it.kind == DIAG))
DEFAULTS: dict[str, Any] = {it.name: it.default for it in _ITEMS}

_lock = threading.Lock()
_base: dict[str, Any] | None = None  # this process's environment, parsed once
_layers: list[dict[str, Any]] = []  # override() layers, innermost last
_view: dict[str, Any] | None = None  # _base with the layers applied: what get() reads
_get_calls = 0
_logged = False


def _parse(item: Item, raw: str) -> Any:
    """The value of one environment entry; ValueError says what is wrong."""
    if item.type is str:
        value = raw
    else:
        text = raw.strip()
        if item.type is int:
            try:
                value = int(text)
            except ValueError:
                raise ValueError("is not an integer") from None
        else:
            try:
                value = float(text)
            except ValueError:
                raise ValueError("is not a number") from None
            if not math.isfinite(value):
                raise ValueError("is not finite")
    if item.check is not None and not item.check(value):
        raise ValueError("must be %s" % item.range)
    return value


def _scanned(name: str) -> bool:
    return name.startswith(PREFIXES) or name in HISTORICAL


def _parse_env(env) -> dict[str, Any]:
    """Every registered name's value under ``env``; ConfigError lists every unknown name and every bad value."""
    values = dict(DEFAULTS)
    removed, unknown, bad = [], [], []
    for name in sorted(env):
        if not _scanned(name):
            continue
        item = REGISTRY.get(name)
        if item is None:
            (removed if name in HISTORICAL else unknown).append(name)
            continue
        raw = env[name]
        try:
            values[name] = _parse(item, raw)
        except ValueError as e:
            bad.append("%s=%r %s" % (name, raw, e))
    problems = []
    if removed:
        problems.append("removed environment names %s" % (removed,))
    if unknown:
        problems.append("unknown environment names %s (legacy switches were folded into the runtime; "
                        "see docs/ARCHITECTURE.md)" % (unknown,))
    problems.extend(bad)
    if problems:
        raise ConfigError(REFUSED + "; ".join(problems))
    return values


def _rebuild_view() -> None:  # under _lock
    global _view
    if _base is None:
        _view = None
        return
    view = dict(_base)
    for layer in _layers:
        view.update(layer)
    _view = view


def _log_info(msg: str) -> None:
    from vllm.logger import init_logger

    init_logger(__name__).info("%s", msg)


def boot_check(environ=None) -> dict:
    """Parse ``environ`` (default: this process's environment) and return its non-default items {name: value}.

    Raises ConfigError on a removed or unknown name or a bad value (all listed).
    With ``environ`` None the result becomes this process's configuration on the first call (and the
    ``dsv41 v2 config:`` line is logged); a later call re-parses the environment and refuses if it changed.
    An explicit ``environ`` is only checked: the process's configuration is not touched.
    """
    global _base, _logged
    values = _parse_env(os.environ if environ is None else environ)
    if environ is None:
        log = False
        with _lock:
            if _base is None:
                _base = values
                _rebuild_view()
            elif values != _base:
                changed = sorted(n for n in values if values[n] != _base[n])
                raise ConfigError(REFUSED + "the environment changed after this process resolved its configuration: "
                                  "%s" % (changed,))
            if not _logged:
                _logged = log = True
        if log:
            _log_info(describe())
    return {n: v for n, v in values.items() if v != DEFAULTS[n]}


def _ensure() -> dict[str, Any]:
    view = _view
    if view is None:
        boot_check()
        view = _view
    return view


def get(name: str) -> Any:
    """The value of a registered name (the environment is parsed once per process, on the first call)."""
    global _get_calls
    _get_calls += 1
    view = _view
    if view is None:
        if name not in REGISTRY:
            raise KeyError("dsv41 v2 config: %r is not a registered name" % (name,))
        view = _ensure()
    try:
        return view[name]
    except KeyError:
        raise KeyError("dsv41 v2 config: %r is not a registered name" % (name,)) from None


def _fmt(value) -> str:
    if isinstance(value, str):
        return value if value and not any(c.isspace() for c in value) else repr(value)
    return repr(value)


def _digest(view: dict[str, Any]) -> str:
    text = "\n".join(f"{name}={view[name]!r}" for name in PARAMS)
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def digest() -> str:
    """First 12 hex digits of the sha1 of every parameter's ``name=value!r`` (sorted by name; diagnostics left out)."""
    return _digest(_ensure())


def describe(environ=None) -> str:
    """``dsv41 v2 config: digest=<12> <every parameter> | diag: <the non-default diagnostics, or defaults>``.

    With ``environ`` (a mapping): the line a process whose environment is ``environ`` logs at boot.  Only that
    mapping is parsed (no override layer), a ConfigError is raised exactly as that boot would raise it, and this
    process's configuration is neither read nor changed (offline tooling can compute a config digest with it).
    """
    view = _ensure() if environ is None else _parse_env(environ)
    params = " ".join("%s=%s" % (n, _fmt(view[n])) for n in PARAMS)
    diags = " ".join("%s=%s" % (n, _fmt(view[n])) for n in DIAGS if view[n] != DEFAULTS[n])
    return "dsv41 v2 config: digest=%s %s | diag: %s" % (_digest(view), params, diags or "defaults")


@contextlib.contextmanager
def override(**kv):
    """Tests only: ``with config.override(DSV41_B2_STATS_S=10.0): ...``; nests; the values are restored on exit.

    Names are checked against the registry; values are not (a test may need one outside the range).
    """
    unknown = sorted(set(kv) - set(REGISTRY))
    if unknown:
        raise KeyError("dsv41 v2 config: override of unregistered names %s" % (unknown,))
    _ensure()
    layer = dict(kv)
    with _lock:
        _layers.append(layer)
        _rebuild_view()
    try:
        yield
    finally:
        with _lock:
            for i in range(len(_layers) - 1, -1, -1):
                if _layers[i] is layer:
                    del _layers[i]
                    break
            _rebuild_view()


def reset_for_tests() -> None:
    """Tests only: forget the parsed environment, the overrides and the counters."""
    global _base, _view, _get_calls, _logged
    with _lock:
        _base = None
        _layers.clear()
        _view = None
        _get_calls = 0
        _logged = False


def resolved() -> bool:
    """Tests only: whether this process has parsed its environment (e.g. that an import did not)."""
    return _view is not None


def get_calls() -> int:
    """Tests only: get() calls since the last reset_for_tests() (e.g. that an import made none)."""
    return _get_calls
