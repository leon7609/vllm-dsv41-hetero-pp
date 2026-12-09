"""dsv41 TSC: tokenizer segment cache for long multi-turn chat prompts.

Agent clients resend the whole conversation every turn, so a 300K-token prompt is tokenised from scratch for the ~1K tokens that
are new.  Tokenising is 93-94 % of the API-side preprocessing (about 0.6 s at 256-512K, 1.2 s at >= 512K).

Why it is exact: the HF tokenizer first cuts the text at added tokens, then normalises and tokenises each piece on its own.  With
no lstrip / rstrip / single_word on any added token and an empty normalizer, nothing crosses those cuts, so the concatenation of
per-piece tokens equals the full encode.  `build` refuses any tokenizer for which that does not hold.

Always on (v2; was DSV41_TOK_SEG_CACHE=1).  The byte budget is 512 MiB.
Own tokenizer instance, never truncates or pads: the shared one carries per-request truncation state.
Live check instead of a separate shadow run: the first VERIFY_FIRST requests and every VERIFY_EVERY-th one also take the original
path and are compared.  A mismatch returns the original result and turns the cache off for this process.
Logs counts only, never text or token ids.
"""

import array
import json
import re
import sys
import threading
import time
from collections import OrderedDict

from tokenizers import Tokenizer

from vllm.logger import init_logger

logger = init_logger(__name__)

VERIFY_FIRST = 64
VERIFY_EVERY = 32
LOG_EVERY_S = 300.0
ENTRY_OVERHEAD = 200
MAX_ENTRY_FRACTION = 8
_ENCODE_KEYS = {"truncation", "max_length", "add_special_tokens"}
_SELF_CHECK = (
    "plain text\n\n  with spaces",
    "<think>reasoning</think>answer 12345 中文内容，测试。 かな カタカナ 🙂",
    "<｜User｜>question<｜Assistant｜><think>x</think>y",
    "< | <| |> <｜ ｜> </ <dsml ｜DSML partial",
)

_build_lock = threading.Lock()
_UNSET = object()


TOK_SEG_CACHE_MB = 512  # original DSV41_TOK_SEG_CACHE_MB


def budget_bytes() -> int:
    return TOK_SEG_CACHE_MB << 20


class _Table:
    """Leftmost-longest match over one set of added tokens, the matching the HF tokenizer's added-token trie does."""

    def __init__(self, tokens):
        self.tokens = frozenset(tokens)
        self.lens = sorted({len(t) for t in tokens}, reverse=True)
        # Zero-width so that candidates may overlap: in "<｜DSML｜" the token starts at the second character.
        alternatives = "|".join(re.escape(p) for p in sorted({t[:2] for t in tokens}))
        self.rx = re.compile("(?=" + alternatives + ")") if tokens else None

    def split(self, text, out, then=None):
        """Append the pieces of `text` to `out`; a piece between matches goes through `then` when given."""
        pos = 0
        if self.rx is not None:
            for m in self.rx.finditer(text):
                i = m.start()
                if i < pos:
                    continue
                for n in self.lens:
                    s = text[i : i + n]
                    if s in self.tokens:
                        if i > pos:
                            piece = text[pos:i]
                            if then is None:
                                out.append(piece)
                            else:
                                then.split(piece, out)
                        out.append(s)
                        pos = i + n
                        break
        if pos == 0:
            piece = text
        elif pos < len(text):
            piece = text[pos:]
        else:
            return
        if piece:
            if then is None:
                out.append(piece)
            else:
                then.split(piece, out)


class SegmentTokenCache:
    def __init__(self, tok: Tokenizer, unnormalized: dict, normalized: dict, budget: int):
        self.tok = tok
        self.ids = {**unnormalized, **normalized}
        # Same order as the tokenizer: tokens that skip normalisation first, then the normalised ones in what is left.
        self.first = _Table(list(unnormalized))
        self.second = _Table(list(normalized))
        self.budget = budget
        self.max_entry = budget // MAX_ENTRY_FRACTION
        self.map: OrderedDict = OrderedDict()
        self.bytes = 0
        self.lock = threading.Lock()
        self.disabled = False
        self.stats = {
            "reqs": 0, "tokens": 0, "hit_tokens": 0, "miss_tokens": 0, "seg_hit": 0, "seg_miss": 0, "evicted": 0, "verified": 0,
            "mismatch": 0, "fallback": 0, "overflow": 0, "errors": 0, "cached_s": 0.0, "full_s": 0.0, "verified_cached_s": 0.0,
        }
        self.next_log = time.monotonic() + LOG_EVERY_S

    def split(self, text: str) -> list:
        out: list = []
        self.first.split(text, out, then=self.second if self.second.rx is not None else None)
        return out

    def _store(self, text: str, tokens: array.array) -> None:
        """Caller holds the lock."""
        cost = sys.getsizeof(text) + len(tokens) * tokens.itemsize + ENTRY_OVERHEAD
        if self.disabled or cost > self.max_entry or text in self.map:
            return
        self.map[text] = tokens
        self.bytes += cost
        while self.bytes > self.budget and self.map:
            old_text, old = self.map.popitem(last=False)
            self.bytes -= sys.getsizeof(old_text) + len(old) * old.itemsize + ENTRY_OVERHEAD
            self.stats["evicted"] += 1

    def encode(self, text: str) -> list:
        parts = self.split(text)
        ids = self.ids
        found: dict = {}
        missing: dict = {}
        hit_segments = 0
        with self.lock:
            for p in parts:
                if p in ids or p in found or p in missing:
                    continue
                v = self.map.get(p)
                if v is None:
                    missing[p] = None
                else:
                    self.map.move_to_end(p)
                    found[p] = v
                    hit_segments += 1
        hit_tokens = sum(len(v) for v in found.values())
        miss_tokens = 0
        if missing:
            texts = list(missing)
            encoded = self.tok.encode_batch(texts, add_special_tokens=False)
            new = [array.array("I", e.ids) for e in encoded]
            miss_tokens = sum(len(v) for v in new)
            found.update(zip(texts, new))
            with self.lock:
                for t, v in zip(texts, new):
                    self._store(t, v)
        out = array.array("I")
        for p in parts:
            sp = ids.get(p)
            if sp is None:
                out.extend(found[p])
            else:
                out.append(sp)
        with self.lock:
            s = self.stats
            s["tokens"] += len(out)
            s["hit_tokens"] += hit_tokens
            s["miss_tokens"] += miss_tokens
            s["seg_hit"] += hit_segments
            s["seg_miss"] += len(missing)
        return out.tolist()

    def _should_verify(self) -> bool:
        with self.lock:
            self.stats["reqs"] += 1
            n = self.stats["reqs"]
        return n <= VERIFY_FIRST or (VERIFY_EVERY > 0 and n % VERIFY_EVERY == 0)

    def _bump(self, key: str) -> None:
        with self.lock:
            self.stats[key] += 1

    def _maybe_log(self) -> None:
        now = time.monotonic()
        with self.lock:
            if now < self.next_log:
                return
            self.next_log = now + LOG_EVERY_S
            line = dict(self.stats, entries=len(self.map), bytes=self.bytes, disabled=self.disabled)
        logger.info("DSV41 TSC %s", " ".join(f"{k}={round(v, 3) if isinstance(v, float) else v}" for k, v in line.items()))

    def disable(self, reason: str, **counts) -> None:
        with self.lock:
            self.disabled = True
            self.map.clear()
            self.bytes = 0
        logger.error("DSV41 TSC disabled for this process: %s %s", reason, counts)

    def tokenize(self, renderer, prompt, params, full):
        """`full` is the renderer's original _tokenize_prompt."""
        if self.disabled:
            return full(prompt, params)
        kwargs = params.get_encode_kwargs()
        truncation = kwargs.get("truncation")
        if (
            set(kwargs) - _ENCODE_KEYS
            or kwargs.get("add_special_tokens") is not False
            or truncation not in (True, False, None)
            or renderer._wants_offsets(prompt, params)
        ):
            self._bump("fallback")
            return full(prompt, params)
        t0 = time.perf_counter()
        try:
            ids = self.encode(prompt["prompt"])
        except Exception as e:  # noqa: BLE001 -- the cache must never fail a request
            self._bump("errors")
            logger.warning("DSV41 TSC encode failed (%s); using the original path", type(e).__name__)
            return full(prompt, params)
        cached_s = time.perf_counter() - t0
        max_length = kwargs.get("max_length")
        if truncation and max_length is not None and len(ids) > max_length:
            self._bump("overflow")
            return full(prompt, params)
        with self.lock:
            self.stats["cached_s"] += cached_s
        verify = self._should_verify()
        self._maybe_log()
        if verify:
            t1 = time.perf_counter()
            result = full(prompt, params)
            full_s = time.perf_counter() - t1
            with self.lock:
                self.stats["verified"] += 1
                self.stats["full_s"] += full_s
                self.stats["verified_cached_s"] += cached_s
            if list(result["prompt_token_ids"]) != ids:
                self._bump("mismatch")
                self.disable("mismatch against the full tokenizer", tokens_cached=len(ids), tokens_full=len(result["prompt_token_ids"]))
            return result
        return renderer._build_tokens_prompt(ids, prompt)


def build(tokenizer):
    """The cache for this tokenizer, or None when its tokenisation cannot be cut at added tokens."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        logger.warning("DSV41 TSC: no fast tokenizer backend, cache off")
        return None
    spec_text = backend.to_str()
    spec = json.loads(spec_text)
    normalizer = spec.get("normalizer")
    if normalizer is not None and normalizer != {"type": "Sequence", "normalizers": []}:
        logger.warning("DSV41 TSC: tokenizer has a normalizer, cache off")
        return None
    added = spec.get("added_tokens") or []
    if not added or any(a["lstrip"] or a["rstrip"] or a["single_word"] or len(a["content"]) < 2 for a in added):
        logger.warning("DSV41 TSC: added tokens are not plain cut points, cache off")
        return None
    own = Tokenizer.from_str(spec_text)
    own.no_truncation()
    own.no_padding()
    cache = SegmentTokenCache(
        own,
        {a["content"]: a["id"] for a in added if not a["normalized"]},
        {a["content"]: a["id"] for a in added if a["normalized"]},
        budget_bytes(),
    )
    # Against the tokenizer the requests use, not `own`: catches any divergence between it and the snapshot.
    sample = [a["content"] for a in added if a["special"]][:8] + [a["content"] for a in added if a["normalized"]][:8]
    for text in (*_SELF_CHECK, " x ".join(sample)):
        if cache.encode(text) != tokenizer(text, add_special_tokens=False)["input_ids"]:
            logger.warning("DSV41 TSC: self-check failed, cache off")
            return None
    logger.info("DSV41 TSC on: budget %d MiB, %d added tokens, verify first %d then every %d", cache.budget >> 20, len(added), VERIFY_FIRST, VERIFY_EVERY)
    return cache


def for_renderer(renderer):
    """The renderer's cache, built on first use; None when unusable or turned off by a mismatch."""
    if renderer.tokenizer is None:
        return None
    cache = renderer.__dict__.get("_dsv41_tsc", _UNSET)
    if cache is _UNSET:
        with _build_lock:
            cache = renderer.__dict__.get("_dsv41_tsc", _UNSET)
            if cache is _UNSET:
                try:
                    cache = build(renderer.tokenizer)
                except Exception as e:  # noqa: BLE001 -- the cache must never fail a request
                    logger.warning("DSV41 TSC: build failed (%s), cache off", type(e).__name__)
                    cache = None
                renderer.__dict__["_dsv41_tsc"] = cache
    return None if cache is None or cache.disabled else cache
