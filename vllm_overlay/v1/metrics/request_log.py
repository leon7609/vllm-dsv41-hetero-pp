# SPDX-License-Identifier: Apache-2.0
"""# dsv41 D62: bounded, best-effort engine-core finish records.

Imported only with DSV41_REQ_LOG enabled. No text, raw IDs or token IDs leave
the admission hook. All filesystem operations and JSON encoding run on a
daemon thread. Submission never waits for the writer or a contended lock.
"""

import fcntl
import hashlib
import json
import logging
import os
import struct
import threading
import time
from collections import deque

from vllm.v1.metrics.stats import RequestSpecDecodeMetrics


# Shared with the import-failure fallback, even when API and core share a process.
FAILURE = os.__dict__.setdefault("_dsv41_d62_failure", {})


def fail():
    """Trip once per process; never format exception text or request contents."""
    marker = object()
    if FAILURE.setdefault("first", marker) is not marker:
        return
    FAILURE["errors"] = 1
    try:
        logging.getLogger(__name__).warning("D62 disabled after internal error")
    except BaseException:
        # A broken logging handler must not turn telemetry loss into engine loss.
        FAILURE["warning_errors"] = 1


def call(target, method, *args):
    """The only engine/API entry point; argument inspection belongs inside it."""
    if FAILURE:
        return None
    try:
        return getattr(target, method)(*args)
    except BaseException:
        fail()
        return None


def attach_metadata(params, request, raw_request):
    # Commit only after validation succeeds, preserving the original on failure.
    extra = dict(params.extra_args or {})
    extra["dsv41_req_meta"] = api_metadata(request, raw_request)
    params.extra_args = extra


def api_metadata(request, raw_request):
    """Only allowlisted values; never copy headers, URLs or tool definitions."""
    path = raw_request.url.path if raw_request is not None else None
    endpoint = path if path in ("/v1/messages", "/v1/chat/completions") else "other"
    ua = (raw_request.headers.get("user-agent", "")[:512].lower()
          if raw_request is not None else "")
    family = "unknown"
    for needle, name in (("claude-cli", "claude-cli"), ("claude-code", "claude-cli"),
                         ("codex", "codex"), ("openai-python", "openai-python"),
                         ("anthropic-python", "anthropic-python"), ("curl/", "curl")):
        if needle in ua:
            family = name
            break
    return {"endpoint": endpoint, "stream": bool(request.stream),
            "ua_family": family, "tool_count": len(request.tools or ())}


def clean_metadata(value):
    # extra_args can also be supplied by SDK clients. Revalidate at the core.
    value = value if isinstance(value, dict) else {}
    endpoint = value.get("endpoint")
    family = value.get("ua_family")
    tools = value.get("tool_count")
    stream = value.get("stream")
    return {
        "endpoint": endpoint if endpoint in ("/v1/messages", "/v1/chat/completions") else "other",
        "ua_family": family if family in ("claude-cli", "codex", "openai-python",
                                         "anthropic-python", "curl") else "unknown",
        "stream": stream if type(stream) is bool else None,
        "tool_count": tools if type(tools) is int and 0 <= tools <= 100000 else None,
    }


# dsv41 D62S: log temperature / top_p / top_k as coarse bucket labels only, never raw values.
# dsv41 v2: always written (production ran DSV41_REQ_LOG_SAMPLING=1).
_TEMP_EDGES = ((0.3, "le0.3"), (0.6, "le0.6"), (0.8, "le0.8"), (1.0, "le1.0"))  # dsv41 D62S
_TOP_P_EDGES = ((0.8, "lt0.8"), (0.9, "lt0.9"), (0.95, "lt0.95"), (1.0, "lt1"))  # dsv41 D62S
_TOP_K_EDGES = ((20, "le20"), (50, "le50"), (100, "le100"))  # dsv41 D62S


def sampling_buckets(params):  # dsv41 D62S
    """{sampling_temp, sampling_top_p, sampling_top_k} bucket labels of the effective SamplingParams."""
    if params is None:
        return {}

    def num(x):
        return type(x) in (int, float) and x == x  # bool is not a number here; NaN is not either

    t, p, k = getattr(params, "temperature", None), getattr(params, "top_p", None), getattr(params, "top_k", None)
    if t is None:
        temp = "unset"
    elif not num(t):
        temp = "other"
    elif t < 1e-5:
        temp = "0"
    else:
        temp = next((lab for edge, lab in _TEMP_EDGES if t <= edge), "gt1.0")
    if p is None:
        top_p = "unset"
    elif not num(p):
        top_p = "other"
    elif p >= 1.0:
        top_p = "1"
    else:
        top_p = next((lab for edge, lab in _TOP_P_EDGES if p < edge), "other")
    if k is None:
        top_k = "unset"
    elif type(k) is not int:
        top_k = "other"
    elif k <= 0:
        top_k = "off"
    else:
        top_k = next((lab for edge, lab in _TOP_K_EDGES if k <= edge), "gt100")
    return {"sampling_temp": temp, "sampling_top_p": top_p, "sampling_top_k": top_k}


class JsonlWriter:
    """One writer per path. Use {pid} in the path with multiple engine cores.

    close() is for tests/explicit teardown only, never called by an engine hook.
    Counters are cumulative, attached at write time. A hard process exit can
    lose queued records and the final counters. There is deliberately no fsync.
    """

    def __init__(self, path, capacity=512, max_bytes=16 * 1024 * 1024, backups=3):
        if capacity < 1 or max_bytes < 256 or backups < 1:
            raise ValueError("invalid D62 writer bounds")
        self.path = path.replace("{pid}", str(os.getpid()))
        self.capacity, self.max_bytes, self.backups = capacity, max_bytes, backups
        self.pending = deque()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.dropped_full = self.dropped_busy = self.write_errors = self.oversize = 0
        self.written = 0
        self._owner = None
        self.thread = threading.Thread(target=self._run, name="dsv41-req-log", daemon=True)
        self.thread.start()

    def submit(self, record):
        if not self.lock.acquire(blocking=False):
            self.dropped_busy += 1
            return False
        try:
            if FAILURE:
                return False
            if len(self.pending) >= self.capacity or self.stop.is_set():
                self.dropped_full += 1
                return False
            self.pending.append(record)
            return True
        finally:
            self.lock.release()

    def _write(self, record):
        if self._owner is None:
            fd = os.open(self.path + ".lock", os.O_CREAT | os.O_WRONLY, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                os.close(fd)
                raise
            self._owner = fd
        record = dict(record, loss={"queue_full": self.dropped_full, "lock_busy": self.dropped_busy,
                                    "write_errors": self.write_errors, "oversize": self.oversize})
        data = (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode()
        if len(data) > min(self.max_bytes, 16384):
            self.oversize += 1
            return
        size = os.path.getsize(self.path) if os.path.exists(self.path) else 0
        if size + len(data) > self.max_bytes:
            for index in range(self.backups, 0, -1):
                src = self.path if index == 1 else self.path + "." + str(index - 1)
                dst = self.path + "." + str(index)
                if os.path.exists(src):
                    os.replace(src, dst)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            # Partial writes are completed by the worker, never by the engine.
            offset = 0
            while offset < len(data):
                count = os.write(fd, data[offset:])
                if count <= 0:
                    raise OSError("D62 zero-length write")
                offset += count
        finally:
            os.close(fd)
        self.written += 1

    def _run(self):
        try:
            while not FAILURE:
                with self.lock:
                    record = self.pending.popleft() if self.pending else None
                    if record is None and self.stop.is_set():
                        return
                if record is None:
                    self.stop.wait(0.05)
                    continue
                self._write(record)
        except BaseException:
            self.write_errors += 1
            fail()
        finally:
            if self._owner is not None:
                try:
                    os.close(self._owner)
                except BaseException:
                    fail()
            self.stop.set()

    def close(self, timeout=0.2):
        self.stop.set()
        self.thread.join(timeout)
        return not self.thread.is_alive()


class RequestRecord:
    def __init__(self, record, spec_tokens):
        self.record = record
        self.spec = RequestSpecDecodeMetrics.new(spec_tokens)
        self.active_since = None
        self.first = self.last = None
        self.done = False
        self.itl = {}
        self.prefill_starts = 0
        self.total_at_last = self.own_at_last = 0
        self.other_prefill_at_last = False


class RequestRecorder:
    def __init__(self, path, writer=None):
        self.salt = os.urandom(32)
        self.run_id = os.urandom(12).hex()
        self.wall_origin = time.time()
        self.mono_origin = time.monotonic()
        self.sequence = 0
        self.batches = {}
        self.active_prefills = {}
        self.prefill_starts = 0
        self.writer = writer if writer is not None else JsonlWriter(path)

    def _hash(self, label, payload):
        return hashlib.blake2b(label + payload, key=self.salt, digest_size=16).hexdigest()

    def add(self, request, scheduler):
        now = time.monotonic()
        running, waiting = scheduler.get_request_counts()
        params = request.sampling_params
        metadata = clean_metadata((params.extra_args or {}).get("dsv41_req_meta")
                                  if params is not None else None)
        record = {
            "schema": "dsv41.req.v1", "run_id": self.run_id,
            "request_key": self._hash(b"request\0", request.request_id.encode()),
            "arrival_unix": request.arrival_time, "queued_mono": now,
            "clock_unix": self.wall_origin, "clock_mono": self.mono_origin,
            "scheduled_mono": None, "first_token_mono": None, "last_token_mono": None,
            "prompt_tokens": request.num_prompt_tokens,
            "cached_tokens": None, "local_cached_tokens": None, "external_cached_tokens": None,
            "uncached_prompt_tokens": None, "generated_tokens": 0,
            "max_tokens": request.max_tokens if params is not None else None,
            "running_at_arrival": running, "waiting_at_arrival": waiting,
            "slot_seconds": 0.0, "scheduled_steps": 0, "decode_steps": 0,
            "output_steps": 0, "scheduled_prefill_tokens": 0,
            "image_count": sum(f.modality == "image" for f in request.mm_features),
            "streaming_input": request.resumable, **metadata,
        }
        record.update(sampling_buckets(params))  # dsv41 D62S: log coarse buckets only
        ids = request.prompt_token_ids
        for count in (256, 2048):
            # Embedding placeholders are not prompt identities.
            usable = ids is not None and request.prompt_embeds is None
            prefix = ids[:count] if usable else []
            record["prefix_" + str(count)] = (
                self._hash(b"prefix\0" + str(count).encode(),
                           struct.pack("<" + "q" * len(prefix), *prefix))
                if usable else None
            )
            record["prefix_" + str(count) + "_tokens"] = len(prefix) if usable else None
        request._d62_record = RequestRecord(record, scheduler.num_spec_tokens)

    def scheduled(self, scheduler, output, now):
        # Local sidecar for the in-flight batch, not an IPC schema extension.
        batch = {}
        total_prefill = 0
        for req_id, count in output.num_scheduled_tokens.items():
            request = scheduler.requests[req_id]
            prefill = min(count, max(0, request.num_prompt_tokens - request.num_computed_tokens))
            batch[req_id] = (request.num_tokens, prefill)
            total_prefill += prefill
        if batch:
            # Hold the object until completion: Python cannot recycle its id.
            self.batches[id(output)] = (output, batch, total_prefill)
        for req_id, (context, prefill) in batch.items():
            state = self._state(scheduler.requests[req_id])
            rec = state.record
            if state.active_since is None:
                state.active_since = now
            if rec["scheduled_mono"] is None:
                rec["scheduled_mono"] = now
            rec["scheduled_steps"] += 1
            rec["decode_steps"] += int(prefill == 0)
            rec["scheduled_prefill_tokens"] += prefill
            if prefill:
                self.prefill_starts += 1
                state.prefill_starts += 1
                self.active_prefills[req_id] = self.active_prefills.get(req_id, 0) + 1

    def take_batch(self, output):
        now = time.monotonic()
        saved = self.batches.pop(id(output), None)
        if saved is None:
            if output.num_scheduled_tokens:
                raise ValueError("missing D62 batch")
            return ({}, 0, now)
        owner, batch, total_prefill = saved
        if owner is not output:
            raise ValueError("mismatched D62 batch")
        for req_id, (_, prefill) in batch.items():
            if prefill:
                remaining = self.active_prefills[req_id] - 1
                if remaining:
                    self.active_prefills[req_id] = remaining
                else:
                    del self.active_prefills[req_id]
        return batch, total_prefill, now

    @staticmethod
    def _state(request):
        state = getattr(request, "_d62_record", None)
        if state is None:
            raise ValueError("missing D62 record")
        return state

    def pause(self, request, now=None):
        state = self._state(request)
        if now is None:
            now = time.monotonic()
        if state.active_since is not None:
            state.record["slot_seconds"] += max(0.0, now - state.active_since)
            state.active_since = None

    def spec(self, request, output, drafted, accepted):
        if output.num_invalid_spec_tokens:
            drafted -= output.num_invalid_spec_tokens.get(request.request_id, 0)
        self._state(request).spec.observe(drafted, accepted)

    @staticmethod
    def prefill(rec, prefill):
        if (prefill is not None and rec["cached_tokens"] is None
                and prefill.num_prompt_tokens == rec["prompt_tokens"]):
            rec["cached_tokens"] = prefill.num_cached_tokens
            rec["local_cached_tokens"] = prefill.num_local_cached_tokens
            rec["external_cached_tokens"] = prefill.num_external_cached_tokens
            rec["uncached_prompt_tokens"] = prefill.num_computed_tokens

    def output(self, request, new_token_ids, prefill, batch_info):
        state = self._state(request)
        batch, total_prefill, now = batch_info
        entry = batch.get(request.request_id)
        if entry is None:
            raise ValueError("missing D62 batch entry")
        context, own_prefill = entry
        rec = state.record
        self.prefill(rec, prefill)
        count = len(new_token_ids)
        if count == 0:
            return
        if state.first is None:
            state.first = now
            rec["first_token_mono"] = now
        else:
            # Fixed bins bound memory regardless of output length.
            context_bin = next((edge for edge in (8192, 32768, 131072, 524288)
                                if context <= edge), "over_524288")
            # Other prompt work active at the previous output, or dispatched
            # since it, overlaps this output gap in the CPU dispatch timeline.
            overlap = (state.other_prefill_at_last or
                       self.prefill_starts - state.total_at_last >
                       state.prefill_starts - state.own_at_last)
            key = (context_bin, overlap, total_prefill > own_prefill)
            bucket = state.itl.setdefault(key, [0, 0.0, 0])
            bucket[0] += 1
            bucket[1] += max(0.0, now - state.last)
            bucket[2] += count
        state.last = now
        state.total_at_last = self.prefill_starts
        state.own_at_last = state.prefill_starts
        state.other_prefill_at_last = len(self.active_prefills) > int(
            request.request_id in self.active_prefills)
        rec["last_token_mono"] = now
        rec["generated_tokens"] += count
        rec["output_steps"] += 1

    def finish(self, request, scheduler):
        state = self._state(request)
        if state.done:
            return
        state.done = True
        now = time.monotonic()
        self.pause(request, now)
        rec = state.record
        self.prefill(rec, request.prefill_stats)
        self.sequence += 1
        rec["sequence"] = self.sequence
        rec["finish_mono"] = now
        rec["finish_reason"] = str(request.get_finished_reason())
        rec["preemptions"] = request.num_preemptions
        # Normal finish is observed before queue removal; abort after removal.
        # Exclude terminal entries consistently (including other batch finishes).
        rec["running_at_finish"] = sum(not r.is_finished() for r in scheduler.running)
        # v2: upstream folded skipped_waiting into waiting and added the two
        # KV-wait queues; all of them are "waiting behind the running set".
        rec["waiting_at_finish"] = sum(
            not r.is_finished()
            for q in (scheduler.waiting,
                      getattr(scheduler, "kv_holding_waiting", ()),
                      getattr(scheduler, "async_kv_waiting", ()))
            for r in q)
        spec = state.spec.to_dict()
        rec["spec_steps"] = spec["num_spec_steps"]
        rec["spec_drafted"] = spec["num_draft_tokens"]
        rec["spec_accepted"] = spec["num_accepted_draft_tokens"]
        rec["itl"] = [{"context_le": key[0], "co_prefill": key[1], "same_batch_prefill": key[2],
                       "gaps": value[0], "seconds": value[1], "tokens": value[2]}
                      for key, value in state.itl.items()]
        # dsv41 U1: per-request attribution, absent when U1 is off.
        u1 = request.__dict__.get("dsv41_u1")
        if u1 is not None:
            rec["u1"] = {"held_steps": u1[0], "boosted_steps": u1[1], "admitted_under_cap": u1[2]}
            st = getattr(getattr(scheduler, "_u1", None), "st", None)
            if st is not None:
                rec["u1_totals"] = dict(st)
        # dsv41 COLDDIAG: why a large prompt was cold (ints, floats, a reason); absent when off / below the bar.
        cold = request.__dict__.get("dsv41_cold")
        if cold is not None:
            rec["cold"] = dict(cold)
        self.writer.submit(rec)
