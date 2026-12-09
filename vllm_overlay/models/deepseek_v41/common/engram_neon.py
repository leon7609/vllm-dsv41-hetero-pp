# SPDX-License-Identifier: Apache-2.0
# dsv41 neon-engram
"""dsv41 neon-engram: persistent C thread pool, O(1)-reset C dedup, pinned inv_ids,
and zero-sync CPU n-gram hashing (prefill + decode mirror) for disk Engram.

dsv41 v2: fixed behaviour (the former switches folded to production's values):
  persistent C thread pool + fast C dedup + pinned inv_ids on every disk table (was DSV41_NEON_ENGRAM)
  zero-sync C hashing + 4-slot pinned host ring (was DSV41_NEON_ENGRAM_SYNCFREE=1)
  DecMirror for steady-state decode (was DSV41_NEON_ENGRAM_DEC, default 1)
  asynchronous prefill H2D on a copy stream above 96 rows (was DSV41_NEON_ENGRAM_ASYNC_H2D=1)
  A step whose rows the host cannot prove (build_plan returns None) keeps the GPU hash kernel and reads the
  disk through the same C pool (NeonDiskTable.gather_gpu_ids).
"""

from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor
import ctypes
import functools
import hashlib
import os
import subprocess
import tempfile
import threading
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# The former GPU-hash diagnostic state lived here.
# The production host path always passes NULL for the comparison output.

IMAGE_SENTINEL_ID: int = 129264
DEC_KEEP: int = 16
RING_SLOTS: int = 4
DEC_RING_SLOTS: int = 16  # dsv41 neon-engram-no-quiesce: > D_B=5 so decode H2D never stalls
DEC_SLOT_MAX_T: int = 96
DEC_SLOT_MAX_IDS: int = 2048  # covers DEC_SLOT_MAX_T * 16 local_heads with headroom

# Keep the source below at its original line.
# The compiled host-side library is keyed by the contents of this string.

_ENGRAM_NEON_C = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MAX_POOL_THREADS 16

typedef struct {
    int fd_w;
    int fd_s;
    int64_t base_w;
    int64_t base_s;
    const int64_t *rows;
    int64_t n;
    uint8_t *vals;
    uint8_t *scales;
    int dim;
    int sdim;
    int active_threads;
} pool_job_t;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_worker[MAX_POOL_THREADS];
    pthread_cond_t cv_done;
    pthread_t tids[MAX_POOL_THREADS];
    uint64_t worker_gen[MAX_POOL_THREADS];
    int num_workers;
    int pending;
    int64_t bad_reads;
    pool_job_t job;
} neon_pool_t;

static neon_pool_t g_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
    .num_workers = 0,
    .pending = 0,
    .bad_reads = 0,
};

static int64_t run_slice(const pool_job_t *j, int tid, int nthreads) {
    int64_t per = (j->n + nthreads - 1) / nthreads;
    int64_t lo = (int64_t)tid * per;
    int64_t hi = lo + per;
    if (hi > j->n) hi = j->n;
    int64_t bad = 0;
    for (int64_t i = lo; i < hi; i++) {
        int64_t r = j->rows[i];
        ssize_t a = pread(j->fd_w, j->vals + i * j->dim, j->dim, j->base_w + r * j->dim);
        ssize_t b = pread(j->fd_s, j->scales + i * j->sdim, j->sdim, j->base_s + r * j->sdim);
        if (a != j->dim || b != j->sdim) bad++;
    }
    return bad;
}

typedef struct {
    int id;
} worker_arg_t;

static worker_arg_t g_wargs[MAX_POOL_THREADS];

static void *pool_worker(void *arg) {
    int id = ((worker_arg_t *)arg)->id;
    uint64_t seen = 0;
    pthread_mutex_lock(&g_pool.mu);
    for (;;) {
        while (g_pool.worker_gen[id] == seen) {
            pthread_cond_wait(&g_pool.cv_worker[id], &g_pool.mu);
        }
        seen = g_pool.worker_gen[id];
        pool_job_t job = g_pool.job;
        pthread_mutex_unlock(&g_pool.mu);

        /* Worker i runs slice (id + 1); caller thread runs slice 0! */
        int64_t bad = run_slice(&job, id + 1, job.active_threads);

        pthread_mutex_lock(&g_pool.mu);
        g_pool.bad_reads += bad;
        g_pool.pending--;
        if (g_pool.pending == 0) {
            pthread_cond_signal(&g_pool.cv_done);
        }
    }
    return NULL;
}

static void ensure_pool(int need_workers) {
    if (need_workers > MAX_POOL_THREADS) need_workers = MAX_POOL_THREADS;
    if (need_workers < 1) need_workers = 1;
    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.num_workers < need_workers) {
        int i = g_pool.num_workers;
        pthread_cond_init(&g_pool.cv_worker[i], NULL);
        g_pool.worker_gen[i] = 0;
        g_wargs[i].id = i;
        if (pthread_create(&g_pool.tids[i], NULL, pool_worker, &g_wargs[i]) != 0) {
            break;
        }
        g_pool.num_workers = i + 1;
    }
    pthread_mutex_unlock(&g_pool.mu);
}

int64_t neon_pread_pool(int fd_w, int fd_s, int64_t base_w, int64_t base_s,
                        const int64_t *rows, int64_t n, uint8_t *vals,
                        uint8_t *scales, int dim, int sdim, int max_threads) {
    if (n <= 0) return 0;
    /* Decode small batches (n <= 4): inline 1-thread pread avoids all mutex/futex
       wake overhead; medium batches scale 1 thread per 4 rows (dsv41 neon-engram-no-quiesce). */
    if (n <= 4 || max_threads <= 1) {
        pool_job_t j = {fd_w, fd_s, base_w, base_s, rows, n, vals, scales, dim, sdim, 1};
        return run_slice(&j, 0, 1);
    }
    int cap = max_threads;
    if (cap > MAX_POOL_THREADS) cap = MAX_POOL_THREADS;
    int active = (int)((n + 3) / 4);
    if (active > cap) active = cap;
    if (active <= 1) {
        pool_job_t j = {fd_w, fd_s, base_w, base_s, rows, n, vals, scales, dim, sdim, 1};
        return run_slice(&j, 0, 1);
    }
    int n_helpers = active - 1;
    ensure_pool(n_helpers);
    pthread_mutex_lock(&g_pool.mu);
    if (n_helpers > g_pool.num_workers) n_helpers = g_pool.num_workers;
    active = n_helpers + 1;
    if (active <= 1) {
        pthread_mutex_unlock(&g_pool.mu);
        pool_job_t j = {fd_w, fd_s, base_w, base_s, rows, n, vals, scales, dim, sdim, 1};
        return run_slice(&j, 0, 1);
    }
    pool_job_t job = {fd_w, fd_s, base_w, base_s, rows, n, vals, scales, dim, sdim, active};
    g_pool.job = job;
    g_pool.pending = n_helpers;
    g_pool.bad_reads = 0;
    for (int i = 0; i < n_helpers; i++) {
        g_pool.worker_gen[i]++;
        pthread_cond_signal(&g_pool.cv_worker[i]);
    }
    pthread_mutex_unlock(&g_pool.mu);

    int64_t bad0 = run_slice(&job, 0, active);

    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.pending > 0) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
    int64_t bad = bad0 + g_pool.bad_reads;
    pthread_mutex_unlock(&g_pool.mu);
    return bad;
}

/* Generation-stamped open-addressed hash table for O(1)-reset dedup (no memset!). */
typedef struct {
    int64_t key;
    int32_t val;
    uint32_t gen;
} ht_entry_t;

typedef struct {
    ht_entry_t *entries;
    uint64_t cap;
    uint32_t gen;
    int64_t *uniq_buf;
    int64_t uniq_cap;
} dedup_ctx_t;

static dedup_ctx_t g_ht = {NULL, 0, 0, NULL, 0};

static int ensure_ht(int64_t need_entries, int64_t need_uniq) {
    uint64_t cap = 4096;
    while (cap < (uint64_t)need_entries * 2ULL) cap <<= 1;
    if (cap > g_ht.cap) {
        ht_entry_t *p = (ht_entry_t *)calloc(cap, sizeof(ht_entry_t));
        if (!p) return -1;
        free(g_ht.entries);
        g_ht.entries = p;
        g_ht.cap = cap;
        g_ht.gen = 1;
    } else {
        g_ht.gen++;
        if (g_ht.gen == 0) {
            memset(g_ht.entries, 0, g_ht.cap * sizeof(ht_entry_t));
            g_ht.gen = 1;
        }
    }
    if (need_uniq > g_ht.uniq_cap) {
        int64_t *u = (int64_t *)malloc((size_t)need_uniq * sizeof(int64_t));
        if (!u) return -1;
        free(g_ht.uniq_buf);
        g_ht.uniq_buf = u;
        g_ht.uniq_cap = need_uniq;
    }
    return 0;
}

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

static inline int32_t ht_insert(int64_t key, int64_t *n_uniq, int64_t max_uniq) {
    uint64_t mask = g_ht.cap - 1;
    uint64_t idx = mix64((uint64_t)key) & mask;
    uint32_t gen = g_ht.gen;
    ht_entry_t *e = g_ht.entries;
    for (;;) {
        if (e[idx].gen != gen) {
            int64_t u = *n_uniq;
            if (u >= max_uniq) return -2;
            e[idx].key = key;
            e[idx].val = (int32_t)u;
            e[idx].gen = gen;
            g_ht.uniq_buf[u] = key;
            *n_uniq = u + 1;
            return (int32_t)u;
        }
        if (e[idx].key == key) {
            return e[idx].val;
        }
        idx = (idx + 1) & mask;
    }
}

/* Dedup ids[0..total) (int32) in [vocab_start, vocab_end), fill out_inv[0..total),
   and pread unique rows into vals/scales.
   Returns n_unique >= 0 on success, -1 on alloc error, -2 on capacity overflow, -3 on short read. */
int64_t neon_dedup_and_gather_i32(
    const int32_t *ids, int64_t total,
    int64_t vocab_start, int64_t vocab_end, int64_t capacity,
    int32_t *out_inv,
    int fd_w, int fd_s, int64_t base_w, int64_t base_s,
    uint8_t *vals, uint8_t *scales, int dim, int sdim, int max_threads
) {
    if (total <= 0) return 0;
    if (ensure_ht(total, capacity) != 0) return -1;
    int64_t span = vocab_end - vocab_start;
    int64_t n_uniq = 0;
    for (int64_t i = 0; i < total; i++) {
        int64_t loc = (int64_t)ids[i] - vocab_start;
        if (loc >= 0 && loc < span) {
            int32_t u = ht_insert(loc, &n_uniq, capacity);
            if (u == -2) return -2;
            out_inv[i] = u;
        } else {
            out_inv[i] = -1;
        }
    }
    int64_t bad = neon_pread_pool(fd_w, fd_s, base_w, base_s,
                                  g_ht.uniq_buf, n_uniq, vals, scales,
                                  dim, sdim, max_threads);
    if (bad != 0) return -3;
    return n_uniq;
}

/* Exact CPU equivalent of _hash_ids_kernel for ONE engram layer + dedup + pread!
   windows: [T, max_ngram] int32 where windows[t, shift] is token at (pos - shift),
            or -1 if (pos - shift) < 0 (matches lookback < 0 -> blocked = 1).
   If out_hashes != NULL, stores [T, local_heads] int32 global hashes (for CHECK mode).
   Returns n_unique >= 0 on success, negative on error. */
int64_t neon_hash_dedup_gather(
    const int32_t *windows, int64_t T, int max_ngram, int num_heads,
    int head_start, int local_heads,
    const int32_t *token_map, int64_t vocab_len,
    int64_t pad_id, int32_t image_sentinel_id,
    const int64_t *multipliers,   /* [max_ngram] for this layer */
    const int64_t *primes,        /* [(max_ngram - 1) * num_heads] for this layer */
    const int64_t *offsets,       /* [(max_ngram - 1) * num_heads] for this layer */
    int64_t vocab_start, int64_t vocab_end, int64_t capacity,
    int32_t *out_inv,             /* [T * local_heads] pinned int32 */
    int32_t *out_hashes,          /* optional [T * local_heads] int32 for verify */
    int fd_w, int fd_s, int64_t base_w, int64_t base_s,
    uint8_t *vals, uint8_t *scales, int dim, int sdim, int max_threads
) {
    int64_t total = T * (int64_t)local_heads;
    if (total <= 0) return 0;
    if (ensure_ht(total, capacity) != 0) return -1;
    int64_t span = vocab_end - vocab_start;
    int64_t n_uniq = 0;
    int total_cols = (max_ngram - 1) * num_heads;
    int head_end = head_start + local_heads;
    if (head_end > total_cols) head_end = total_cols;

    for (int64_t t = 0; t < T; t++) {
        const int32_t *w = windows + t * max_ngram;
        int blocked = 0;
        int64_t rolling = 0;
        int32_t *inv_row = out_inv + t * local_heads;
        int32_t *h_row = out_hashes ? (out_hashes + t * local_heads) : NULL;
        for (int shift = 0; shift < max_ngram; shift++) {
            int32_t tok = w[shift];
            int64_t src;
            if (tok < 0) {
                /* lookback < 0 -> blocked */
                blocked = 1;
                src = pad_id;
            } else if (tok == image_sentinel_id) {
                blocked = 1;
                src = -1;
            } else if (tok < vocab_len) {
                src = (int64_t)token_map[tok];
            } else {
                src = pad_id;
            }
            int64_t val = blocked ? pad_id : src;
            rolling ^= val * multipliers[shift];
            if (shift > 0) {
                int col0 = (shift - 1) * num_heads;
                for (int h = 0; h < num_heads; h++) {
                    int col = col0 + h;
                    if (col < head_start || col >= head_end) continue;
                    int lh = col - head_start;
                    int64_t hashed = (rolling % primes[col]) + offsets[col];
                    if (h_row) h_row[lh] = (int32_t)hashed;
                    int64_t loc = hashed - vocab_start;
                    if (loc >= 0 && loc < span) {
                        int32_t u = ht_insert(loc, &n_uniq, capacity);
                        if (u == -2) return -2;
                        inv_row[lh] = u;
                    } else {
                        inv_row[lh] = -1;
                    }
                }
            }
        }
        for (int lh = head_end - head_start; lh < local_heads; lh++) {
            inv_row[lh] = -1;
            if (h_row) h_row[lh] = -1;
        }
    }
    int64_t bad = neon_pread_pool(fd_w, fd_s, base_w, base_s,
                                  g_ht.uniq_buf, n_uniq, vals, scales,
                                  dim, sdim, max_threads);
    if (bad != 0) return -3;
    return n_uniq;
}
"""


@functools.cache
def _neon_lib():
    cache_dir = os.path.join(
        os.environ.get("VLLM_CACHE_ROOT", os.path.expanduser("~/.cache/vllm")),
        "engram_pread",
    )
    os.makedirs(cache_dir, exist_ok=True)
    digest = hashlib.sha256(_ENGRAM_NEON_C.encode()).hexdigest()[:16]
    so_path = os.path.join(cache_dir, f"engram_neon_{digest}.so")
    if not os.path.exists(so_path):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "engram_neon.c")
            with open(src, "w") as f:
                f.write(_ENGRAM_NEON_C)
            out = os.path.join(tmp, "engram_neon.so")
            subprocess.run(
                ["gcc", "-O3", "-shared", "-fPIC", "-pthread", src, "-o", out],
                check=True,
                capture_output=True,
            )
            os.replace(out, so_path)
    lib = ctypes.CDLL(so_path)
    lib.neon_pread_pool.restype = ctypes.c_int64
    lib.neon_pread_pool.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.neon_dedup_and_gather_i32.restype = ctypes.c_int64
    lib.neon_dedup_and_gather_i32.argtypes = [
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.neon_hash_dedup_gather.restype = ctypes.c_int64
    lib.neon_hash_dedup_gather.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    return lib


class _Slot:
    __slots__ = ("vals", "scales", "inv", "np_vals", "np_scales", "np_inv", "ev", "used")

    def __init__(self, vals: torch.Tensor, scales: torch.Tensor, inv: torch.Tensor, is_cuda: bool):
        self.vals = vals
        self.scales = scales
        self.inv = inv
        self.np_vals = vals.numpy()
        self.np_scales = scales.numpy()
        self.np_inv = inv.numpy()
        self.ev = torch.cuda.Event(blocking=False) if is_cuda else None
        self.used = False


_ACTIVE_ASYNC_TABLES: list[NeonDiskTable] = []
_SHARED_IO_POOL_LOCK = threading.Lock()
_SHARED_IO_POOL: ThreadPoolExecutor | None = None


def _get_shared_io_pool() -> ThreadPoolExecutor:
    """Single process-wide background executor so non-reentrant C state
    (g_pool / g_ht in _ENGRAM_NEON_C) is never entered concurrently."""
    global _SHARED_IO_POOL
    if _SHARED_IO_POOL is None:
        with _SHARED_IO_POOL_LOCK:
            if _SHARED_IO_POOL is None:
                _SHARED_IO_POOL = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="neon-engram-io"
                )
    return _SHARED_IO_POOL


def flush_async_h2d() -> None:
    """Wait current stream on any pending prefill Engram copy_stream (e.g. before NestStash.stash)."""
    if not _ACTIVE_ASYNC_TABLES:
        return
    cur = torch.cuda.current_stream()
    for tt in _ACTIVE_ASYNC_TABLES:
        if tt.pending_async and tt.ready_ev is not None:
            cur.wait_event(tt.ready_ev)
            tt.pending_async = False


class NeonDiskTable:
    """Attached to every _DiskEngramTable (dsv41 v2: no switch)."""

    def __init__(self, table: Any) -> None:
        self.table = table
        self.lib = _neon_lib()
        self.is_cuda = table.device.type == "cuda"
        cap = table.capacity
        # Device inverse-index buffer (reused every step on the compute stream)
        self.dev_inv = torch.empty((cap,), dtype=torch.int32, device=table.device)
        # Pinned host staging ring: RING_SLOTS (syncfree mode; dsv41 v2: the 1-slot pool-only mode is gone)
        nslots = RING_SLOTS
        self.slots: list[_Slot] = []
        for i in range(nslots):
            if i == 0:
                hv, hs = table.host_vals, table.host_scales
            else:
                hv = torch.empty((cap, table.dim), dtype=torch.uint8, device="cpu", pin_memory=self.is_cuda)
                hs = torch.empty((cap, table.scale_dim), dtype=torch.uint8, device="cpu", pin_memory=self.is_cuda)
            hi = torch.empty((cap,), dtype=torch.int32, device="cpu", pin_memory=self.is_cuda)
            self.slots.append(_Slot(hv, hs, hi, self.is_cuda))
        self.cursor = 0
        # dsv41 neon-engram-no-quiesce: dedicated 16-slot decode staging ring (> D_B=5)
        # so nested decodes never wait on an in-flight prefill H2D slot or trigger host sync.
        self.dec_cap = min(cap, DEC_SLOT_MAX_IDS)
        self.dec_slots: list[_Slot] = []
        for _ in range(DEC_RING_SLOTS):
            dhv = torch.empty((self.dec_cap, table.dim), dtype=torch.uint8, device="cpu", pin_memory=self.is_cuda)
            dhs = torch.empty((self.dec_cap, table.scale_dim), dtype=torch.uint8, device="cpu", pin_memory=self.is_cuda)
            dhi = torch.empty((self.dec_cap,), dtype=torch.int32, device="cpu", pin_memory=self.is_cuda)
            self.dec_slots.append(_Slot(dhv, dhs, dhi, self.is_cuda))
        self.dec_cursor = 0
        self.armed_windows: np.ndarray | None = None
        self.armed_T: int = 0
        self.armed_key: Any = None
        self.head_start: int = 0
        self.local_heads: int = 0
        self.layer_params: tuple | None = None
        self._io_pool = _get_shared_io_pool()
        self._pending_async_gather: tuple | None = None
        self._async_win_buf: np.ndarray | None = None
        self.stats = collections.Counter()
        self.copy_stream: torch.cuda.Stream | None = None
        self.ready_ev: torch.cuda.Event | None = None
        self.consumed_ev: torch.cuda.Event | None = None
        self.pending_async: bool = False
        self.consumed_used: bool = False
        if self.is_cuda:
            self.copy_stream = torch.cuda.Stream(device=table.device)
            self.ready_ev = torch.cuda.Event()
            self.consumed_ev = torch.cuda.Event()
            _ACTIVE_ASYNC_TABLES.append(self)
        logger.info(
            "dsv41 neon-engram: table %s armed (pool=%d slots=%d syncfree=%d dec=%d async_h2d=%d check=%d)",
            table.weight_key,
            min(table.num_threads, 16),
            nslots,
            1,  # syncfree, dec, async_h2d: fixed on (the line keeps its fields)
            1,
            1,
            0,  # check: fixed off (the line keeps its field)
        )

    def _next_slot(self) -> _Slot:
        slot = self.slots[self.cursor]
        self.cursor = (self.cursor + 1) % len(self.slots)
        if slot.used and slot.ev is not None:
            if not slot.ev.query():
                slot.ev.synchronize()
                self.stats["slot_waits"] += 1
        return slot

    def dec_slot_ready(self) -> bool:
        """Non-blocking check: next decode ring slot will not host-sync (dsv41 neon-engram-no-quiesce)."""
        slot = self.dec_slots[self.dec_cursor]
        return not (slot.used and slot.ev is not None and not slot.ev.query())

    def _next_dec_slot(self) -> _Slot:
        slot = self.dec_slots[self.dec_cursor]
        self.dec_cursor = (self.dec_cursor + 1) % len(self.dec_slots)
        if slot.used and slot.ev is not None:
            if not slot.ev.query():
                slot.ev.synchronize()
                self.stats["dec_slot_waits"] += 1
        return slot

    def gather_gpu_ids(
        self, indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Fast GPU-hash path: one D2H into CPU, C O(1) dedup + persistent C thread pool + pinned H2D."""
        self.cancel_pending_async()
        t = self.table
        ids_cpu = indices.to("cpu", torch.int32).contiguous()
        T, H = ids_cpu.shape
        total = T * H
        if total > t.capacity:
            raise RuntimeError(f"neon-engram: {total} ids > capacity {t.capacity}")
        slot = self._next_slot()
        wfd, sfd = t._fd(t.weight_path), t._fd(t.scale_path)
        n = self.lib.neon_dedup_and_gather_i32(
            ids_cpu.data_ptr(), total,
            t.vocab_start, t.vocab_end, t.capacity,
            slot.np_inv.ctypes.data,
            wfd, sfd, t.weight_base, t.scale_base,
            slot.np_vals.ctypes.data, slot.np_scales.ctypes.data,
            t.dim, t.scale_dim, t.num_threads,
        )
        if n < 0:
            raise RuntimeError(f"neon-engram dedup_and_gather failed rc={n}")
        if n > 0:
            t.dev_vals[:n].copy_(slot.vals[:n], non_blocking=True)
            t.dev_scales[:n].copy_(slot.scales[:n], non_blocking=True)
        inv_dev = self.dev_inv[:total]
        inv_dev.copy_(slot.inv[:total], non_blocking=True)
        if slot.ev is not None:
            slot.ev.record()
            slot.used = True
        self.stats["gpu_gathers"] += 1
        return t.dev_vals, t.dev_scales, inv_dev.view(T, H), int(n)

    def cancel_pending_async(self) -> None:
        """Drain and discard any unconsumed background C gather so its slot is released safely."""
        pending = self._pending_async_gather
        if pending is None:
            return
        self._pending_async_gather = None
        fut = pending[1]
        try:
            fut.result()
        except Exception:  # noqa: BLE001
            pass

    def submit_host_windows(
        self,
        windows_i32: np.ndarray,
        head_start: int,
        local_heads: int,
        key: Any,
    ) -> None:
        """Launch GIL-free C hash + dedup + 32-thread pread into an owned pinned slot
        on the background I/O thread; CUDA H2D copies happen later on the main thread
        inside ``join_host_windows``."""
        self.cancel_pending_async()
        if self.layer_params is None or local_heads <= 0:
            return
        (
            token_map_np,
            pad_id,
            max_ngram,
            num_heads,
            mult_np,
            primes_np,
            offsets_np,
        ) = self.layer_params
        t = self.table
        T = int(windows_i32.shape[0])
        total = T * local_heads
        if total <= 0 or total > t.capacity:
            return
        use_dec = total <= self.dec_cap
        slot = self._next_dec_slot() if use_dec else self._next_slot()
        slot_cap = self.dec_cap if use_dec else t.capacity
        wfd, sfd = t._fd(t.weight_path), t._fd(t.scale_path)
        if self._async_win_buf is None or self._async_win_buf.shape[0] < T or self._async_win_buf.shape[1] != max_ngram:
            self._async_win_buf = np.empty((max(T, DEC_SLOT_MAX_T), max_ngram), dtype=np.int32)
        win_copy = self._async_win_buf[:T]
        np.copyto(win_copy, windows_i32)

        def _run_c() -> int:
            return int(
                self.lib.neon_hash_dedup_gather(
                    win_copy.ctypes.data, T, max_ngram, num_heads,
                    head_start, local_heads,
                    token_map_np.ctypes.data, len(token_map_np),
                    pad_id, IMAGE_SENTINEL_ID,
                    mult_np.ctypes.data, primes_np.ctypes.data, offsets_np.ctypes.data,
                    t.vocab_start, t.vocab_end, slot_cap,
                    slot.np_inv.ctypes.data,
                    0,
                    wfd, sfd, t.weight_base, t.scale_base,
                    slot.np_vals.ctypes.data, slot.np_scales.ctypes.data,
                    t.dim, t.scale_dim, t.num_threads,
                )
            )

        fut = self._io_pool.submit(_run_c)
        self._pending_async_gather = (key, fut, slot, T, head_start, local_heads, total)

    def join_host_windows(
        self,
        key: Any,
        T: int,
        head_start: int,
        local_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
        """Complete a matching background gather and enqueue its async H2D copies on the current stream."""
        pending = self._pending_async_gather
        if pending is None:
            return None
        self._pending_async_gather = None
        p_key, fut, slot, p_T, p_hs, p_lh, total = pending
        n = fut.result()
        if p_key != key or p_T != T or p_hs != head_start or p_lh != local_heads:
            self.stats["async_key_mismatch"] += 1
            return None
        if n < 0:
            raise RuntimeError(f"neon-engram async hash_dedup_gather failed rc={n}")
        t = self.table
        if n > 0:
            t.dev_vals[:n].copy_(slot.vals[:n], non_blocking=True)
            t.dev_scales[:n].copy_(slot.scales[:n], non_blocking=True)
        inv_dev = self.dev_inv[:total]
        inv_dev.copy_(slot.inv[:total], non_blocking=True)
        if slot.ev is not None:
            slot.ev.record()
            slot.used = True
        self.stats["host_gathers"] += 1
        self.stats["async_host_gathers"] += 1
        return t.dev_vals, t.dev_scales, inv_dev.view(T, local_heads), int(n)

    def gather_host_windows(
        self,
        windows_i32: np.ndarray,
        head_start: int,
        local_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Zero-sync host-hash path: join early async C gather if matched, else run inline."""
        assert self.layer_params is not None
        T = int(windows_i32.shape[0])
        if self._pending_async_gather is not None and self.armed_key is not None:
            joined = self.join_host_windows(self.armed_key, T, head_start, local_heads)
            if joined is not None:
                return joined
        elif self._pending_async_gather is not None:
            self.cancel_pending_async()
        (
            token_map_np,
            pad_id,
            max_ngram,
            num_heads,
            mult_np,
            primes_np,
            offsets_np,
        ) = self.layer_params
        t = self.table
        total = T * local_heads
        if total > t.capacity:
            raise RuntimeError(f"neon-engram: {total} ids > capacity {t.capacity}")
        use_dec = total <= self.dec_cap
        slot = self._next_dec_slot() if use_dec else self._next_slot()
        slot_cap = self.dec_cap if use_dec else t.capacity
        wfd, sfd = t._fd(t.weight_path), t._fd(t.scale_path)
        n = self.lib.neon_hash_dedup_gather(
            windows_i32.ctypes.data, T, max_ngram, num_heads,
            head_start, local_heads,
            token_map_np.ctypes.data, len(token_map_np),
            pad_id, IMAGE_SENTINEL_ID,
            mult_np.ctypes.data, primes_np.ctypes.data, offsets_np.ctypes.data,
            t.vocab_start, t.vocab_end, slot_cap,
            slot.np_inv.ctypes.data,
            0,  # native hash output is unused; preserve the source and its cache key
            wfd, sfd, t.weight_base, t.scale_base,
            slot.np_vals.ctypes.data, slot.np_scales.ctypes.data,
            t.dim, t.scale_dim, t.num_threads,
        )
        if n < 0:
            raise RuntimeError(f"neon-engram hash_dedup_gather failed rc={n}")
        if n > 0:
            t.dev_vals[:n].copy_(slot.vals[:n], non_blocking=True)
            t.dev_scales[:n].copy_(slot.scales[:n], non_blocking=True)
        inv_dev = self.dev_inv[:total]
        inv_dev.copy_(slot.inv[:total], non_blocking=True)
        if slot.ev is not None:
            slot.ev.record()
            slot.used = True
        self.stats["host_gathers"] += 1
        return t.dev_vals, t.dev_scales, inv_dev.view(T, local_heads), int(n)


def build_windows_i32(toks: np.ndarray, start: int, q: int, max_ngram: int, out: np.ndarray, row0: int) -> None:
    """Fill out[row0:row0+q, 0:max_ngram] where col s is toks[start + i - s] or -1 if < 0."""
    # Fast vectorized slice fill for each shift s in 0..max_ngram-1
    for s in range(max_ngram):
        lo = start - s
        hi = lo + q
        dst = out[row0 : row0 + q, s]
        if lo >= 0:
            dst[:] = toks[lo:hi]
        elif hi <= 0:
            dst[:] = -1
        else:
            pad = -lo
            dst[:pad] = -1
            dst[pad:] = toks[0:hi]


class _ReqMirror:
    __slots__ = ("rid", "prefill", "tail", "total", "nc", "draft", "fed")

    def __init__(self, rid: str, prefill: np.ndarray | None, num_computed: int):
        self.rid = rid
        self.prefill = prefill
        self.tail: list[int] | None = (
            None if prefill is None else [int(x) for x in prefill[-DEC_KEEP:]]
        )
        self.total = 0 if prefill is None else int(len(prefill))
        self.nc = int(num_computed)
        self.draft: np.ndarray | None = None
        self.fed = 0


class NeonEngramHost:
    """Per-rank host mirror for zero-sync prefill + decode Engram hashing."""

    def __init__(self, model: Any, max_tokens: int) -> None:
        eh = model.engram_hash
        self.max_tokens = int(max_tokens)
        self.max_ngram = int(eh.multipliers.shape[1])
        self.num_heads = int(eh.primes.shape[-1])
        self.pad_id = int(eh.pad_id)
        self.token_map_np = np.ascontiguousarray(eh.token_map.detach().cpu().numpy(), dtype=np.int32)
        self.vocab_len = int(len(self.token_map_np))
        mult_all = eh.multipliers.detach().cpu().numpy().astype(np.int64)
        primes_all = eh.primes.detach().cpu().numpy().reshape(mult_all.shape[0], -1).astype(np.int64)
        offsets_all = eh.offsets.detach().cpu().numpy().astype(np.int64)

        self.reqs: dict[int, _ReqMirror] = {}
        self.win_buf = np.empty((self.max_tokens, self.max_ngram), dtype=np.int32)
        self.armed_windows: np.ndarray | None = None
        self.armed_T: int = 0
        self._prefetched: tuple[Any, np.ndarray] | None = None
        self._async_seq: int = 0
        self.stats = collections.Counter()

        # Bind layer hash params to every local disk-backed Engram table
        self.tables: list[NeonDiskTable] = []
        for layer in model.layers[model.start_layer : model.end_layer]:
            engram = getattr(layer, "engram", None)
            if engram is not None and engram.rows_staged_by_runner:
                disk = engram.embed_tokens.disk
                if disk is not None and getattr(disk, "neon", None) is not None:
                    li = int(engram.layer_hash_index)
                    et = engram.embed_tokens
                    head_start = int(getattr(et, "head_start", 0))
                    part_cols = int(getattr(et, "part_n_hash_cols", 0))
                    n_cols = int(getattr(et, "n_hash_cols", part_cols))
                    disk.neon.head_start = head_start
                    disk.neon.local_heads = max(0, min(head_start + part_cols, n_cols) - head_start)
                    disk.neon.layer_params = (
                        self.token_map_np,
                        self.pad_id,
                        self.max_ngram,
                        self.num_heads,
                        np.ascontiguousarray(mult_all[li], dtype=np.int64),
                        np.ascontiguousarray(primes_all[li], dtype=np.int64),
                        np.ascontiguousarray(offsets_all[li], dtype=np.int64),
                    )
                    self.tables.append(disk.neon)

    def add_request(
        self, req_index: int, req_id: str, prefill_token_ids: Any, num_computed: int = 0
    ) -> None:
        arr = None
        if prefill_token_ids is not None:
            a = np.asarray(prefill_token_ids, dtype=np.int32)
            if a.ndim == 1 and (a.size == 0 or (int(a.min()) >= 0 and int(a.max()) < self.vocab_len)):
                arr = np.ascontiguousarray(a, dtype=np.int32)
        self.reqs[int(req_index)] = _ReqMirror(req_id, arr, int(num_computed or 0))

    def remove_request(self, req_id: str) -> None:
        for k in [k for k, v in self.reqs.items() if v.rid == req_id]:
            del self.reqs[k]

    def feed_relay(
        self,
        idx: np.ndarray,
        sampled: np.ndarray,
        num_sampled: np.ndarray,
        num_rejected: np.ndarray,
        draft: np.ndarray | None,
    ) -> None:
        """Apply one harvested SHM relay entry to DecMirror on host."""
        for i in range(len(idx)):
            r = int(idx[i])
            if r < 0:
                continue
            e = self.reqs.get(r)
            if e is None:
                self.stats["dec_feed_miss"] += 1
                continue
            m = int(num_sampled[i])
            if e.tail is not None:
                if m > 0:
                    e.tail.extend(int(x) for x in sampled[i, :m])
                    if len(e.tail) > DEC_KEEP:
                        del e.tail[:-DEC_KEEP]
                    e.total += m
                e.nc -= int(num_rejected[i])
            e.draft = None if draft is None else np.asarray(draft[i], dtype=np.int32)
            e.fed += 1
            self.stats["dec_fed"] += 1

    def after_step(self, ib: Any) -> None:
        """Mirror postprocess_num_computed_tokens after prepare_inputs."""
        idx_np = ib.idx_mapping_np
        qsl = ib.query_start_loc_np
        for i in range(len(idx_np)):
            e = self.reqs.get(int(idx_np[i]))
            if e is not None and e.tail is not None:
                e.nc += int(qsl[i + 1] - qsl[i])

    def build_plan(self, ib: Any) -> np.ndarray | None:
        """Return contiguous [T, max_ngram] int32 window array if ALL rows are host-provable,
        else None (caller falls back cleanly to GPU hash + persistent C pool)."""
        T = int(ib.num_tokens)
        Tp = int(ib.num_tokens_after_padding)
        n = int(ib.num_reqs)
        qsl = ib.query_start_loc_np
        if T <= 0 or Tp < T or len(qsl) < n + 1 or int(qsl[n]) != T or Tp > self.max_tokens:
            self.stats["fallback_shape"] += 1
            return None
        M = self.max_ngram
        win = self.win_buf[:Tp]
        idx_np = ib.idx_mapping_np
        nc_np = ib.num_computed_tokens_np
        plen_np = ib.prefill_len_np
        isp_np = ib.is_prefilling_np
        req_ids = ib.req_ids

        for r in range(n):
            a, b = int(qsl[r]), int(qsl[r + 1])
            q = b - a
            if q <= 0:
                continue
            e = self.reqs.get(int(idx_np[r]))
            if e is None or e.rid != req_ids[r]:
                self.stats["fallback_req"] += 1
                return None
            if bool(isp_np[r]):
                toks = e.prefill
                start = int(nc_np[r])
                if toks is None or len(toks) != int(plen_np[r]) or start < 0 or start + q > len(toks):
                    self.stats["fallback_prefill"] += 1
                    return None
                build_windows_i32(toks, start, q, M, win, a)
            else:
                if (
                    e.tail is None
                    or e.draft is None
                    or e.fed == 0
                    or q < 1
                    or q - 1 > len(e.draft)
                    or e.total < 1
                    or e.nc != e.total - 1
                    or len(e.tail) != min(e.total, DEC_KEEP)
                ):
                    self.stats["fallback_dec"] += 1
                    return None
                tlen = len(e.tail)
                seq = np.empty(tlen + q - 1, dtype=np.int32)
                seq[:tlen] = e.tail
                if q > 1:
                    seq[tlen:] = e.draft[: q - 1]
                if int(seq.min()) < 0 or int(seq.max()) >= self.vocab_len:
                    self.stats["fallback_dec_oob"] += 1
                    return None
                build_windows_i32(seq, tlen - 1, q, M, win, a)
        if Tp > T:
            win[T:Tp] = -1
        self.stats["plan_ok"] += 1
        ok_n = self.stats["plan_ok"]
        if ok_n == 1 or ok_n % 2000 == 0:
            async_ok = sum(tt.stats["async_host_gathers"] for tt in self.tables)
            async_mm = sum(tt.stats["async_key_mismatch"] for tt in self.tables)
            logger.info(
                "[dsv41 neon-engram] stats=%s async_host_gathers=%d async_key_mismatch=%d",
                self.stats,
                async_ok,
                async_mm,
            )
        return win

    def can_prove_decode(
        self,
        so: Any,
        req_id_to_index: dict[str, int],
        pending_relays: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]] | None,
        padded_tokens: int | None = None,
    ) -> bool:
        """Pure read-only proof that nested decode `so` will succeed in `build_plan`
        and stage through `dec_slots` without any host-GPU synchronization
        (dsv41 neon-engram-no-quiesce). Returns False conservatively on any uncertainty."""
        if not self.tables or pending_relays is None:
            return False
        T = int(getattr(so, "total_num_scheduled_tokens", 0) or 0)
        Tp = T if padded_tokens is None else max(T, int(padded_tokens))
        if T <= 0 or Tp > DEC_SLOT_MAX_T or Tp > self.max_tokens:
            return False
        max_cols = max(1, (self.max_ngram - 1) * self.num_heads)
        for tt in self.tables:
            if Tp * max_cols > tt.dec_cap or not tt.dec_slot_ready():
                return False
        nst = getattr(so, "num_scheduled_tokens", None) or {}
        if not nst:
            return False
        # Index pending relays by slot (pure read-only simulation of feed_relay).
        for rid, q_raw in nst.items():
            q = int(q_raw)
            if q <= 0:
                continue
            slot_idx = req_id_to_index.get(rid)
            if slot_idx is None:
                return False
            e = self.reqs.get(int(slot_idx))
            if e is None or e.rid != rid or e.tail is None:
                return False
            tail = list(e.tail)
            total = e.total
            nc = e.nc
            draft = e.draft
            fed = e.fed
            for idx_arr, sampled, num_sampled, num_rejected, draft_arr in pending_relays:
                for i in range(len(idx_arr)):
                    if int(idx_arr[i]) != slot_idx:
                        continue
                    m = int(num_sampled[i])
                    if m > 0:
                        tail.extend(int(x) for x in sampled[i, :m])
                        if len(tail) > DEC_KEEP:
                            del tail[:-DEC_KEEP]
                        total += m
                    nc -= int(num_rejected[i])
                    draft = None if draft_arr is None else draft_arr[i]
                    fed += 1
            if (
                draft is None
                or fed == 0
                or q < 1
                or q - 1 > len(draft)
                or total < 1
                or nc != total - 1
                or len(tail) != min(total, DEC_KEEP)
            ):
                return False
            for tok in tail:
                if tok < 0 or tok >= self.vocab_len:
                    return False
            if q > 1:
                d_slice = draft[: q - 1]
                for tok in d_slice:
                    itok = int(tok)
                    if itok < 0 or itok >= self.vocab_len:
                        return False
        return True

    def submit_async(self, ib: Any) -> bool:
        """Early async prefetch called right after InputBatch creation (before
        prepare_block_tables / prepare_attn) so C hashing + 32-thread pread
        overlap with the rest of the host prologue."""
        # C g_pool / g_ht are process-global and non-reentrant; restrict async
        # overlap to single-table workers so main-thread fallback on one table
        # can never overlap with background C execution on a second table.
        if len(self.tables) != 1:
            return False
        self._prefetched = None
        win = self.build_plan(ib)
        if win is None:
            for tt in self.tables:
                tt.cancel_pending_async()
            return False
        self._async_seq += 1
        key = (int(getattr(ib, "b2_mb_id", 0) or 0), self._async_seq)
        ib._neon_engram_key = key
        self._prefetched = (key, win)
        for tt in self.tables:
            tt.submit_host_windows(win, tt.head_start, tt.local_heads, key)
        return True

    def arm(self, ib: Any) -> bool:
        pref = self._prefetched
        ib_key = getattr(ib, "_neon_engram_key", None)
        if pref is not None and ib_key is not None and pref[0] == ib_key:
            key, win = pref
            self._prefetched = None
        else:
            if pref is not None:
                self.stats["arm_key_mismatch"] += 1
            self._prefetched = None
            for tt in self.tables:
                tt.cancel_pending_async()
            key = None
            win = self.build_plan(ib)
        self.armed_windows = win
        self.armed_T = int(win.shape[0]) if win is not None else 0
        for tt in self.tables:
            tt.armed_windows = win
            tt.armed_T = self.armed_T
            tt.armed_key = key
        return win is not None

    def disarm(self) -> None:
        self.armed_windows = None
        self.armed_T = 0
        self._prefetched = None
        for tt in self.tables:
            tt.armed_windows = None
            tt.armed_T = 0
            tt.armed_key = None
            tt.cancel_pending_async()
