# SPDX-License-Identifier: Apache-2.0
"""dsv41 COLDDIAG: why a large prompt was not served from the prefix cache (observation only, on for supported cache layouts).

    COLD_DIAG_MIN_TOKENS   minimum uncached prompt length for a record (16384 tokens)
    COLD_DIAG_SHADOW       bound on remembered full-attention block hashes (1,000,000)
    COLD_DIAG_LOG_S        cumulative log interval (60 seconds)

Shadow index: full-attention-group block hash -> sequence number of the last request whose prompt contained it,
written when a request is first scheduled (every request, after its own record is taken); a side table maps the
sequence number to (monotonic time, prompt length, request id).  The shadow dicts hold bytes -> int only, so the
garbage collector never tracks them (a tuple value would make every admission re-track the whole dict and the next
collections walk it on the scheduler thread).
Hashes only: no token ids, no text.  Two plain dicts (generations): when the current one holds COLD_DIAG_SHADOW
/ 2 entries it becomes the old one and the previous old one is dropped, so the oldest half goes at once and memory
stays within the bound plus one prompt per generation.  A request is written in one go between rotations, so with
chained hashes "block j remembered" still implies blocks 0..j are, and the deepest remembered block is found by a
binary search over the request's block hashes.

Record (request.__dict__["dsv41_cold"], copied into the D62 finish record as "cold"), for a request with
prompt - (gpu_hit + ram_hit) >= MIN_TOKENS at its first scheduling (not after a preemption):
    gpu_hit, ram_hit   tokens (local_cached_tokens, external_cached_tokens);
    seen               tokens of the deepest prefix an earlier prompt had (full-attention blocks);
    prev_len, prev_gap_s   prompt length of the request that last had that block, seconds since it was scheduled;
    reason             "new"      seen <= hit + one block: the uncached part was never in an earlier prompt;
                       "swa"      the full-attention blocks past the hit are still in the GPU pool (more than one
                                  block of them): the hit stopped because no sliding-window tail allowed a longer one;
                       "inflight" the earlier request that had it is still unfinished (its blocks are not cached yet);
                       "evicted"  otherwise: it was in an earlier prompt and the GPU pool no longer has it;
    gpu_fa             (swa) tokens up to which the GPU pool holds full-attention blocks from the hit on;
    ram_has            (evicted) 1 if the RAM tier holds the first missing full-attention block, else 0;
    gpu_evict_age_s    (evicted, KVX evict tracker on) seconds since the GPU pool evicted that block, -1 if the
                       tracker does not remember it or it was never cached (an earlier request ended before its prefill);
    ram_evict_age_s    (evicted, RAM tier's tracker on, RAM does not hold it) the same for the RAM pool.
    tier_gpu, tier_ram, tier_both, tier_none   (swa, evicted; 1111) full-attention blocks from the hit to `seen`
                       that only the GPU pool holds, only RAM, both, neither;
    either_run         (swa, evicted; 1111) tokens from the hit covered by blocks one of the tiers holds, without a gap;
    gpu_fa0            (swa, evicted; 1111) 1 if the GPU pool holds full-attention block 0.
    late               (1111) 1 if the record was made after the allocation (no probe matched): the GPU fields may
                       then count the request's own first chunk, as every record before 1111 did;
    hole_at, hole_len, after_hole, hole_fate   (swa, evicted; 1112, only when the run from the hit breaks at a block
                       neither tier holds and some later block up to `seen` is still held): token offset of that first
                       missing full-attention block, missing blocks in a row from there, tokens of the blocks after it
                       a tier still holds (out of reach: the lookup needs the run contiguous), and how the missing
                       block's last copy went: "ram" (the RAM tier evicted it), "gpu" (the GPU pool evicted it with no
                       copy in RAM: not captured, or the RAM copy left earlier), "unknown" (neither tracker remembers);
                       hole_gpu_age_s / hole_ram_age_s: seconds since each tracker saw it evicted, when it remembers;
    gpu_groups, ram_groups   (swa, evicted; 1111) tokens each KV cache group alone hits from token 0, per tier.
                       The full-attention entry counts from token 0; a sliding-window entry is the deepest point
                       where that group has a retained tail (it does not need the blocks before it);
    probe_age_s        (1111) seconds between the classification (first cold lookup) and the admission;
    drift              (1111) 1 if the hits at the admission differ from those the classification saw: gpu_hit /
                       ram_hit are the admission's, every other field is from the first lookup.

dsv41 route C: the scheduler sets ``replay_gids`` to the scratch window groups (route_c.scratch_group_ids); they
are never looked up, and gpu_groups / ram_groups report -1 for them (0 would read as "no tail").  (dsv41 v2: the
RPK bounded-replay fields -- replay, short_hit, reason "gap" -- are gone with RPK.)

Cost: on every first scheduling one dict update per full-attention prompt block (the prefix-cache lookup already
walks the hit blocks the same way); for a qualifying request a binary search (log2 blocks lookups) and, when seen
exceeds the hit, a walk of the GPU map from the hit up to `seen` and, for swa / evicted, of both maps (two lookups
per block) plus one prefix lookup per KV cache group in each tier (the sliding-window groups scan back from the
prompt end: about 20 ms at 300K tokens, 70 ms at 1M, measured 11-10).  Once per request (probe), nothing per step.
Any internal error: counted,
logged once, the diagnostic turns itself off and drops its state; scheduling goes on.
"""
import time

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

logger = init_logger(__name__)

COLD_DIAG_MIN_TOKENS = 16384  # original DSV41_COLD_DIAG_MIN_TOKENS
COLD_DIAG_SHADOW = 1000000  # original DSV41_COLD_DIAG_SHADOW
COLD_DIAG_LOG_S = 60  # original DSV41_COLD_DIAG_LOG_S

# measured on CPython 3.11: 32-byte sha256 key (73 B with allocator overhead) + dict slot (42-56 B)
_BYTES_PER_ENTRY = 125


class ColdDiag:
    REASONS = ("new", "evicted", "swa", "inflight")
    replay_gids = ()  # dsv41 route C: the scratch window groups (set by the scheduler): -1 in gpu_groups / ram_groups
    FATES = ("gpu", "ram", "unknown")  # dsv41 1112: how a hole's first missing block lost its last copy

    def __init__(self, min_tokens, cap, period, fa_gid, fa_block, hash_block, gpu_pool, ram_pool, requests):
        self.min_tokens = int(min_tokens)
        self.cap = int(cap)
        self.half = max(1, self.cap // 2)
        self.period = float(period)
        self.fa_gid = int(fa_gid)
        self.fa_block = int(fa_block)
        self.ratio = self.fa_block // int(hash_block)
        self.gpu_pool = gpu_pool
        self.ram_pool = ram_pool
        self.requests = requests
        self.gpu_coord = None  # dsv41 1111: the scheduler sets the two coordinators after setup
        self.ram_coord = None
        self.cur: dict = {}
        self.old: dict = {}
        self.meta: dict = {}  # sequence number -> (time, prompt length, request id)
        self.seq = 0
        self.cur_first = 1  # first sequence number written into `cur`
        self.on = True
        self.errors = 0
        self.admitted = 0
        self.records = 0
        self.rotations = 0
        self.lines = 0
        self.next = time.monotonic() + self.period
        self.count = {r: 0 for r in self.REASONS}
        self.uncached = {r: 0 for r in self.REASONS}
        self.lost = {r: 0 for r in self.REASONS}  # seen - hit, the part an earlier prompt had
        self.holes = {f: [0, 0] for f in self.FATES}  # dsv41 1112: records with a hole, after_hole tokens, per fate
        for pool in (gpu_pool, ram_pool):
            ev = getattr(pool, "kvx_evict", None)
            if ev is not None:
                ev.stamp = True  # the KVX tracker remembers when it saw each eviction

    # ---- entry point (the scheduler's only call) -------------------------------------------------------------
    def admit(self, request, local: int, external: int) -> None:
        if not self.on:
            return
        try:
            if "dsv41_cold_admitted" in request.__dict__:
                return
            request.__dict__["dsv41_cold_admitted"] = True
            self._admit(request, int(local), int(external), time.monotonic())
        except Exception:
            self._fail()

    def probe(self, request, local: int, external: int) -> None:
        """dsv41 1111: called after the two lookups and BEFORE the allocation.  The allocation hashes the request's
        own new blocks into the GPU map (allocate_slots -> cache_blocks), so a record made after it sees the first
        chunk as "still cached".  The record is made here and kept on the request; admit() takes it.  A request is
        classified once, at the first lookup that finds it cold: a request that does not fit is looked up again at
        every build, and a classification of a long prompt costs tens of ms on the scheduler thread.  If the hits
        moved by the admission, the record keeps what the first lookup saw and says so (drift, probe_age_s)."""
        if not self.on:
            return
        try:
            d = request.__dict__
            if "dsv41_cold_admitted" in d:
                return
            old = d.get("dsv41_cold_probe")
            if old is not None and (old[0] is not None or (old[2] == local and old[3] == external)):
                return
            local, external = int(local), int(external)
            rec, now = None, time.monotonic()
            if self._cold(request, local + external):
                rec = self.classify(request, self._fa_hashes(request), local, external, now)
            d["dsv41_cold_probe"] = (rec, now, local, external)
        except Exception:
            self._fail()

    def _cold(self, request, hit: int) -> bool:
        # a request that skips reading the prefix cache (prompt_logprobs) is cold on purpose: no record
        # dsv41 next: this base's Request has no skip_reading_prefix_cache; it carries prefix_cache_hit_limit
        # (None = unbounded, 0 = skips the cache, a row = prompt scoring from there) and the lookups obey it
        return (request.num_prompt_tokens - hit >= self.min_tokens
                and not getattr(request, "skip_reading_prefix_cache", False)
                and getattr(request, "prefix_cache_hit_limit", None) is None)

    def _fail(self) -> None:
        self.errors += 1
        self.on = False
        self.cur, self.old, self.meta = {}, {}, {}
        try:
            logger.warning("dsv41 1110 COLDDIAG: disabled after an internal error (records %d)", self.records)
        except Exception:
            pass

    # ---- work ------------------------------------------------------------------------------------------------
    def _fa_hashes(self, request):
        r = self.ratio
        n = min(len(request.block_hashes) // r, request.num_prompt_tokens // self.fa_block)
        raw = request.block_hashes
        return raw[:n] if r == 1 else raw[r - 1:n * r:r]

    def _admit(self, request, local: int, external: int, now: float) -> None:
        self.admitted += 1
        plen = request.num_prompt_tokens
        fa = self._fa_hashes(request)
        probe = request.__dict__.pop("dsv41_cold_probe", None)
        if self._cold(request, local + external):
            if probe is not None and probe[0] is not None:
                rec = probe[0]
                rec["probe_age_s"] = round(now - probe[1], 3)
                if rec["gpu_hit"] != local or rec["ram_hit"] != external:  # the hits moved while it waited
                    rec["gpu_hit"], rec["ram_hit"], rec["drift"] = local, external, 1
            else:  # no record from before the allocation: this one may count the request's own new blocks
                rec = self.classify(request, fa, local, external, now)
                rec["late"] = 1
            request.__dict__["dsv41_cold"] = rec
            self.records += 1
            reason = rec["reason"]
            self.count[reason] += 1
            self.uncached[reason] += plen - (local + external)
            self.lost[reason] += max(0, rec["seen"] - (local + external))
            if "hole_fate" in rec:  # dsv41 1112
                self.holes[rec["hole_fate"]][0] += 1
                self.holes[rec["hole_fate"]][1] += rec["after_hole"]
        self.remember(fa, (now, plen, request.request_id))
        if now >= self.next:
            self.next = now + self.period
            self.log_line()

    def lookup(self, h):
        v = self.cur.get(h)
        return v if v is not None else self.old.get(h)

    def deepest(self, fa) -> int:
        """Number of leading blocks of `fa` an earlier prompt had (binary search; the hashes chain)."""
        lo, hi = 0, len(fa)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.lookup(fa[mid - 1]) is not None:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def remember(self, fa, value) -> None:
        if len(self.cur) >= self.half:
            old_first, self.cur_first = self.cur_first, self.seq + 1
            self.old, self.cur = self.cur, {}
            self.rotations += 1
            for k in [k for k in self.meta if k < old_first]:  # the dropped generation's requests
                del self.meta[k]
        self.seq += 1
        self.meta[self.seq] = value
        self.cur.update(dict.fromkeys(fa, self.seq))

    def _key(self, h):
        return make_block_hash_with_group_id(h, self.fa_gid)

    def classify(self, request, fa, local: int, external: int, now: float) -> dict:
        hit = local + external
        s = self.deepest(fa)
        seen = s * self.fa_block
        rec = {"gpu_hit": local, "ram_hit": external, "seen": seen}
        if s:
            t, prev_len, prev_rid = self.meta[self.lookup(fa[s - 1])]
            rec["prev_len"] = prev_len
            rec["prev_gap_s"] = round(now - t, 3)
        else:
            prev_rid = None
        if seen <= hit + self.fa_block:
            rec["reason"] = "new"
            return rec
        m = hit // self.fa_block  # first full-attention block the hit does not cover
        gpu_map = self.gpu_pool.cached_block_hash_to_block
        k = m
        while k < s and gpu_map.get_one_block(self._key(fa[k])) is not None:
            k += 1
        if k * self.fa_block > hit + self.fa_block:
            rec["reason"] = "swa"
            rec["gpu_fa"] = k * self.fa_block
            self._tiers(rec, fa, m, s)
            self._groups(rec, request)
            return rec
        prev = self.requests.get(prev_rid) if prev_rid is not None else None
        if prev is not None and prev is not request and not prev.is_finished():
            rec["reason"] = "inflight"
            return rec
        rec["reason"] = "evicted"
        key = self._key(fa[m])
        ram_has = self.ram_pool is not None and self.ram_pool.cached_block_hash_to_block.get_one_block(key) is not None
        rec["ram_has"] = int(ram_has)
        age = self._evict_age(self.gpu_pool, key, now)
        if age is not None:
            rec["gpu_evict_age_s"] = age
        if self.ram_pool is not None and not ram_has:
            age = self._evict_age(self.ram_pool, key, now)
            if age is not None:
                rec["ram_evict_age_s"] = age
        self._tiers(rec, fa, m, s)
        self._groups(rec, request)
        return rec

    def _groups(self, rec: dict, request) -> None:
        """dsv41 1111: gpu_groups / ram_groups, how deep each KV cache group alone hits from token 0 in each tier
        (the prefix-cache lookup per group, nothing pinned or touched).  A full-attention group far deeper than the
        sliding-window groups = the blocks are there and no retained window tail is."""
        for name, coord in (("gpu_groups", self.gpu_coord), ("ram_groups", self.ram_coord)):
            find = getattr(coord, "find_longest_cache_hit_per_group", None)
            if find is not None:
                rec[name] = list(find(request.block_hashes, request.num_tokens - 1)[1])
                for g in self.replay_gids:  # dsv41 route C: a scratch window group is not looked up at all
                    rec[name][g] = -1

    def _tiers(self, rec: dict, fa, m: int, s: int) -> None:
        """dsv41 1111: where the full-attention blocks an earlier prompt had (from the hit to `seen`) are now.
        tier_gpu / tier_ram / tier_both / tier_none: blocks only in the GPU pool, only in RAM, in both, in neither;
        either_run: tokens from the hit covered by a run of blocks each of which one tier holds (what a lookup over
        both tiers could reach, before the sliding-window tail); gpu_fa0: 1 if the GPU pool holds block 0."""
        gpu_map = self.gpu_pool.cached_block_hash_to_block
        ram_map = self.ram_pool.cached_block_hash_to_block if self.ram_pool is not None else None
        n = [0, 0, 0, 0]  # neither, gpu, ram, both
        run, in_run = 0, True
        hole, hole_len, after = -1, 0, 0  # dsv41 1112: the block where the run breaks, its gap, what is held past it
        for i in range(m, s):
            key = self._key(fa[i])
            c = int(gpu_map.get_one_block(key) is not None)
            if ram_map is not None and ram_map.get_one_block(key) is not None:
                c += 2
            n[c] += 1
            if in_run:
                if c:
                    run += 1
                else:
                    in_run = False
                    hole = i
            if hole >= 0 and i >= hole:
                if c:
                    after += 1
                elif not after:
                    hole_len += 1
        rec["tier_none"], rec["tier_gpu"], rec["tier_ram"], rec["tier_both"] = n
        rec["either_run"] = run * self.fa_block
        if after:  # dsv41 1112: blocks a tier still holds sit behind a gap: a few lost blocks cost all of them
            rec["hole_at"] = hole * self.fa_block
            rec["hole_len"] = hole_len
            rec["after_hole"] = after * self.fa_block
            self._fate(rec, self._key(fa[hole]), time.monotonic())
        rec["gpu_fa0"] = int(bool(fa) and gpu_map.get_one_block(self._key(fa[0])) is not None)

    def _fate(self, rec: dict, key, now: float) -> None:
        """dsv41 1112: how the hole's first block lost its last copy, from the two eviction trackers (the later
        eviction wins: a RAM eviction followed by a GPU eviction without a new capture is a GPU drop)."""
        tg, tr = (self._evict_time(p, key) for p in (self.gpu_pool, self.ram_pool))
        if tr is not None and (tg is None or tr >= tg):
            rec["hole_fate"] = "ram"
        elif tg is not None:
            rec["hole_fate"] = "gpu"
        else:
            rec["hole_fate"] = "unknown"
        if tg is not None:
            rec["hole_gpu_age_s"] = round(now - tg, 3)
        if tr is not None:
            rec["hole_ram_age_s"] = round(now - tr, 3)

    @staticmethod
    def _evict_time(pool, key):
        ev = getattr(pool, "kvx_evict", None) if pool is not None else None
        t = ev.track.get(key) if ev is not None else None
        return t if isinstance(t, float) else None

    @staticmethod
    def _evict_age(pool, key, now: float):
        ev = getattr(pool, "kvx_evict", None)
        if ev is None:
            return None
        t = ev.track.get(key)
        return round(now - t, 3) if isinstance(t, float) else -1.0

    # ---- the line --------------------------------------------------------------------------------------------
    def log_line(self) -> None:
        self.lines += 1
        logger.info(
            "dsv41 1110 COLDDIAG: records %d (uncached >= %d) %s (count/uncached_tokens/lost_tokens; cumulative) "
            "admitted %d shadow %d+%d/%d rotations %d errors %d",
            self.records,
            self.min_tokens,
            " ".join("%s %d/%d/%d" % (r, self.count[r], self.uncached[r], self.lost[r]) for r in self.REASONS),
            self.admitted,
            len(self.cur),
            len(self.old),
            self.cap,
            self.rotations,
            self.errors,
        )
        logger.info(  # dsv41 1112: records whose run from the hit breaks at a lost block with held blocks behind it
            "dsv41 1112 COLDDIAG holes: %s (records/after_hole_tokens by how the first missing block went; cumulative)",
            " ".join("%s %d/%d" % (f, self.holes[f][0], self.holes[f][1]) for f in self.FATES),
        )


def setup(kv_cache_config, gpu_pool, ram_pool, hash_block_size: int, dcp_world_size: int, enable_caching: bool,
             requests):
    """Set up COLDDIAG, or return None and log why the cache layout does not support it."""
    try:
        if not enable_caching:
            raise ValueError("prefix caching is off")
        min_tokens = COLD_DIAG_MIN_TOKENS
        cap = COLD_DIAG_SHADOW
        period = COLD_DIAG_LOG_S
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        best = None
        for gid, g in enumerate(kv_cache_config.kv_cache_groups):
            if isinstance(g.kv_cache_spec, FullAttentionSpec):
                bs = g.kv_cache_spec.block_size * dcp_world_size
                if best is None or bs > best[1]:
                    best = (gid, bs)
        if best is None:
            raise ValueError("no full-attention KV cache group")
        if best[1] % hash_block_size:
            raise ValueError("full-attention block %d is not a multiple of the hash block %d" % (best[1],
                                                                                                 hash_block_size))
        diag = ColdDiag(min_tokens, cap, period, best[0], best[1], hash_block_size, gpu_pool, ram_pool, requests)
        logger.info(
            "dsv41 1110 COLDDIAG on: records for uncached >= %d tokens; shadow bound %d full-attention hashes "
            "(two generations of %d; about %d MB at %d B per entry); group %d block %d (hash block %d); "
            "line every %d s; GPU evict ages %s, RAM tier %s",
            min_tokens, cap, diag.half, cap * _BYTES_PER_ENTRY // 2**20, _BYTES_PER_ENTRY, best[0], best[1],
            hash_block_size, period,
            "on" if getattr(gpu_pool, "kvx_evict", None) is not None else "off (DSV41_KVX_EVICT_S=0)",
            "off" if ram_pool is None else (
                "on, its evict ages %s" % ("on" if getattr(ram_pool, "kvx_evict", None) is not None else "off")),
        )
        return diag
    except Exception as e:
        logger.error("dsv41 1110 COLDDIAG: off, setup refused (%s: %s)", type(e).__name__, e)
        return None
