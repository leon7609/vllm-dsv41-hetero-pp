# SPDX-License-Identifier: Apache-2.0
"""dsv41 G12B: the indexer's prefill top-k through a block-max prefilter (always on; was DSV41_IDX_TOPK_BLOCKS=1).

Today (engine 10e268c) every SM80 / SM12x prefill row block ends in ``_top_k_per_row_prefill_torch``
(sparse_attn_indexer.py), i.e. ``torch.topk`` over the whole ``[rows, N]`` fp32 logits block -- N = the
packed context in compressed positions (L20: the context; L14 / L2 / L8: half of it), rows = 64
(DSV4_LOGITS_ROW_CHUNK), 32 launches per 2048-token chunk.  torch's multi-block radix select reads the
block 5 times (4 digit passes of 8 bits + the gather: aten/native/cuda/TensorTopK.cu, mbtopk), 1.28 GB
per launch at N = 1M, [E] 1.0-1.3 ms on a CMP 170HX and 32-41 ms per chunk on PP2.

Here the row top-k runs on a compact matrix instead:
  1. block scores: the max of every ``block_size`` consecutive columns of the row.  At L20 these scores
     and their top-2048 blocks already exist: they are the V4.1 candidate set the layer publishes
     (``_select_candidate_blocks`` with the production ``_block_scores_kernel`` runs right before the
     top-k), so the candidate ids are reused and nothing is re-read.  Elsewhere (L14 on PP1, L2 / L8 on
     PP0) ``_block_keys_kernel`` below runs here: one read of the block instead of five, the max taken
     over the sortable-int keys (torch's order, see below), then a top-M over N / block_size scores.
  2. the top-M blocks' columns are gathered in ascending column order into ``[rows, M x block_size]``
     (16K columns at M = 2048, 8K at the own M = 1024), invalid columns (-1 blocks, columns >= ke) set
     to -inf, and ``torch.topk`` selects the row's ``topk_tokens`` columns there.
  3. the selected columns map back to positions relative to ks and are emitted exactly as the fallback
     does: ascending position order, non-finite scores and missing candidates as -1 pads at the tail.

Exactness (the selected set equals the full-row torch.topk's, ties included).  Let t be the row's k-th
value in torch's order (sortable-int order: -0.0 < +0.0, every NaN above +inf; ties at t resolved
first-seen = lowest column, TensorTopK.cu gatherTopK "we have to choose the first seen set").  Every
selected column has value >= t, so its block's max is >= t.  Blocks with max > t contain a column > t
each, so there are at most c_gt < k of them; they all rank above every block with max == t and are
selected whenever M - 1 >= k (the pinned newest block may take one slot).  The needed columns == t are
the r = k - c_gt lowest ones; a block with max == t and a lower block index than one of their blocks
holds a column == t of lower index, so fewer than r such blocks exist and the needed blocks are among
the first r blocks with max == t by block index -- exactly the ones the block top-M's first-seen tie rule
takes, since the slots left are M - 1 - (blocks with max > t) >= k - c_gt = r.  Columns in no selected
block are therefore < t or ties torch would not have taken; the compact matrix keeps the surviving
columns in ascending column order, so the compact torch.topk's first-seen rule picks the same columns
as the full row's.  Rows with fewer than k finite columns: every block with a finite column has max >
-inf and is selected (there are < k of them), the rest pads -- as today.  The emitted order is a
position sort in both paths.  Both arguments need the top-k primitive's tie rule to be a positional
rule applied consistently (torch CUDA: first-seen); the GPU kernel benchmark (kernel microbenchmark) checks
that on adversarial ties against today's path and against the explicit stable-sort reference below.

Block-max order assumption.  The argument needs the block score to be the maximum in torch's order,
and torch's order separates -0.0 from +0.0 (and puts NaN on top).  The own-mode kernel here reduces
sortable-int keys, so it is order-faithful by construction (-0.0 < +0.0, NaN = INT_MAX).  L20's
candidates come from the production ``_block_scores_kernel``, a float ``tl.maximum`` whose result for
a block holding both -0.0 and +0.0 is whichever zero the hardware max returns; were it -0.0 for a
mixed block while a later pure-+0.0 block scored +0.0 and t were +0.0, the mixed block's +0.0 columns
(the needed ties) could lose their slot.  Reachability: an indexer logit is sum_h w_h * relu(s_h)
(mqa_logits_triton.py, the ReLU then the per-row weights), so a zero logit of a row is zero for every
head and its sign is the sign of sum_h w_h * (+0.0) = the sign that the row's weights fix -- every zero
of a row carries one sign, no row mixes -0.0 and +0.0, and the case does not arise in practice.

Known divergence: L20's candidate store (``_store_candidates_kernel``) drops NaN-scored blocks; today's
full-row torch.topk selects NaN columns and pads them.  With NaN logits the candidate-reuse mode selects
finite columns in their place.  NaN logits are a broken forward either way; the own-blocks mode keeps
NaN blocks and is exact there too.

Cost [E] per 64-row launch at N = 1M (L20 candidate reuse): sort of 64 x 2048 ids, a 4 MiB gather
(each 8-column block is one 32 B sector), a top-k over 4 MiB (x5 reads = 20 MiB), ~30 small launches:
~0.1-0.15 ms against 1.0-1.3 ms today; own-blocks mode adds one read of the block and a top-M over
N / 8 keys (~1.6 reads instead of 5).  Below DSV41_IDX_TOPK_BLOCKS_MIN_WIDTH (131072 columns in production)
the launch overhead of the extra small ops is of the order of the saving and the legacy path stays.

Own-mode scores buffer: a grow-only int32 buffer per device (rows x nblocks, at most 64 x 1M / 8 x 4 B
= 32 MiB), separate from the KVX scratch ``_sc.scores``: that fp32 scratch exists only on the rank that
owns L20 (dsv41_kvx.py), is sized for the production kernel's float scores and is in use by
``_select_candidate_blocks`` on the very launch where the candidates are reused; own mode runs on the
other ranks (PP0 / PP1), never on L20's consumers (they did with VLLM_DSV41_CAND_LOGITS=0).  One fixed block
per rank, allocated on first use (the profile run), so the caching allocator sees nothing that scales.

dsv41 v2: always on (the former switch DSV41_IDX_TOPK_BLOCKS=1); one process = one PP rank.
  DSV41_IDX_TOPK_BLOCKS_MIN_WIDTH   a fixed threshold: the smallest logits
                                    width (columns) that takes this path, 131072 in production
  OWN_BLOCKS = 1024                 blocks kept when the layer publishes no candidates (clamped to
                                    >= topk_tokens + 1, the exactness condition); was DSV41_IDX_TOPK_BLOCKS_M,
                                    never set in production
"""

import torch

# dsv41 v2: the width threshold is fixed; keep the kernel lines below.

OWN_BLOCKS = 1024  # dsv41 v2: was DSV41_IDX_TOPK_BLOCKS_M (unset in production)
OWN_BLOCK_SIZE = 8  # = V4.1's candidate_block_size; one fp32 block is one 32 B sector

PAD_SENTINEL = torch.iinfo(torch.int32).max
KEY_MAX = torch.iinfo(torch.int32).max  # every NaN, and the pinned newest block
# sortable key of -inf (0xff800000 ^ 0x7fffffff): an empty block's score, below every finite key
KEY_NEG_INF = -2139095041
_NEG_INF = float("-inf")
_SCORES: dict[torch.device, torch.Tensor] = {}
_ARANGE: dict[tuple[torch.device, int], torch.Tensor] = {}


def sortable_int(x: torch.Tensor) -> torch.Tensor:
    """fp32 -> int32 whose signed order is torch.topk's order on floats (TensorTopK.cu TopKTypeConfig
    <float>: -0.0 < +0.0, and every NaN (either sign) maps to the top: 0xffffffff there, KEY_MAX here)."""
    i = x.contiguous().view(torch.int32)
    key = i ^ ((i >> 31) & 0x7FFFFFFF)
    return torch.where(x != x, key.new_full((), KEY_MAX), key)


def topk_first_seen(values: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The top-k primitive: the k largest of each row, ties resolved by the lowest column.

    CUDA: ``torch.topk`` (radix select; its gather writes the columns > k-th value, then the columns
    == k-th value in column order until k -- the first-seen set).  Elsewhere (CPU tests) the explicit
    stable sort on the sortable ints, which is that rule by construction.  Values may be fp32 logits or
    int32 keys.  Returned in the selection's own order (callers sort by position anyway).
    """
    if values.is_cuda:
        return torch.topk(values, k, dim=-1, sorted=False)
    keys = values if values.dtype == torch.int32 else sortable_int(values)
    order = torch.sort(keys, dim=-1, descending=True, stable=True).indices[:, :k]
    return values.gather(1, order), order


def block_scores_torch(
    logits: torch.Tensor, ks: torch.Tensor, ke: torch.Tensor, block_size: int
) -> torch.Tensor:
    """``_block_keys_kernel`` in torch: block b of row i spans columns [ks_i + b x bs, +bs) below ke_i
    and the width; its score is the max sortable-int key (-0.0 < +0.0, NaN = KEY_MAX), KEY_NEG_INF
    when empty; the newest block ((ke - ks - 1) // bs when ke > ks) is pinned to KEY_MAX.
    nblocks = ceil(width / bs) as in the production kernel."""
    rows, width = logits.shape
    nblocks = -(-width // block_size)
    ks64 = ks.to(torch.long)[:, None]
    ke64 = ke.to(torch.long)[:, None]
    cols = ks64 + torch.arange(nblocks * block_size, device=logits.device)[None, :]
    valid = (cols < ke64) & (cols < width)
    keys = sortable_int(logits).gather(1, torch.where(valid, cols, 0))
    keys = keys.masked_fill(~valid, KEY_NEG_INF)
    scores = keys.view(rows, nblocks, block_size).amax(dim=-1)
    newest = (ke64 - ks64 - 1) // block_size
    pin = (ke64 > ks64) & (torch.arange(nblocks, device=logits.device)[None, :] == newest)
    return scores.masked_fill(pin, KEY_MAX)


def _scores_buffer(device: torch.device, numel: int) -> torch.Tensor:
    """Grow-only per-device int32 scratch for the own-mode block keys (see the module docstring)."""
    buf = _SCORES.get(device)
    if buf is None or buf.numel() < numel:
        buf = torch.empty((numel,), dtype=torch.int32, device=device)
        _SCORES[device] = buf
    return buf[:numel]


_KERNEL = None  # the Triton kernel, built once on first CUDA use (the CPU tests never import Triton)


def _block_keys_kernel_jit():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    from vllm.triton_utils import tl, triton

    @triton.jit(do_not_specialize=["width", "nblocks"])
    def _block_keys_kernel(
        logits,
        starts,
        ends,
        scores,
        stride_row,
        stride_col,
        width,
        nblocks,
        BLOCK_SIZE: tl.constexpr,
        TILE: tl.constexpr,
    ):
        # The production _block_scores_kernel (candidate_blocks.py) with the max over sortable-int
        # keys instead of float values: -0.0 < +0.0, NaN -> KEY_MAX, empty block -> key(-inf),
        # newest block pinned to KEY_MAX.  Loads outside [start, end) / width read -inf.
        row = tl.program_id(0).to(tl.int64)
        blocks = tl.program_id(1) * TILE + tl.arange(0, TILE)
        start = tl.load(starts + row)
        end = tl.load(ends + row)
        offsets = tl.arange(0, BLOCK_SIZE)
        cols = start + blocks[:, None] * BLOCK_SIZE + offsets[None, :]
        mask = (blocks[:, None] < nblocks) & (cols < end) & (cols < width)
        x = tl.load(logits + row * stride_row + cols * stride_col, mask, other=-float("inf"))
        i = x.to(tl.int32, bitcast=True)
        key = i ^ ((i >> 31) & 0x7FFFFFFF)
        key = tl.where(x != x, 2147483647, key)
        reduced = tl.max(key, 1)
        reduced = tl.where(
            (end > start) & (blocks == (end - start - 1) // BLOCK_SIZE), 2147483647, reduced
        )
        tl.store(scores + row * nblocks + blocks, reduced, blocks < nblocks)

    _KERNEL = _block_keys_kernel
    return _KERNEL


def _launch_block_keys(logits, ks, ke, scores, width, nblocks, block_size) -> None:
    kernel = _block_keys_kernel_jit()
    rows = logits.shape[0]
    kernel[(rows, -(-nblocks // 128))](
        logits, ks, ke, scores, logits.stride(0), logits.stride(1), width, nblocks, block_size, 128,
    )


def block_scores(
    logits: torch.Tensor, ks: torch.Tensor, ke: torch.Tensor, block_size: int
) -> torch.Tensor:
    """Own-mode block keys on the device: the Triton kernel on CUDA, the torch mirror elsewhere."""
    rows, width = logits.shape
    nblocks = -(-width // block_size)
    if not logits.is_cuda:
        return block_scores_torch(logits, ks, ke, block_size)
    assert block_size & (block_size - 1) == 0, block_size
    scores = _scores_buffer(logits.device, rows * nblocks).view(rows, nblocks)
    _launch_block_keys(logits, ks.contiguous(), ke.contiguous(), scores, width, nblocks, block_size)
    return scores


def select_blocks(scores: torch.Tensor, m: int) -> torch.Tensor:
    """Top-m blocks per row by key (first-seen ties), -1 where the block is empty (key of -inf, no
    finite column; NaN-scored blocks are kept).  int32 [rows, min(m, nblocks)], in the selection's
    own order."""
    m = min(m, scores.shape[1])
    values, idx = topk_first_seen(scores, m)
    return torch.where(values == KEY_NEG_INF, idx.new_full((), -1), idx).to(torch.int32)


def own_blocks_m(topk_tokens: int, nblocks: int, m: int = OWN_BLOCKS) -> int:
    """Blocks to keep without published candidates: the switch's M, at least topk_tokens + 1 (the
    exactness condition with the pinned block), never more than there are."""
    return min(nblocks, max(m, topk_tokens + 1))


def topk_from_blocks(
    logits: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    blocks: torch.Tensor,
    block_size: int,
    topk_indices: torch.Tensor,
    topk_tokens: int,
) -> None:
    """Row top-k over the columns of ``blocks`` (int32 [rows, M] local block ids, -1 pads), emitted
    like ``_top_k_per_row_prefill_torch``: positions relative to ks, ascending, -1 pads at the tail."""
    rows, width = logits.shape
    m = blocks.shape[1]
    assert topk_tokens <= m * block_size, (topk_tokens, m, block_size)
    device = logits.device
    key = (device, block_size)
    offs = _ARANGE.get(key)
    if offs is None:
        offs = torch.arange(block_size, device=device)
        _ARANGE[key] = offs
    # ascending block id => ascending column: the compact column order is the row's column order,
    # which is what makes the compact top-k's first-seen tie rule the full row's.  -1 pads sort first
    # and are masked; their columns never matter for the order of finite values.
    bl = torch.sort(blocks.to(torch.long), dim=-1).values
    ks64 = ks.to(torch.long)[:, None]
    cols = (ks64 + bl * block_size)[:, :, None] + offs[None, None, :]
    valid = (bl >= 0)[:, :, None] & (cols < ke.to(torch.long)[:, None, None]) & (cols < width)
    cols = cols.view(rows, m * block_size)
    valid = valid.view(rows, m * block_size)
    vals = logits.gather(1, torch.where(valid, cols, 0)).masked_fill_(~valid, _NEG_INF)
    top_values, top_cols = topk_first_seen(vals, topk_tokens)
    relative = (cols.gather(1, top_cols) - ks64).to(torch.int32)
    relative = torch.where(
        top_values.isfinite(), relative, relative.new_full((), PAD_SENTINEL)
    )
    relative = torch.sort(relative, dim=-1).values
    relative = torch.where(
        relative == PAD_SENTINEL, relative.new_full((), -1), relative
    )
    topk_indices[:, :topk_tokens] = relative
    if topk_tokens < topk_indices.shape[1]:
        topk_indices[:, topk_tokens:] = -1


_MIN_WIDTH = 131072  # original DSV41_IDX_TOPK_BLOCKS_MIN_WIDTH


def applies(width: int, topk_tokens: int) -> bool:
    """Whether a logits block of ``width`` columns takes this path (wide enough, and the legacy
    ``min(topk_tokens, width)`` clamp not in play)."""
    return width >= _MIN_WIDTH and topk_tokens <= width


def prefill_topk_blocks(
    logits: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    candidates: torch.Tensor | None = None,
    candidate_block_size: int = 0,
) -> bool:
    """The switch's entry from ``_top_k_per_row_prefill_torch``.  Returns False (nothing written) when
    the block does not qualify, so the caller runs the legacy path.

    ``candidates``: the layer's published candidate blocks for these rows (int32 [rows, K], local ids,
    -1 padded; L20 writes them right before the top-k, consumers on the full path were masked to them),
    reused when K >= topk_tokens + 1 or K covers every block; otherwise own blocks of OWN_BLOCK_SIZE.
    """
    rows, width = logits.shape
    if rows == 0 or not applies(width, topk_tokens):
        return False
    if candidates is not None and candidate_block_size > 0:
        nblocks = -(-width // candidate_block_size)
        if candidates.shape[1] >= topk_tokens + 1 or candidates.shape[1] >= nblocks:
            topk_from_blocks(
                logits, cu_seqlen_ks, cu_seqlen_ke, candidates, candidate_block_size,
                topk_indices, topk_tokens,
            )
            return True
    bs = OWN_BLOCK_SIZE
    nblocks = -(-width // bs)
    scores = block_scores(logits, cu_seqlen_ks, cu_seqlen_ke, bs)
    blocks = select_blocks(scores, own_blocks_m(topk_tokens, nblocks))
    topk_from_blocks(logits, cu_seqlen_ks, cu_seqlen_ke, blocks, bs, topk_indices, topk_tokens)
    return True
