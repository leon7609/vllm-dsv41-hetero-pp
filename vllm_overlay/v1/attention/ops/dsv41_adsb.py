"""dsv41 ADSB -- the CMP (sm80) decode attention core's launch configuration chosen by the number of query rows.

dsv41 v2: always on with the built-in ``TABLE`` (the former switch ``DSV41_ATTN_DEC_ROWCFG=1``; the explicit-table
syntax is gone).  Outside the table, the base launch: ``_rocm_sparse_attn_decode_ragged_triton``
(rocm_aiter_mla_sparse.py) runs the split-K partial + reduce pair with BLOCK_H = ``_decode_block_h(64)`` = 16,
NUM_SPLITS from ``_decode_num_splits`` (a wave model tuned on gfx950, 70 SMs on a CMP), BLOCK_K 32, NUM_STAGES 1,
8 warps -- one configuration for every row count.

What the table changes.  On an sm80 device, for a decode micro-batch whose row count falls in a band of the table,
the partial kernel is launched with the band's (BLOCK_H, NUM_SPLITS, num_warps) instead; BLOCK_K and NUM_STAGES stay
32 / 1, the reduce kernel follows NUM_SPLITS as it does today.  Rows outside every band, a device that is not sm80
(the SM120 PRO 6000 keeps FlashInfer anyway), the single-pass fallback, gfx950, and SWA-only layers (no top-k
segment, an unmeasured shape) all keep today's launch.  The choice is a pure function of the launch shape
(``q.shape[0]``, ``q.shape[1]``) and the device: no host synchronisation, no data-dependent branch, so every captured
FULL decode graph bakes exactly one configuration and eager steps of the same shape launch the same kernel.

Evidence: CMP 170HX, 70 SMs, torch 2.13.0+cu130 / triton 3.7.1, rows x (128 SWA + 512 top-k) tokens, graph-replayed
device time of partial + reduce; "agree" = the bench's agreement rule, |cand - ref| <= 2^-7 |ref| + 2^-7 max|ref|
over the row-head:

    rows  production (BH16, splits)  us      8 warps BH32 splits 4        8 warps BH32 splits 2
      6   splits 4                  91.32   58.60  1.558x  bitwise      107.16  0.852x  (slower)
     12   splits 4                 138.97  113.94  1.220x  bitwise      107.68  1.291x  agree
     24   splits 2                 282.53  191.71  1.474x  agree        230.28  1.227x  bitwise
     48   splits 1                 600.55  403.12  1.490x  agree        374.51  1.604x  agree

Table (``TABLE``): a band takes the configuration that measured faster than production at BOTH of its measured end
points, so the unmeasured rows inside a band sit between two measured wins (an extrapolation the kernel benchmark gate
``docs/ARCHITECTURE.md`` re-measures at the captured shapes):
    6..24 rows  -> BLOCK_H 32, NUM_SPLITS 4, 8 warps   (1.558x / 1.220x / 1.474x at 6 / 12 / 24; bitwise at 6 and 12)
   25..48 rows  -> BLOCK_H 32, NUM_SPLITS 2, 8 warps   (1.227x at 24 (bitwise), 1.604x at 48)
   < 6, > 48    -> production (no measurement)
At 12 rows splits 2 measured 6 us faster than splits 4 (1.291x vs 1.220x, inside the run-to-run spread the report
quotes as 1.22-1.29x); the table keeps splits 4 there for the bitwise output and one configuration across the band
the 1- and 2-request micro-batches share.  Coincidence worth knowing: ``_decode_num_splits`` with heads_blocks 2
(BLOCK_H 32) at 70 SMs would also pick 4 / 4 / 4 / 2 at 6 / 12 / 24 / 48 -- but 1 / 5 / 5 at 30 / 36 / 42, which
nobody measured, so the table is explicit.  [E] -33 us per CMP layer at the 1-2 request micro-batches, about
-0.9 ms per decode step over the 28 CMP layers.

BH 64 and 4-warp variants were operator knobs of the former explicit-table syntax, not candidates: adsb2 measured
them at 0.25-0.71x of production at 6 rows (BH 64: 0.247 / 0.384x; 4 warps: 0.30-0.71x).
Boot line (one per worker process on the first decode launch of each device; the window greps it on ranks 1-4):
    dsv41 ADSB: decode row-config ON rank=<r> <device> sm80 table=<bands>
    dsv41 ADSB: decode row-config ON but inactive rank=<r> <device> sm<xy> (sm80 only)
"""
from collections import namedtuple

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MARK = "dsv41 1103 ADSB"

RowCfg = namedtuple("RowCfg", "lo hi block_h num_splits num_warps")

# v2 adsb2 (module docstring): the winners at 6 / 12 / 24 and at 48 rows, each band bracketed by measured wins.
TABLE = (
    RowCfg(6, 24, 32, 4, 8),
    RowCfg(25, 48, 32, 2, 8),
)


def lookup(rows, table):
    """The band holding ``rows`` (inclusive ends) or None: a pure function of the row count."""
    for cfg in table:
        if cfg.lo <= rows <= cfg.hi:
            return cfg
    return None


def _rank():
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank()
    except Exception:  # noqa: BLE001
        pass
    return -1


class Adsb:
    """The process state: the row table and one device check + boot line per device."""

    def __init__(self, table):
        self.table = table
        self.devices = {}          # device index -> bool (sm80), filled on first use; the boot line goes with it

    def active(self, device):
        """True on an sm80 device; the capability is read once per device index, the boot line logged with it."""
        idx = device.index if device.index is not None else torch.cuda.current_device()
        ok = self.devices.get(idx)
        if ok is None:
            major, minor = torch.cuda.get_device_capability(idx)
            ok = major == 8 and minor == 0
            self.devices[idx] = ok
            name = torch.cuda.get_device_name(idx)
            if ok:
                logger.info("%s: decode row-config ON rank=%d %s sm%d%d table=%s", MARK, _rank(), name, major, minor,
                            ",".join("%d-%d:h%ds%dw%d" % c for c in self.table))
            else:
                logger.info("%s: decode row-config ON but inactive rank=%d %s sm%d%d (sm80 only)", MARK, _rank(),
                            name, major, minor)
        return ok

    def choose(self, num_queries, num_heads, device):
        """The RowCfg for this launch shape, or None for today's launch.  Shape- and device-determined only."""
        if not self.active(device):
            return None
        cfg = lookup(num_queries, self.table)
        if cfg is None or cfg.block_h > (1 << max(0, int(num_heads) - 1).bit_length()):
            return None            # a head tile wider than the rank's heads was never measured
        return cfg


ADSB = Adsb(TABLE)  # dsv41 v2: the built-in table (was DSV41_ATTN_DEC_ROWCFG=1)
