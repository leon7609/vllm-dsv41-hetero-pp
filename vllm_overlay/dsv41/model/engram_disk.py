# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 v2 model/engram_disk: the disk-backed Engram table.

``DiskEngramTable`` gathers one table's rows straight from its safetensors shard (dsv41 neon-engram's C pool and
dedup behind it); ``pinned_exact`` pins a host tensor at its exact size; ``hf_engram_prefix`` maps a vLLM prefix to
the checkpoint's key.  ``models/deepseek_v41/common/engram.py`` imports the three under their old names, at the place
the block stood (after its first two kernels, so only the last three kernels' start lines move: the registered
re-keys).  Moved unchanged; the cross-module names lost their underscore.  Import order as engram_staging.py:
``engram_neon`` lives in ``vllm.models.deepseek_v41``, whose ``__init__`` imports the model.
"""

import json
import os
import re
import struct

import torch

from vllm.logger import init_logger
from vllm.models.deepseek_v41.common import engram_neon as _engram_neon  # dsv41 neon-engram

logger = init_logger(__name__)


_ENGRAM_EMBED_KEY_RE = re.compile(r"(layers\.\d+\.engram)\b")


def hf_engram_prefix(prefix: str) -> str:
    """``model.layers.1.engram`` (vLLM prefix) -> ``layers.1.engram`` (checkpoint)."""
    m = _ENGRAM_EMBED_KEY_RE.search(prefix)
    if m is None:
        raise ValueError(f"cannot derive the checkpoint engram key from {prefix!r}")
    return m.group(1)


class DiskEngramTable:
    """Rows of one engram table gathered straight from the safetensors shard.

    ``storage="disk"``: nothing of the ~98 GiB table is ever loaded. A lookup
    takes the batch's hash ids to the host, deduplicates them, reads each
    unique row (256 e4m3 bytes + 8 UE8M0 scale bytes) with ``pread`` from a
    thread pool -- NVMe queue depth is what makes this fast -- into pinned
    staging buffers, copies them to the device and dequantizes there with the
    same Triton kernel the resident tables use (the staged rows are simply a
    tiny table addressed by the inverse-unique index).

    Costs: one device sync per lookup (the ids must reach the host) and NVMe
    random-read latency, both once per step per engram layer. Meant for the
    eager model-state hook that runs before the forward, never inside a
    captured CUDA graph.
    """

    HEADER_PREFIX = 8  # safetensors: u64 header length, then the JSON header

    def __init__(
        self,
        model_path: str,
        hf_prefix: str,
        num_embeddings: int,
        dim: int,
        block_size: int,
        vocab_start: int,
        vocab_end: int,
        num_threads: int,
        device: torch.device,
        staging_rows: int,
    ) -> None:
        if not os.path.isdir(model_path):
            raise ValueError(
                "engram storage='disk' needs a local checkpoint directory "
                f"(got {model_path!r}); download the checkpoint first."
            )
        self.dim = dim
        self.scale_dim = dim // block_size
        self.vocab_start = vocab_start
        self.vocab_end = vocab_end
        self.num_threads = max(1, num_threads)
        self.device = device
        self.weight_key = f"{hf_prefix}.embed.weight"
        self.scale_key = f"{hf_prefix}.embed.scale"
        (self.weight_path, self.weight_base) = self._locate(
            model_path, self.weight_key, (num_embeddings, dim), "F8_E4M3"
        )
        (self.scale_path, self.scale_base) = self._locate(
            model_path, self.scale_key, (num_embeddings, self.scale_dim), "F8_E8M0"
        )
        self._fds: dict[str, int] = {}
        # Pinned host + device staging for at most ``staging_rows`` unique
        # rows per lookup (batch tokens x local hash columns). ~26 MiB each
        # at 4096 x 24 rows.
        self.capacity = max(1, staging_rows)
        # Explicit device: model init runs under a ``torch.device("cuda")``
        # context, under which a bare ``torch.empty`` is not a CPU tensor.
        self.host_vals = torch.empty(
            (self.capacity, dim), dtype=torch.uint8, device="cpu", pin_memory=True
        )
        self.host_scales = torch.empty(
            (self.capacity, self.scale_dim),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=True,
        )
        self.dev_vals = torch.empty((self.capacity, dim), dtype=torch.uint8, device=device)
        self.dev_scales = torch.empty(
            (self.capacity, self.scale_dim), dtype=torch.uint8, device=device
        )
        logger.info(
            "Engram table %s served from disk (%s, %.1f GiB never loaded); "
            "%d reader threads, staging %d rows",
            hf_prefix,
            os.path.basename(self.weight_path),
            num_embeddings * (dim + self.scale_dim) / 1024**3,
            self.num_threads,
            self.capacity,
        )
        # dsv41 neon-engram: persistent C pool + O(1) dedup + sync-free ring; dsv41 v2: always (the numpy gather, the
        # Python / pread-library reader and its thread pool are gone)
        self.neon = _engram_neon.NeonDiskTable(self)

    @staticmethod
    def _locate(
        model_path: str, key: str, shape: tuple[int, int], dtype: str
    ) -> tuple[str, int]:
        index_path = os.path.join(model_path, "model.safetensors.index.json")
        shard = None
        if os.path.exists(index_path):
            with open(index_path) as f:
                shard = json.load(f)["weight_map"].get(key)
        candidates = (
            [os.path.join(model_path, shard)]
            if shard is not None
            else sorted(
                os.path.join(model_path, f)
                for f in os.listdir(model_path)
                if f.endswith(".safetensors")
            )
        )
        for path in candidates:
            with open(path, "rb") as f:
                (header_len,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(header_len))
            meta = header.get(key)
            if meta is None:
                continue
            if tuple(meta["shape"]) != tuple(shape) or meta["dtype"] != dtype:
                raise ValueError(
                    f"{key} in {path} is {meta['dtype']} {meta['shape']}, expected "
                    f"{dtype} {list(shape)}"
                )
            start, end = meta["data_offsets"]
            assert end - start == shape[0] * shape[1], (key, start, end, shape)
            return path, DiskEngramTable.HEADER_PREFIX + header_len + start
        raise ValueError(f"{key} not found in the safetensors shards under {model_path}")

    def _fd(self, path: str) -> int:
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            self._fds[path] = fd
        return fd

    def gather(
        self, indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """indices: [T, local_heads] global hash ids -> (dev_vals, dev_scales,
        inverse ids [T, local_heads] int32 (-1 = not owned), num_unique).  The GPU-hash path (a step the host
        plan could not prove): dsv41 neon-engram's C dedup + pool, one sync per lookup."""
        return self.neon.gather_gpu_ids(indices)  # dsv41 neon-engram (dsv41 v2: the only reader)


def pinned_exact(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """A CPU tensor pinned at its exact size (cudaHostRegister on a plain
    allocation), bypassing the caching host allocator's power-of-two rounding.
    Registered memory is page-locked and UVA-addressable like cudaHostAlloc
    memory (``is_pinned()`` is true, ``get_cuda_view_from_cpu_tensor`` works).
    Never unregistered: the tables live for the whole process."""
    t = torch.empty(shape, dtype=dtype, device="cpu")
    nbytes = t.numel() * t.element_size()
    if nbytes:
        err = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), nbytes, 0)
        if int(err) != 0:
            raise RuntimeError(
                f"cudaHostRegister of {nbytes / 1024**3:.1f} GiB failed with {err}"
            )
        assert t.is_pinned()
    return t
