# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 v2 model/weights_io: the loader's skipped-weight registry and its no-mmap tensor reader.

Modules that source a checkpoint tensor themselves at runtime (DeepSeek V4.1's disk-backed Engram tables) register
its name; ``safetensors_weights_iterator`` (``model_executor/model_loader/weight_utils.py``) skips the registered
names and reads a shard holding one with plain reads instead of mapping it.  Moved unchanged; the cross-module names
lost their underscore.  weight_utils re-exports ``register_skip_weight_names`` (engram.py and the model import it
from there).
"""

import json
import struct
from collections.abc import Generator

import torch


# Tensor names the safetensors iterators must never materialize. Registered
# by modules that source a tensor themselves at runtime (e.g. DeepSeek V4.1
# Engram tables with ``storage="disk"``: two 98 GiB tensors).
SKIP_WEIGHT_NAMES: set[str] = set()


def register_skip_weight_names(names) -> None:
    """Skip these checkpoint tensor names in the safetensors iterators."""
    SKIP_WEIGHT_NAMES.update(names)


def skip_registered_weight(name: str) -> bool:
    return bool(SKIP_WEIGHT_NAMES) and name in SKIP_WEIGHT_NAMES


_SAFETENSORS_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I8": torch.int8,
    "U8": torch.uint8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E8M0": getattr(torch, "float8_e8m0fnu", torch.uint8),
}


def safetensors_header(st_file: str) -> tuple[dict, int]:
    """(header dict, byte offset of the data section) without mapping the file."""
    with open(st_file, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    return header, 8 + header_len


def read_tensors_without_mmap(
    st_file: str, header: dict, data_start: int, names: list[str]
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Read selected tensors with plain reads.

    ``safe_open`` maps the whole file; for a shard that is mostly one huge
    skipped tensor (the 98 GiB DeepSeek V4.1 Engram tables) that mapping is
    refused by the kernel's overcommit heuristic on hosts with less RAM+swap
    than the file, even though none of it would ever be touched.
    """
    with open(st_file, "rb") as f:
        for name in names:
            meta = header[name]
            start, end = meta["data_offsets"]
            f.seek(data_start + start)
            buf = f.read(end - start)
            dtype = _SAFETENSORS_DTYPES[meta["dtype"]]
            tensor = (
                torch.frombuffer(bytearray(buf), dtype=torch.uint8)
                .view(dtype)
                .reshape(meta["shape"])
            )
            yield name, tensor
