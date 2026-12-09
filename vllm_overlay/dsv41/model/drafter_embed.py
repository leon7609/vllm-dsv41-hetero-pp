# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 v2 model/drafter_embed: the DSpark drafter's token embedding under pipeline parallelism.

``load_dspark_model`` (``v1/worker/gpu/spec_decode/dspark/utils.py``) calls ``load_embed_from_checkpoint`` at load
time when the target's ``embed_tokens`` is a ``PPMissingLayer`` on the drafter's rank (DeepSeek V4.1's drafter has no
embedding of its own in the checkpoint).  Moved from there unchanged; the function lost its underscore (it is
imported across modules).
"""

import json
import os

import torch
import torch.nn as nn

from vllm.logger import init_logger

logger = init_logger(__name__)


# Checkpoint names the token embedding can appear under, most specific first.
_EMBED_KEYS = (
    "embed.weight",
    "model.embed_tokens.weight",
    "model.embed.weight",
    "embed_tokens.weight",
)


def load_embed_from_checkpoint(embed: nn.Module, model_path: str) -> None:
    """Fill the draft's own token embedding straight from the checkpoint.

    Only needed under PP: the drafter runs on the last rank, but the target's
    ``embed_tokens`` lives on the first, so there is nothing local to alias.
    Reading the one tensor off disk avoids a cross-rank collective at load.
    """
    from safetensors import safe_open

    index_path = os.path.join(model_path, "model.safetensors.index.json")
    key = shard = None
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        for candidate in _EMBED_KEYS:
            if candidate in weight_map:
                key, shard = candidate, os.path.join(model_path, weight_map[candidate])
                break
    if key is None:
        raise RuntimeError(
            f"DSpark+PP: could not find a token-embedding tensor in {index_path}; "
            f"looked for {_EMBED_KEYS}. The draft needs its own copy because the "
            "target's embedding lives on PP rank 0."
        )

    with safe_open(shard, framework="pt") as f:
        weight = f.get_tensor(key)
    with torch.no_grad():
        # VocabParallelEmbedding pads the vocab dimension, so copy into the
        # leading rows rather than assigning the whole tensor.
        embed.weight.data[: weight.shape[0]].copy_(
            weight.to(dtype=embed.weight.dtype, device=embed.weight.device)
        )
    logger.info("DSpark+PP: loaded draft embedding %s from %r", weight.shape, key)
