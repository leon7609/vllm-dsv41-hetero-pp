# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 v2 model/trim_layer: the decoder layer's part of the decoder-side trim across pipeline ranks (dsv41 RPP;
the v2 design, the controller's decision (c)).

``DeepseekV4DecoderLayer.write_kv`` (nvidia/model.py) writes the KV ``forward`` would for the replay layers' inputs.
On the layer that opens a pipeline rank (``residual is None``: the cut layer on its rank) the input is the previous
rank's collapsed hc stream; ``TrimLayerMixin._dsv41_open_rank_kv`` is that branch's body, moved unchanged.  The
branch condition and its ``return`` stay in ``write_kv``.  Not in trim.py: that module is imported by
decoder_replay_layers.py, and this one needs the tilelang mHC op.
"""

import torch

from vllm.model_executor.kernels.mhc.tilelang import mhc_pre_delayed_tilelang
from vllm.model_executor.layers.fused_moe.moe_output import MoEOutput


class TrimLayerMixin:
    """DeepseekV4DecoderLayer's part: the KV write of a rank's first layer from the hop's collapsed stream."""

    def _dsv41_open_rank_kv(
        self, x: torch.Tensor | MoEOutput, positions: torch.Tensor, pre_mix: torch.Tensor
    ) -> None:
        # dsv41 RPP: this layer opens its pipeline rank, so `x` is the previous rank's collapsed hc
        # stream: forward()'s `residual is None` branch, without Engram.
        assert isinstance(x, torch.Tensor) and x.dim() == 3
        _, _, x, _ = mhc_pre_delayed_tilelang(
            x,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
            pre_mix=pre_mix,
            norm_weight=self.attn_norm.weight,
            norm_eps=self.attn_norm.variance_epsilon,
        )
        self.attn.forward_kv(positions, x)
