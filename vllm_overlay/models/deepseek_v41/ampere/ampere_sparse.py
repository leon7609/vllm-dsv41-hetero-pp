# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 sparse MLA attention for SM8x (Ampere: A100/A800/CMP 170HX).

Same construction as ``deepseek_v4/ampere``: the ROCm Triton sparse-MLA
implementation is reused wholesale. Its kernels, ragged metadata builders and
the bf16 ``rocm_inv_rope_einsum`` o_proj path are plain Triton/torch (the
aiter-only preshuffle GEMMs self-disable off ROCm), and
``vllm.v1.attention.ops.fp8_sm80`` supplies e4m3 encode/decode below SM89
where Triton refuses native fp8 converts.

What differs from the V4 Ampere layer is inherited from the V4.1 ROCm class:
ratio-0/1/2 layer types, KV sharing through ``kv_source_layer_ids`` (the
consumer reads the source layer's compressed cache and metadata), the
two-level candidate-block filtering, and the indexer-K-from-latent store.

The dense projections of the V4.1 checkpoint are MXFP8 (``[32, 32]`` blocks,
UE8M0 scales). On SM8x they run through Marlin W8A16 (upstream
``MarlinMxfp8LinearKernel``, sm_75+). ``wo_a`` is the exception: the einsum
o_proj reads the raw ``[N, K]`` weight, which a Marlin repack would destroy,
so it is dequantized to bf16 once at load instead (``mxfp8_dequant_to_bf16``,
honoured by ``ModelOptLinearMethod.process_weights_after_loading``).
"""

from typing import ClassVar

from vllm.models.deepseek_v41.amd.rocm import (
    DeepseekV41ROCMAiterMLAAttention,
    DeepseekV41ROCMAiterMLASparseBackend,
    DeepseekV41ROCMAiterSparseSWABackend,
    DeepseekV41ROCMAiterSparseSWAMetadataBuilder,
)
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends.mla.sparse_swa import (
    _LAYER_TYPE_C1A,
    _LAYER_TYPE_C2A,
    _LAYER_TYPE_C4A,
    _LAYER_TYPE_C128A,
    _LAYER_TYPE_SWAONLY,
    FlashMLASchedMeta,
)


class DeepseekV41AmpereMLASparseBackend(DeepseekV41ROCMAiterMLASparseBackend):
    @staticmethod
    def get_name() -> str:
        return "TRITON_MLA_SPARSE_DSV41"

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 8


class DeepseekV41AmpereSparseSWAMetadataBuilder(
    DeepseekV41ROCMAiterSparseSWAMetadataBuilder
):
    # Enable in-graph DSpark draft decode metadata refresh on SM80: updates
    # dense and ragged SWA buffers in-place via swa_decode_meta.launch() inside
    # the captured DSpark FULL CUDA graph (eliminating eager _build_uniform_attn_metadata).
    supports_draft_decode_metadata_update = True

    def update_draft_decode_metadata(self, metadata) -> None:
        num_tokens = metadata.num_decode_tokens
        if num_tokens == 0:
            return
        assert metadata.query_start_loc is not None
        assert metadata.seq_lens is not None
        assert metadata.token_to_req_indices is not None
        assert metadata.is_valid_token is not None
        assert metadata.decode_swa_indices is not None
        assert metadata.decode_swa_lens is not None
        assert metadata.replay_start is not None

        from vllm.models.deepseek_v41.amd.ops import swa_decode_meta
        from vllm.v1.attention.ops.metadata import compute_token_to_req_indices

        compute_token_to_req_indices(
            metadata.query_start_loc,
            metadata.token_to_req_indices,
            num_tokens,
            num_tokens,
        )
        noncausal = self.decode_swa_indices_noncausal
        is_noncausal = (
            noncausal is not None
            and metadata.decode_swa_indices.data_ptr() == noncausal.data_ptr()
        )
        swa_decode_meta.launch(
            metadata.slot_mapping,
            metadata.is_valid_token,
            metadata.decode_swa_indices,
            self.decode_swa_lens,
            self.decode_swa_ragged_indices_buffer,
            self.decode_swa_ragged_indptr_buffer,
            metadata.query_start_loc,
            metadata.seq_lens,
            metadata.token_to_req_indices,
            metadata.block_table,
            metadata.replay_start,
            num_tokens,
            self.window_size,
            self.block_size,
            noncausal=is_noncausal,
        )

    def build_tile_scheduler(
        self, num_decode_tokens: int
    ) -> dict[str, FlashMLASchedMeta | None]:
        # The base builder plans FlashMLA tile schedules for every layer type
        # on CUDA; the ragged Triton decode never calls FlashMLA (which is
        # not even compiled for sm_80), so skip the planner entirely.
        return dict.fromkeys(
            (
                _LAYER_TYPE_SWAONLY,
                _LAYER_TYPE_C4A,
                _LAYER_TYPE_C128A,
                _LAYER_TYPE_C1A,
                _LAYER_TYPE_C2A,
            )
        )


class DeepseekV41AmpereSparseSWABackend(DeepseekV41ROCMAiterSparseSWABackend):
    @staticmethod
    def get_builder_cls() -> type["DeepseekV41AmpereSparseSWAMetadataBuilder"]:
        return DeepseekV41AmpereSparseSWAMetadataBuilder


class DeepseekV41AmpereMLAAttention(DeepseekV41ROCMAiterMLAAttention):
    """SM8x DeepSeek V4.1 attention: ROCm Triton path on CUDA Ampere."""

    backend_cls = DeepseekV41AmpereMLASparseBackend
    swa_backend_cls = DeepseekV41AmpereSparseSWABackend
    # PP boundaries may split an index-sharing group (see pp_share.py).
    _index_source_may_be_remote = True
    # The inherited prefill path keeps a bf16 gather workspace of
    # (PREFILL_CHUNK_SIZE, ceil(max_model_len / ratio) + window + chunk, 512)
    # for the engine lifetime; one request per chunk keeps the math and the
    # total work and costs a quarter of the memory.
    PREFILL_CHUNK_SIZE: ClassVar[int] = 1

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Use lossless contiguous Humming W8A16 BMM on SM80 wo_a (saves 32 MiB/layer
        # -> 256 MiB PP1 / 896 MiB GPU1-4, +5.44% KV pool, 1.39-1.43x decode wo_a;
        # large M>=1024 prefill uses zero-VRAM on-the-fly inverse-repack + cuBLAS bmm).
        self.wo_a.is_bmm = True
        self.wo_a.bmm_batch_size = self.n_local_groups
        # dsv41 T4: this layer's 64-head sparse-MLA prefill kernel (the
        # gluon mode). The glue (static gate, boot audit, fallback) decides
        # per layer; dsv41 v2: always consulted (was DSV41_SMLA_PREFILL=gluon).
        from vllm.models.deepseek_v41.ampere.dsv41_t45 import t4_layer_hook

        self._dsv41_t4 = t4_layer_hook(self)

    def _o_proj(self, attn_out, positions):
        hum_bmm = getattr(self.wo_a, "_dsv41_hum_bmm", None)
        if hum_bmm is not None and not hasattr(attn_out, "quant_key"):
            o = attn_out[:, : self.n_local_heads, :].reshape(
                attn_out.shape[0], self.n_local_groups, -1
            )
            z = hum_bmm.apply_weights(self.wo_a, o)
            return self._wo_b_after_wo_a(z.flatten(1))
        return super()._o_proj(attn_out, positions)
