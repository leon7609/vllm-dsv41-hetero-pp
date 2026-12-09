# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 model: the model and loader code of DeepSeek-V4.1-Flash moved out of upstream files.

  moe_tiles.py       moe_tiles(): the routed-MoE tile edits of fused_humming_moe.py (1109b rules, HUMT, NEON)
  dense_w8a8.py      prepare_layer_config(): the dense W8A8 humming layer config, its probe and the W8A16 fallback
  drafter_embed.py   load_embed_from_checkpoint(): the drafter's token embedding under PP
  trim.py            PipelineTrimMixin (model), TrimStateMixin (model state), ReplayLayersPPMixin: the
                     decoder-side trim across pipeline ranks
  trim_layer.py      TrimLayerMixin (decoder layer): the trim's KV write on a rank's first layer
  nest_adapter.py    B2NestAdapterMixin (model), NestStateMixin (model state): B2 decode nesting's model adapter
  engram_staging.py  DiskEngramStagingMixin (model), EngramFeedStateMixin (model state): the runner-side row
                     staging of disk-backed Engram tables and the host mirror's relay feed
  engram_disk.py     DiskEngramTable, pinned_exact, hf_engram_prefix (optional move of engram.py 900-1063): the
                     disk-backed Engram table
  weights_io.py      the loader's skipped-weight registry and no-mmap reader (optional move of weight_utils.py's
                     four functions)

The host files import these; nothing here imports a host file (a host class is passed in by its call site).
Nothing is imported here at module level.
"""
