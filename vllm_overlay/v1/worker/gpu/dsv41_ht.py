# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 HT -- host trims inside the decode prologue.

Why.  At 1-4 concurrent decode streams a B2 decode step is one serial loop through the five pipeline stages; PP0
runs its host prologue for every decode micro-batch (MB) only after it sees PP4's relay, with its GPU idle
meanwhile: 2.2-2.5 ms per MB [py-spy, v2; decode prologue profiling].  Four pieces of that prologue are
host work that produces exactly what it produced before with fewer Python / launch round trips.  The same code
runs on PP1-PP4 (host relief there; PP1 is host-bound under load).  Every item is exact: the same tensors reach
the same kernels with the same contents; nothing inside a captured CUDA graph changes (all four sites run in the
prologue, outside the graphs, and the buffers the graphs read keep their addresses).

dsv41 v2: no switch; ``launch`` and ``embeds`` are fixed behaviour (production ran ``launch,embeds,t2r``).

The items:

  t2r     (v2: covered upstream, #57102; no code here, see the t2r note below.)

  launch  ``kernel_launcher`` (model_executor/warmup/jit_warmup.py on this tree) rebuilt the kernel's input dict
          with ``inspect.Signature.bind`` + ``apply_defaults`` on every launch (0.12-0.15 ms per MB [M] over the
          builders' Triton launches).  On: ``fast_binder`` precomputes the parameter list once per decorated
          ``__call__`` and produces the same dict in the same (parameter) order with one pass; any call ``bind``
          would reject (missing / unknown / duplicated argument, too many positionals) returns None and the
          launcher falls back to ``bind`` so the same TypeError is raised.  Signatures with *args / **kwargs /
          positional-only parameters are left to ``bind``.

  scatter (never ran in production; deleted in v2.)

  embeds  ``DefaultModelState.prepare_inputs_embeds`` (v1/worker/gpu/model_states/default.py) on the first rank:
          for a text-only decode MB the multimodal path still ran ``execute_mm_encoder({})`` and
          ``gather_mm_embeddings`` (a pinned bool zeros allocation per MB, then its all-decode early return).  On:
          when no encoder input is scheduled, the model is not realtime, and every row is past its prompt
          (``num_computed_tokens >= prefill_len``, the gather's own all-decode test), the embedding is computed
          straight away with ``mm_embeds=[]`` and a slice of one persistent zero mask -- the same arguments the
          gather returned.  The embedding itself is NOT skipped: the FULL decode graphs were captured with
          ``inputs_embeds`` as the model input (DSV4.1-VL keeps ``input_ids`` too, ``requires_raw_input_tokens``,
          for Engram's hashes), so the embedding must still be written into the persistent ``inputs_embeds``
          buffer before every replay; only the multimodal bookkeeping around it is skipped (~0.02-0.04 ms [E] of
          the segment's 0.06 ms [M]).

Boot line (one per worker process, from Worker.compile_or_warm_up_model):
    dsv41 HT: host trims ON rank=<r> items=launch,embeds

``Dsv41Ht`` / ``HT`` and the launch binder live in ``vllm.utils.dsv41_ht_switch`` (importable from model_executor
without a layering inversion) and are re-exported here.
"""
import torch

from vllm.utils.dsv41_ht_switch import (  # noqa: F401  (re-exports: the items and the launch binder)
    HT,
    ITEMS,
    MARK,
    Dsv41Ht,
    boot_runner,
    fast_binder,
    launch_binder,
)


# ================================================================ t2r
# v2: covered upstream (#57102): ``build_attn_metadata`` hands the first KV-cache group's
# ``token_to_req_indices`` to the later groups, so this module has nothing to add to upstream's path.


# ================================================================ embeds
def text_only_decode(scheduled_encoder_inputs, input_batch, encoder_runner):
    """True when prepare_inputs_embeds' multimodal path would do nothing but embed the tokens: no encoder input is
    scheduled, the model is not realtime, and every row is past its prompt (the gather's all-decode test)."""
    if scheduled_encoder_inputs or getattr(encoder_runner, "is_realtime", True):
        return False
    return bool((input_batch.num_computed_tokens_np >= input_batch.prefill_len_np).all())


class NoMmMask:
    """One persistent zero bool mask (the gather's ``is_mm_embed`` for an all-decode batch), sliced per MB."""

    def __init__(self, pin_memory):
        self.pin_memory = pin_memory
        self.buf = None

    def get(self, num_tokens):
        if self.buf is None or self.buf.shape[0] < num_tokens:
            self.buf = torch.zeros(max(num_tokens, 1), dtype=torch.bool, device="cpu", pin_memory=self.pin_memory)
        return self.buf[:num_tokens]
