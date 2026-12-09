# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 route C: decoder-side trim with cached SWA tails and no prefix replay.

The window caches of the layers that write every row's window KV (up to and including the decoder cut) are
prefix-cacheable as without bounded replay; those of the trimmed layers and the drafter keep ``bounded_replay`` and
become per-request scratch (never cached, stored or replayed).  A prefix hit leaves at least one window of new
tokens, and the trimmed layers' window starts at the hit (the request's decoder floor).

Moved from legacy ``v1/kv_cache_interface.py`` (``dsv41_tails_cacheable_layer``, ``dsv41_is_scratch_window``,
``dsv41_scratch_group_ids``, ``dsv41_tail_window``) with the ``dsv41_`` prefix dropped; the switch
``DSV41_SWA_TAILS`` (production: on) is folded, so ``dsv41_swa_tails()`` is gone.  The spec classes are imported
inside the functions: this module imports nothing that could close an import cycle.
"""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec


def tails_cacheable_layer(
    layer_id: int, is_backbone: bool, kv_source_layers: "tuple[int, ...] | list[int]"
) -> bool:
    """dsv41 route C: whether a DeepSeek-V4.1 layer's window cache is prefix-cacheable: a backbone layer up to and
    including the decoder cut (the last KV source).  The cut layer writes every row's window KV (``forward_kv``)
    and its kept rows read a full window, down to 255 rows before the prompt end in a cold run, so a hit restores
    its tail like the layers below (v2).  False for the drafter's layers and without KV sources."""
    return bool(is_backbone and kv_source_layers and layer_id <= max(kv_source_layers))


def is_scratch_window(spec: "KVCacheSpec") -> bool:
    """dsv41 route C: a (uniform) group spec holding the per-request scratch window caches (bounded_replay)."""
    from vllm.v1.kv_cache_interface import SlidingWindowMLASpec, UniformTypeKVCacheSpecs

    subs = spec.kv_cache_specs.values() if isinstance(spec, UniformTypeKVCacheSpecs) else (spec,)
    return any(isinstance(s, SlidingWindowMLASpec) and s.bounded_replay for s in subs)


def scratch_group_ids(kv_cache_config: "KVCacheConfig") -> tuple[int, ...]:
    """dsv41 route C: the ids of the scratch window groups."""
    return tuple(
        gid for gid, g in enumerate(kv_cache_config.kv_cache_groups) if is_scratch_window(g.kv_cache_spec)
    )


def tail_window(kv_cache_config: "KVCacheConfig") -> int:
    """dsv41 route C: the window of the per-request scratch window groups (the decoder-side trim's layers and the
    drafter), 0 when there are none.  A prefix hit leaves at least this many new tokens (the scheduler's cap and
    the RAM tier's lookup)."""
    from vllm.v1.kv_cache_interface import SlidingWindowMLASpec, UniformTypeKVCacheSpecs

    windows = set()
    for group in kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        for s in spec.kv_cache_specs.values() if isinstance(spec, UniformTypeKVCacheSpecs) else (spec,):
            if isinstance(s, SlidingWindowMLASpec) and s.bounded_replay:
                windows.add(s.sliding_window)
    assert len(windows) <= 1, "dsv41 route C: scratch window groups disagree: %s" % sorted(windows)
    return windows.pop() if windows else 0
