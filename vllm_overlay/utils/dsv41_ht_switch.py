# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 HT -- the pure-Python part of the decode-prologue host trims.

This module has no worker / attention dependency so that model_executor code (``jit_warmup_triton_helper``) can
import it without a layering inversion; the torch part (the embeds mask) lives in ``vllm.v1.worker.gpu.dsv41_ht``,
which re-exports everything here.  The item list, the exactness arguments and the boot line are documented there.

dsv41 v2: no switch.  The two items with code here, ``launch`` and ``embeds``, are fixed behaviour (production ran
``DSV41_HOST_TRIM=launch,embeds,t2r``: ``t2r`` has no code on this tree, upstream covers it; ``scatter`` never ran in
production and is deleted).
"""
import inspect

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MARK = "dsv41 1105 HT"
ITEMS = ("launch", "embeds")


def _rank():
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank()
    except Exception:  # noqa: BLE001
        pass
    return -1


class Dsv41Ht:
    def __init__(self):
        self.items = frozenset(ITEMS)
        self.booted = False

    def on(self, item):
        return item in self.items

    def boot(self, draft_dest):
        """Once per worker process, from ``Worker.compile_or_warm_up_model`` (every rank, every cudagraph mode,
        enforce-eager included; the ``booted`` guard makes any later call -- a second warm-up, a throwaway capture --
        a no-op): the boot line.  ``draft_dest`` (``req_states.draft_tokens`` on a non-last rank, else None) is not
        used any more: it fed the scatter warm-up."""
        if self.booted:
            return
        self.booted = True
        rank = _rank()
        logger.info("%s: host trims ON rank=%d items=%s", MARK, rank, ",".join(i for i in ITEMS if i in self.items))


HT = Dsv41Ht()


def boot_runner(runner):
    """Worker.compile_or_warm_up_model's boot site: the runner's ``dsv41_ht_boot`` when it has one (the v2 runner,
    vllm/v1/worker/gpu/model_runner.py); a no-op for a runner without it (the legacy GPUModelRunner), switch on or
    off, so the off path of every configuration is today's."""
    boot = getattr(runner, "dsv41_ht_boot", None)
    if boot is not None:
        boot()


# ================================================================ launch
_EMPTY = inspect.Parameter.empty


def fast_binder(signature):
    """kernel_launcher's ``bind(self, *args, **kwargs)`` + ``apply_defaults()`` + "drop self" as one pass over a
    parameter list precomputed from the signature.  None when the signature is not ``self`` followed by
    positional-or-keyword / keyword-only parameters.  The returned callable gives bind's dict (same keys, same
    values, parameter order) for every call bind accepts and None for every call bind rejects."""
    params = list(signature.parameters.values())
    if not params or params[0].name != "self":
        return None
    spec = []
    n_pos = 0
    for p in params[1:]:
        if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
            n_pos += 1
        elif p.kind is not inspect.Parameter.KEYWORD_ONLY:
            return None
        spec.append((p.name, p.default))

    def bind(args, kwargs):
        if len(args) > n_pos:
            return None
        inputs = {}
        used = 0
        for i, (name, default) in enumerate(spec):
            if i < len(args):
                inputs[name] = args[i]  # a duplicate in kwargs is left uncounted -> refused below
            elif name in kwargs:
                inputs[name] = kwargs[name]
                used += 1
            elif default is not _EMPTY:
                inputs[name] = default
            else:
                return None
        if used != len(kwargs):
            return None
        return inputs

    return bind


def launch_binder(signature):
    """The binder kernel_launcher installs: None when the item is off (today's bind on every call)."""
    return fast_binder(signature) if HT.on("launch") else None
