# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dsv41 v2 model/dense_w8a8: the dense humming W8A8 layer config of MXFP8 linears.

``HummingMxfp8LinearKernel.process_weights_after_loading`` (``kernels/linear/mxfp8/humming.py``) builds its compute
config and locks, takes upstream's path when ``dsv41_hum.enabled("LINEAR")`` is off, and otherwise ends with
``prepare_layer_config(self, layer, quant_config)``: the per-rank activation choice, a probe that compiles every
serving size now (load time, before the KV pool: the allocations stay where they were, STRUCTURE I5) and the W8A16
fallback of a layer whose tile is invalid.  Moved from there unchanged (``self`` is the kernel).
"""

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils import dsv41_hum
from vllm.model_executor.layers.quantization.utils.humming import prepare_humming_linear_layer_config

logger = init_logger(__name__)


def prepare_layer_config(self, layer: torch.nn.Module, quant_config: dict) -> None:  # dsv41 v2 HUM
    """Set ``self.layer_config`` (``self``: the HummingMxfp8LinearKernel) for a dense layer under the humming
    linear: W8A8 where this rank's choice and the probe allow it, else W8A16."""
    # dsv41 v2 HUM: per-rank activation choice (sm12x W8A8 fp8, sm80 W8A16).
    # No input-schema fallback: upstream's heuristic would turn the per-token
    # W8A8 of a group-32 weight into W8A16 and hide the choice made here.
    input_quant_config = dsv41_hum.linear_input_config(getattr(layer, "prefix", ""))
    if input_quant_config is None:
        self.layer_config = prepare_humming_linear_layer_config(
            layer, quant_config, allow_input_schema_fallback=False
        )
        return
    # A heuristic tile can be invalid for one shape (sm12x wq_a W8A8 exceeded the
    # register budget, v2): compile every serving size now and fall back to
    # W8A16 for this layer rather than fail at the first forward.
    saved = dict(layer._parameters)
    saved_data = {
        name: (param.data.clone(), dict(param.__dict__))
        for name, param in saved.items()
        if param is not None
    }
    try:
        self.layer_config = prepare_humming_linear_layer_config(
            layer,
            quant_config,
            input_quant_config,
            allow_input_schema_fallback=False,
        )
        shape_k = getattr(layer, "input_size_per_partition", None) or layer.input_size
        for m in dsv41_hum.PROBE_M:
            x = torch.randn(
                (m, shape_k), dtype=layer.params_dtype, device=layer.weight.device
            )
            self.apply_weights(layer, x)
        logger.info_once(
            "dsv41 HUM: dense W8A8 active (sm%d)",
            dsv41_hum.arch_family(),
            scope="process",
        )
    except (KeyError, TypeError, AttributeError):
        raise  # a config / plumbing bug, not an invalid tile: do not hide it behind W8A16
    except Exception as e:
        logger.warning(
            "dsv41 HUM: %s W8A8 failed (%s: %s); W8A16 instead",
            getattr(layer, "prefix", "?"),
            type(e).__name__,
            e,
        )
        # The attempt keeps the Parameter objects (their loader attributes) and may
        # have registered new ones; put the objects and their data back.
        layer._parameters.clear()
        layer._parameters.update(saved)
        for name, (data, attrs) in saved_data.items():
            param = saved[name]
            param.data = data
            param.__dict__.clear()
            param.__dict__.update(attrs)
        self.layer_config = prepare_humming_linear_layer_config(
            layer, quant_config, allow_input_schema_fallback=False
        )
