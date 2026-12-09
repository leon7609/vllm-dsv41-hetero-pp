# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by vllm-dsv41-hetero-pp contributors (Apache-2.0).

from vllm.parser.engine.registered_adapters import DeepSeekV41ParserToolAdapter


class DeepSeekV41EngineToolParser(DeepSeekV41ParserToolAdapter):  # type: ignore[valid-type, misc]
    # dsv41 L2 #16: our builder (strict tools get JSON-schema parameter values);
    # upstream points this at xgrammar's builtin "deepseek_v4_1".
    structural_tag_model = "deepseek_v41"
