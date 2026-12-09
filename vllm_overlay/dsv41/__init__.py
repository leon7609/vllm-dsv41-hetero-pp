# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2: the DeepSeek-V4.1-Flash production runtime's local code.

``config`` is the one registry of parameters and diagnostics (the only reader of ``DSV41_*`` / ``DSV4_*``
environment names); ``profile`` is the runtime shape (pipeline parallelism >= 2 = the two-channel runtime) and the
boot checks.  Nothing is imported here: ``from vllm.dsv41 import config``.
"""
