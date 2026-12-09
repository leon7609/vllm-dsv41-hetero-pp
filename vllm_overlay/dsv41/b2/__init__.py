# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 B2: the two-channel pipeline runtime's executor and worker-side code.

  executor.py      the decode MQ probe, the id router, the boot handshake and the executor / worker-process mixins
                   that ``vllm/v1/executor/multiproc_executor.py`` inherits
  worker_mixin.py  B2WorkerMixin (Worker inherits it): the copy-engine hops' setup, the B2 prefill MB, execute_decode,
                   the T1 helpers of the pre-serving step, the per-rank KV budget; _refresh_device_constants
  runner_mixin.py  B2RunnerMixin (GPUModelRunner inherits it): boot checks, lanes and stash, the B2 unit, B0w / entry,
                   relay apply, hop intermediates; _Dsv41B2BoxHandle

The nester, hop, lanes and unit stay where they are (v1/worker/dsv41_b2_nester.py, v1/worker/gpu/dsv41_b2_*.py).
Nothing is imported here: ``from vllm.dsv41.b2.runner_mixin import B2RunnerMixin``.
"""
