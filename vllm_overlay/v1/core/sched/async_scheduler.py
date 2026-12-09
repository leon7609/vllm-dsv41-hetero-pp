# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by vllm-dsv41-hetero-pp contributors (Apache-2.0).

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler


class AsyncScheduler(Scheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Only XPU can disable PP decode microbatching via VLLM_XPU_PP_MICROBATCH.
        self.decode_stagger = self.parallel_config.pipeline_parallel_size
        if current_platform.is_xpu() and not envs.VLLM_XPU_PP_MICROBATCH:
            self.decode_stagger = 1

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        super()._update_after_schedule(scheduler_output)
        spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
        # Use the latest num of scheduled draft tokens in next step as placeholder.
        spec_token_placeholders = [-1] * scheduler_output.num_spec_tokens_to_schedule
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            if request.is_prefill_chunk:
                continue

            # The grammar bitmask must be computed against the real draft tokens,
            # which the worker only supplies once the batch has executed.
            # `num_output_placeholders > 0` alone is not enough: under the PP
            # batch queue a request is never rescheduled while in flight, so the
            # counter can be 0 while the spec tokens scheduled for this step are
            # still the -1 placeholders.
            scheduled_spec = spec_decode_tokens.get(req_id, ())
            scheduler_output.pending_structured_output_tokens |= (
                self._defer_grammar_bitmask(request, scheduled_spec)
            )
            # The request will generate num_sampled_tokens_per_step new tokens
            # plus num_spec_tokens in this scheduling step. Diffusion has no AR
            # bonus token (num_sampled_tokens_per_step == 0) — only the canvas
            # (spec) tokens.
            cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))
            request.num_output_placeholders += (
                self.num_sampled_tokens_per_step + cur_num_spec_tokens
            )
            # Add placeholders for the new draft/spec tokens.
            # We will update the actual spec token ids in the worker process.
            request.spec_token_ids = spec_token_placeholders
            request.dsv41_drafts_known = False  # dsv41 v2: D44

            # Set the next step index in which this request is eligible to be
            # scheduled for decode (for PP microbatching).
            if not getattr(self, "b2_enabled", False):  # dsv41 B2: no s+pp cadence
                request.next_decode_eligible_step = self.current_step + self.decode_stagger
