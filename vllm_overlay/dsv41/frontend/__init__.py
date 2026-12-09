# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 frontend: the API process's local code.

  d62.py        attach_metadata(): the D62 request-log hook of chat serving
  anthropic.py  EmptyThinkingMixin: the guaranteed (empty) thinking block of the Anthropic adapter
  billing.py    strip_cc_billing_header(): Claude Code's billing header in system / developer text (and D9)
  images.py     reject_more_image_tokens_than_images(): the one image-token refusal of the V4.1 wrapper

Nothing is imported here at module level.
"""
