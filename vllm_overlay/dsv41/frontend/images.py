# SPDX-License-Identifier: Apache-2.0
"""dsv41 v2 frontend/images: the one image-token refusal of the V4.1 tokenizer wrapper.

Text that spells the image token is accepted (1109b's behaviour; upstream answers 400); what stays refused is a
message that carries images and whose text spells the token more often than it has images.
``tokenizers/deepseek_v41.py`` (``_normalize_messages``) imports ``reject_more_image_tokens_than_images`` back under
its old name and calls it as before.  Moved here unchanged.
"""
from vllm.tokenizers.deepseek_v41_encoding import IMAGE_PLACEHOLDER


def reject_more_image_tokens_than_images(parts: list, num_images: int) -> None:
    # dsv41 next: the one refusal 1109b has here (its generic message parser,
    # content_format "string"): a message that carries images and whose text spells
    # the image token more often than it has images. Images take the prompt's image
    # tokens in order, spelled ones included; 1109b answers 400 here, so does this.
    spelled = sum(p.count(IMAGE_PLACEHOLDER) for p in parts if isinstance(p, str))
    if spelled - num_images > num_images:
        raise ValueError(
            f"Found more {IMAGE_PLACEHOLDER!r} placeholders in input prompt than "
            "actual multimodal data items."
        )
