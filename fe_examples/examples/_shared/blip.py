"""BLIP image-captioning Function: ``Salesforce/blip-image-captioning-base``.

Used by the images ``caption`` step. One module-level plain ``def`` with the
processor/model/device cached in a module global; tunables are module constants
inlined by :func:`build_blip_udf` via ``globals_override``.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa

from fe_examples.core.functions import package_udf
from fe_examples.core.package_specs import blip_pip
from fe_examples.core.types import input_schema, nullable_input

BLIP_MODEL_ID = "Salesforce/blip-image-captioning-base"
MAX_NEW_TOKENS = 50
_BLIP = None


def blip_caption(image: bytes) -> str:
    """Greedy BLIP caption of an encoded image; ``""`` for NULL/undecodable input."""
    global _BLIP
    if image is None:
        return ""
    from io import BytesIO

    import torch
    from PIL import Image

    if _BLIP is None:
        from transformers import BlipForConditionalGeneration, BlipProcessor

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        processor = BlipProcessor.from_pretrained(BLIP_MODEL_ID)
        model = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL_ID)
        model = model.to(device).eval()
        _BLIP = (processor, model, device)
    try:
        img = Image.open(BytesIO(bytes(image))).convert("RGB")
    except Exception:  # noqa: BLE001 - undecodable bytes are data, not a job failure
        return ""
    processor, model, device = _BLIP
    inputs = processor(images=img, return_tensors="pt").to(device)
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, num_beams=1, do_sample=False
        )
    return str(processor.decode(output_ids[0], skip_special_tokens=True)).strip()


def build_blip_udf(
    cfg: Any, *, gpu: bool | None = None, model_id: str = "", max_new_tokens: int = 0
):
    """Package :func:`blip_caption` for registration.

    The output is a plain string (the ``-> str`` hint would infer it), but the
    ``image`` input must be declared nullable, and ``input_schema`` and
    ``output_schema`` can only be given together — so both are explicit.
    """
    overrides: dict[str, object] = {}
    if model_id:
        overrides["BLIP_MODEL_ID"] = model_id
    if max_new_tokens:
        overrides["MAX_NEW_TOKENS"] = int(max_new_tokens)
    return package_udf(
        blip_caption,
        cfg=cfg,
        name="blip_caption",
        input_schema=input_schema(nullable_input("image", pa.binary())),
        output_schema=pa.field("caption", pa.string(), nullable=False),
        pip=blip_pip(),
        gpu=gpu,
        globals_override=overrides,
    )
