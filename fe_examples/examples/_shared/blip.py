"""BLIP image-captioning Function: ``Salesforce/blip-image-captioning-base``.

Used by the images ``caption`` step.

A **class Function** (lancedb 0.41): the checkpoint and generation length are
*initialization fields* — per-binding constants — and ``__call__`` captions a
whole ``pa.Array`` in one ``generate`` call instead of one per row, which is
where most of the speedup is for an autoregressive model.

The load is lazy rather than done in ``__init__`` so constructing the Function
locally stays cheap; a remote instance still loads at most once.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa

from fe_examples.core.functions import package_udf
from fe_examples.core.package_specs import blip_pip
from fe_examples.core.types import input_schema, nullable_input

BLIP_MODEL_ID = "Salesforce/blip-image-captioning-base"
MAX_NEW_TOKENS = 50


class blip_caption:
    """Greedy BLIP captions; ``""`` for NULL/undecodable input."""

    def __init__(self, model_id: str = "", max_new_tokens: int = 0):
        self.model_id = model_id or BLIP_MODEL_ID
        self.max_new_tokens = int(max_new_tokens) or MAX_NEW_TOKENS
        self._blip = None

    def _load(self):
        """The checkpoint, loaded once per instance and reused by every batch."""
        if self._blip is None:
            import torch
            from transformers import BlipForConditionalGeneration, BlipProcessor

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            processor = BlipProcessor.from_pretrained(self.model_id)
            model = BlipForConditionalGeneration.from_pretrained(self.model_id)
            model = model.to(device).eval()
            self._blip = (processor, model, device)
        return self._blip

    def __call__(self, image: pa.Array) -> pa.Array:
        from io import BytesIO

        import torch
        from PIL import Image

        rows = [""] * len(image)
        images = []
        targets = []
        processor, model, device = self._load()
        for position, value in enumerate(image):
            raw = value.as_py() if value is not None else None
            if raw is None:
                continue
            try:
                img = Image.open(BytesIO(bytes(raw))).convert("RGB")
            except Exception:  # noqa: BLE001 - undecodable bytes are data, not a failure
                continue
            images.append(img)
            targets.append(position)
        if images:
            inputs = processor(images=images, return_tensors="pt").to(device)
            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    num_beams=1,
                    do_sample=False,
                )
            captions = processor.batch_decode(output_ids, skip_special_tokens=True)
            for position, caption in zip(targets, captions, strict=True):
                rows[position] = str(caption).strip()
        return pa.array(rows, type=pa.string())

    def close(self) -> None:
        self._blip = None


def build_blip_udf(cfg: Any, *, gpu: bool | None = None):
    """Package :class:`blip_caption` for registration.

    The output is a plain string, but the ``image`` input must be declared
    nullable and ``input_schema``/``output_schema`` can only be given together
    — so both are explicit. The checkpoint and token budget are initialization
    fields; see :func:`blip_initialization`.
    """
    return package_udf(
        blip_caption,
        cfg=cfg,
        name="blip_caption",
        input_schema=input_schema(nullable_input("image", pa.binary())),
        output_schema=pa.field("caption", pa.string(), nullable=False),
        pip=blip_pip(),
        gpu=gpu,
    )


def blip_initialization(
    *, model_id: str = "", max_new_tokens: int = 0
) -> dict[str, Any]:
    """Initialization values for a binding; empty means the module defaults."""
    values: dict[str, Any] = {}
    if model_id:
        values["model_id"] = model_id
    if max_new_tokens:
        values["max_new_tokens"] = int(max_new_tokens)
    return values
