"""OpenCLIP image-embedding Function: ``ViT-B-32`` / ``laion2b_s34b_b79k``.

Used by the images ``embed`` step. One module-level plain ``def``: the model,
its preprocess transform and the device are cached in a module global on first
call, every helper lives inside the body, and the only tunables are module
constants that :func:`build_clip_udf` inlines into the shipped source via
``globals_override``.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa

from fe_examples.core.functions import package_udf
from fe_examples.core.package_specs import clip_pip
from fe_examples.core.types import input_schema, nullable_input, vector

CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"
DIM = 512
_CLIP = None


def clip_image_embedding(image: bytes) -> list[float]:
    """L2-normalized OpenCLIP image embedding; zeros for NULL/undecodable input."""
    global _CLIP
    if image is None:
        return [0.0] * DIM
    from io import BytesIO

    import torch
    from PIL import Image

    if _CLIP is None:
        import open_clip

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL, pretrained=CLIP_PRETRAINED
        )
        model = model.to(device).eval()
        _CLIP = (model, preprocess, device)
    try:
        img = Image.open(BytesIO(bytes(image))).convert("RGB")
    except Exception:  # noqa: BLE001 - undecodable bytes are data, not a job failure
        return [0.0] * DIM
    model, preprocess, device = _CLIP
    with torch.inference_mode():
        batch = preprocess(img).unsqueeze(0).to(device)
        emb = model.encode_image(batch)
        emb = emb / emb.norm(dim=-1, keepdim=True)
    vec = [float(x) for x in emb[0].float().cpu().tolist()]
    if len(vec) != DIM:
        raise RuntimeError(f"{CLIP_MODEL} embeds to {len(vec)} dims, expected {DIM}")
    return vec


def build_clip_udf(
    cfg: Any,
    *,
    gpu: bool | None = None,
    model_name: str = "",
    pretrained: str = "",
    dim: int = 0,
):
    """Package :func:`clip_image_embedding` for registration.

    ``model_name``/``pretrained``/``dim`` override the module defaults (pass all
    three for a different OpenCLIP checkpoint). The output is a fixed-size
    ``float32[dim]`` vector, hence the explicit schemas.
    """
    overrides: dict[str, object] = {}
    if model_name:
        overrides["CLIP_MODEL"] = model_name
    if pretrained:
        overrides["CLIP_PRETRAINED"] = pretrained
    if dim:
        overrides["DIM"] = int(dim)
    return package_udf(
        clip_image_embedding,
        cfg=cfg,
        name="clip_image_embedding",
        input_schema=input_schema(nullable_input("image", pa.binary())),
        output_schema=vector("embedding", int(dim) or DIM),
        pip=clip_pip(),
        gpu=gpu,
        globals_override=overrides,
    )


def encode_text_query(
    text: str, *, model_name: str = "", pretrained: str = ""
) -> list[float]:
    """Client-side CLIP text embedding for ``--query-text`` demos (needs the [search] extra)."""
    import open_clip
    import torch

    name = model_name or CLIP_MODEL
    model, _, _ = open_clip.create_model_and_transforms(
        name, pretrained=pretrained or CLIP_PRETRAINED
    )
    model = model.eval()
    tokens = open_clip.get_tokenizer(name)([text])
    with torch.inference_mode():
        emb = model.encode_text(tokens)
        emb = emb / emb.norm(dim=-1, keepdim=True)
    return [float(x) for x in emb[0].float().cpu().tolist()]
