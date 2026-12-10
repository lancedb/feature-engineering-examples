"""OpenCLIP image-embedding Function: ``ViT-B-32`` / ``laion2b_s34b_b79k``.

Used by the images ``embed`` step and the video ``frame-embed`` step.

A **class Function** (lancedb 0.41): ``__init__`` takes the checkpoint as
*initialization fields* — per-binding constants, so one registered version
serves every checkpoint — and ``__call__`` takes a whole ``pa.Array`` and runs
the model once per batch instead of once per row.

The checkpoint load is lazy rather than done in ``__init__`` so that
constructing the Function locally (tests, ``describe``) stays cheap; a remote
instance still loads at most once and then reuses the model for every batch it
is given.

``DIM`` stays a module constant that :func:`build_clip_udf` can inline, because
it determines the *output schema* — a fixed-size vector width is part of the
Function's identity, not something a binding can vary.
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


class clip_image_embedding:
    """L2-normalized OpenCLIP image embeddings; zeros for NULL/undecodable input."""

    def __init__(self, model_name: str = "", pretrained: str = ""):
        self.model_name = model_name or CLIP_MODEL
        self.pretrained = pretrained or CLIP_PRETRAINED
        self._clip = None

    def _load(self):
        """The checkpoint, loaded once per instance and reused by every batch."""
        if self._clip is None:
            import open_clip
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name, pretrained=self.pretrained
            )
            model = model.to(device).eval()
            self._clip = (model, preprocess, device)
        return self._clip

    def __call__(self, image: pa.Array) -> pa.Array:
        from io import BytesIO

        import torch
        from PIL import Image

        rows = [None] * len(image)
        tensors = []
        targets = []
        model, preprocess, device = self._load()
        for position, value in enumerate(image):
            raw = value.as_py() if value is not None else None
            if raw is None:
                continue
            try:
                img = Image.open(BytesIO(bytes(raw))).convert("RGB")
            except Exception:  # noqa: BLE001 - undecodable bytes are data, not a failure
                continue
            tensors.append(preprocess(img))
            targets.append(position)
        if tensors:
            with torch.inference_mode():
                batch = torch.stack(tensors).to(device)
                emb = model.encode_image(batch)
                emb = emb / emb.norm(dim=-1, keepdim=True)
            for position, vec in zip(targets, emb.float().cpu().tolist(), strict=True):
                if len(vec) != DIM:
                    raise RuntimeError(
                        f"{self.model_name} embeds to {len(vec)} dims, expected {DIM}"
                    )
                rows[position] = [float(x) for x in vec]
        zeros = [0.0] * DIM
        return pa.array(
            [zeros if row is None else row for row in rows],
            type=pa.list_(pa.field("item", pa.float32(), nullable=False), DIM),
        )

    def close(self) -> None:
        self._clip = None


def build_clip_udf(
    cfg: Any,
    *,
    gpu: bool | None = None,
    dim: int = 0,
    model_name: str = "",
    pretrained: str = "",
):
    """Package :class:`clip_image_embedding` for registration.

    ``dim`` changes the output schema, so it is inlined at packaging time and
    produces a new content-addressed version. For a binding the checkpoint
    does *not*: pass ``model_name``/``pretrained`` to
    :func:`clip_initialization` and give the result to the binding, so one
    Function version serves every checkpoint. A call in a view's SELECT passes
    no initialization values, so there ``model_name``/``pretrained`` here bake
    the checkpoint into the version's defaults instead.
    """
    overrides: dict[str, object] = {}
    if dim:
        overrides["DIM"] = int(dim)
    if model_name:
        overrides["CLIP_MODEL"] = model_name
    if pretrained:
        overrides["CLIP_PRETRAINED"] = pretrained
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


def clip_initialization(
    *, model_name: str = "", pretrained: str = ""
) -> dict[str, str]:
    """Initialization values for a binding; empty means the module defaults."""
    values: dict[str, str] = {}
    if model_name:
        values["model_name"] = model_name
    if pretrained:
        values["pretrained"] = pretrained
    return values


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
