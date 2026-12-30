"""OpenCLIP image-embedding Function: ``ViT-B-32`` / ``laion2b_s34b_b79k``.

Used by the images ``embed`` step and the video ``frame-embed`` step.

The image column and the video frame view both use the checkpoint and width
fixed at registration. Each worker loads the model once on its first batch.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from lancedb import function

from fe_examples.core.functions import DEFAULT_WORKER_ENV, resolve_gpu
from fe_examples.core.package_specs import clip_pip
from fe_examples.core.types import input_schema, nullable_input, vector

CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"
DIM = 512


class clip_image_embedding:
    """L2-normalized OpenCLIP image embeddings; zeros for NULL/undecodable input."""

    def __init__(
        self,
        model_name: str = CLIP_MODEL,
        pretrained: str = CLIP_PRETRAINED,
        dim: int = DIM,
    ):
        self.dim = dim
        self.model_name = model_name
        self.pretrained = pretrained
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
                if len(vec) != self.dim:
                    raise RuntimeError(
                        f"{self.model_name} embeds to {len(vec)} dims, expected {self.dim}"
                    )
                rows[position] = [float(x) for x in vec]
        zeros = [0.0] * self.dim
        return pa.array(
            [zeros if row is None else row for row in rows],
            type=pa.list_(pa.field("item", pa.float32(), nullable=False), self.dim),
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
    """Fix the checkpoint and the vector width together, including for SQL calls."""
    width = int(dim) or DIM
    return function(
        name=cfg.function("clip_image_embedding"),
        init={
            "dim": width,
            "model_name": model_name or CLIP_MODEL,
            "pretrained": pretrained or CLIP_PRETRAINED,
        },
        input_schema=input_schema(nullable_input("image", pa.binary())),
        output_schema=vector("embedding", width),
        pip=clip_pip(),
        env=DEFAULT_WORKER_ENV,
        gpu=resolve_gpu(cfg, gpu),
    )(clip_image_embedding)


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
