"""Sentence embedding Function: ``all-MiniLM-L6-v2`` via sentence-transformers.

Used by ``fineweb-embed`` (on ``text``) and ``embed-products`` (on
``description``).

The Function version fixes the vector width. Each column can choose a
checkpoint of that width and its own sequence length.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from lancedb import function

from fe_examples.core.functions import DEFAULT_WORKER_ENV, resolve_gpu
from fe_examples.core.package_specs import minilm_pip
from fe_examples.core.types import input_schema, nullable_input, vector

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384
MAX_SEQ_LENGTH = 256


class minilm_embedding:
    """L2-normalized MiniLM embeddings; zeros for NULL/blank input."""

    def __init__(self, model_id: str = "", max_seq_length: int = 0, dim: int = DIM):
        self.dim = dim
        self.model_id = model_id or MODEL_ID
        self.max_seq_length = int(max_seq_length) or MAX_SEQ_LENGTH
        self._model = None

    def _load(self):
        """The checkpoint, loaded once per instance and reused by every batch."""
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = SentenceTransformer(self.model_id, device=device)
            model.max_seq_length = self.max_seq_length
            got = model.get_sentence_embedding_dimension()
            if got != self.dim:
                raise RuntimeError(
                    f"{self.model_id} embeds to {got} dims, expected {self.dim}"
                )
            self._model = model
        return self._model

    def __call__(self, text: pa.Array) -> pa.Array:
        rows = [None] * len(text)
        payload = []
        targets = []
        model = self._load()
        for position, value in enumerate(text):
            raw = value.as_py() if value is not None else None
            if raw is None or not str(raw).strip():
                continue
            payload.append(str(raw))
            targets.append(position)
        if payload:
            vectors = model.encode(
                payload, normalize_embeddings=True, convert_to_numpy=True
            )
            for position, vec in zip(targets, vectors.tolist(), strict=True):
                rows[position] = [float(x) for x in vec]
        zeros = [0.0] * self.dim
        return pa.array(
            [zeros if row is None else row for row in rows],
            type=pa.list_(pa.field("item", pa.float32(), nullable=False), self.dim),
        )

    def close(self) -> None:
        self._model = None


def build_minilm_udf(cfg: Any, *, gpu: bool | None = None, dim: int = 0):
    """Use the same width for the version's constructor and Arrow output."""
    width = int(dim) or DIM
    return function(
        name=cfg.function("minilm_embedding"),
        init={"dim": width},
        input_schema=input_schema(nullable_input("text", pa.string())),
        output_schema=vector("embedding", width),
        pip=minilm_pip(),
        gpu=resolve_gpu(cfg, gpu),
        env=DEFAULT_WORKER_ENV,
    )(minilm_embedding)


def minilm_initialization(
    *, model_id: str = "", max_seq_length: int = 0
) -> dict[str, Any]:
    """Initialization values for a binding; empty means the module defaults."""
    values: dict[str, Any] = {}
    if model_id:
        values["model_id"] = model_id
    if max_seq_length:
        values["max_seq_length"] = int(max_seq_length)
    return values


def encode_query(text: str, *, model_id: str = MODEL_ID) -> list[float]:
    """Client-side query embedding for ``--query-text`` demos (needs the [search] extra)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_id, device="cpu")
    return [float(x) for x in model.encode(text, normalize_embeddings=True).tolist()]
