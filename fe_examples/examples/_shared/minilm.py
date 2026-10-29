"""Sentence embedding Function: ``all-MiniLM-L6-v2`` via sentence-transformers.

Used by ``fineweb-embed`` (on ``text``) and ``embed-products`` (on
``description``).

A **class Function** (lancedb 0.41): the checkpoint and sequence length are
*initialization fields* — per-binding constants — and ``__call__`` encodes a
whole ``pa.Array`` in one ``model.encode`` call, which is the form
sentence-transformers is built for.

``DIM`` stays a module constant that :func:`build_minilm_udf` can inline,
because it determines the *output schema*.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa

from fe_examples.core.functions import package_udf
from fe_examples.core.package_specs import minilm_pip
from fe_examples.core.types import input_schema, nullable_input, vector

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384
MAX_SEQ_LENGTH = 256


class minilm_embedding:
    """L2-normalized MiniLM embeddings; zeros for NULL/blank input."""

    def __init__(self, model_id: str = "", max_seq_length: int = 0):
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
            if got != DIM:
                raise RuntimeError(
                    f"{self.model_id} embeds to {got} dims, expected {DIM}"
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
        zeros = [0.0] * DIM
        return pa.array(
            [zeros if row is None else row for row in rows],
            type=pa.list_(pa.field("item", pa.float32(), nullable=False), DIM),
        )

    def close(self) -> None:
        self._model = None


def build_minilm_udf(cfg: Any, *, gpu: bool | None = None, dim: int = 0):
    """Package :class:`minilm_embedding` for registration.

    ``dim`` changes the output schema, so it is inlined at packaging time and
    produces a new content-addressed version. The checkpoint does not; see
    :func:`minilm_initialization`.
    """
    return package_udf(
        minilm_embedding,
        cfg=cfg,
        name="minilm_embedding",
        input_schema=input_schema(nullable_input("text", pa.string())),
        output_schema=vector("embedding", int(dim) or DIM),
        pip=minilm_pip(),
        gpu=gpu,
        globals_override={"DIM": int(dim)} if dim else {},
    )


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
