"""Sentence embedding Function: ``all-MiniLM-L6-v2`` via sentence-transformers.

Used by ``fineweb-embed`` (on ``text``) and ``embed-products`` (on
``description``). The Function is one module-level plain ``def``: the model is
cached in a module global on first call, every helper lives inside the body,
and the only tunables are module constants that :func:`build_minilm_udf`
inlines into the shipped source via ``globals_override``.
"""

from __future__ import annotations

from typing import Any

from fe_examples.core.functions import package_udf
from fe_examples.core.package_specs import minilm_pip
from fe_examples.core.types import input_schema, nullable_input, vector

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384
MAX_SEQ_LENGTH = 256
_MODEL = None


def minilm_embedding(text: str) -> list[float]:
    """L2-normalized MiniLM embedding of ``text``; zeros for NULL/blank input."""
    global _MODEL
    if _MODEL is None:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = SentenceTransformer(MODEL_ID, device=device)
        model.max_seq_length = MAX_SEQ_LENGTH
        got = model.get_sentence_embedding_dimension()
        if got != DIM:
            raise RuntimeError(f"{MODEL_ID} embeds to {got} dims, expected {DIM}")
        _MODEL = model
    if text is None or not str(text).strip():
        return [0.0] * DIM
    vec = _MODEL.encode(str(text), normalize_embeddings=True, convert_to_numpy=True)
    return [float(x) for x in vec.tolist()]


def build_minilm_udf(
    cfg: Any, *, gpu: bool | None = None, model_id: str = "", dim: int = 0
):
    """Package :func:`minilm_embedding` for registration.

    ``model_id``/``dim`` override the module defaults (pass both for a different
    sentence-transformers model). The output column is a fixed-size
    ``float32[dim]`` vector, which cannot be expressed as a type hint — hence the
    explicit schemas.
    """
    overrides: dict[str, object] = {}
    if model_id:
        overrides["MODEL_ID"] = model_id
    if dim:
        overrides["DIM"] = int(dim)
    out_dim = int(dim) or DIM
    return package_udf(
        minilm_embedding,
        cfg=cfg,
        name="minilm_embedding",
        input_schema=input_schema(
            nullable_input("text", __import__("pyarrow").string())
        ),
        output_schema=vector("embedding", out_dim),
        pip=minilm_pip(),
        gpu=gpu,
        globals_override=overrides,
    )


def encode_query(text: str, *, model_id: str = MODEL_ID) -> list[float]:
    """Client-side query embedding for ``--query-text`` demos (needs the [search] extra)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_id, device="cpu")
    return [float(x) for x in model.encode(text, normalize_embeddings=True).tolist()]
