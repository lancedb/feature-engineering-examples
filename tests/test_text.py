"""Products catalog generator, the text example spec, and the reused MiniLM Function."""

from __future__ import annotations

import pyarrow as pa

from fe_examples.examples import text as text_example
from fe_examples.examples._shared import minilm
from fe_examples.examples.fineweb.embed import similarity_demo
from fe_examples.examples.text import embed as text_embed
from fe_examples.examples.text.products import (
    CATEGORIES,
    SCHEMA,
    VOCAB,
    generate_products,
    to_batches,
)
from tests._fakes import FakeConn, FakeTable


def test_generate_products_is_deterministic() -> None:
    a = generate_products(25, seed=7)
    b = generate_products(25, seed=7)
    assert a == b
    assert a != generate_products(25, seed=8)
    assert [r["product_id"] for r in a] == [f"prod-{i:05d}" for i in range(25)]


def test_generate_products_round_robins_categories() -> None:
    rows = generate_products(len(CATEGORIES) * 2 + 1, seed=1)
    assert [r["category"] for r in rows[: len(CATEGORIES)]] == list(CATEGORIES)
    for r in rows:
        assert set(r) == {
            "product_id",
            "title",
            "description",
            "category",
            "word_count",
        }
        assert r["word_count"] == len(r["description"].split())
        assert r["title"] and r["description"].endswith("in mind.")
    assert set(VOCAB) == set(CATEGORIES)


def test_generate_products_rejects_zero_rows() -> None:
    import pytest

    with pytest.raises(ValueError, match="rows must be >= 1"):
        generate_products(0)


def test_to_batches_uses_schema() -> None:
    rows = generate_products(7)
    batches = to_batches(rows, frag_size=3)
    assert [b.num_rows for b in batches] == [3, 3, 1]
    assert all(b.schema.equals(SCHEMA) for b in batches)
    assert pa.Table.from_batches(batches).num_rows == 7
    assert to_batches(rows, frag_size=0)[0].num_rows == 1


def test_text_example_spec() -> None:
    ex = text_example.EXAMPLE
    assert ex.name == "text" and ex.modality == "text"
    assert [s.key for s in ex.steps] == ["ingest-products", "embed-products"]
    assert ex.step("embed-products").gpu is True
    assert ex.step("embed-products").requires == "run ingest-products first"
    params = {p.name: p for p in ex.step("embed-products").params}
    assert set(params) == {"model_id", "dim", "search_demo", "query_text"}
    assert params["query_text"].default == text_embed.DEFAULT_QUERY
    assert params["dim"].default == 0
    ingest_params = {p.name: p for p in ex.step("ingest-products").params}
    assert set(ingest_params) == {"rows", "overwrite"}
    assert ingest_params["rows"].default == 200
    assert ingest_params["overwrite"].type is bool
    assert {s.tables for s in ex.steps} == {("products",)}
    assert "materialized-view" in ex.description.lower()


def test_embed_products_reuses_minilm_udf(cfg) -> None:
    d = minilm.build_minilm_udf(cfg)
    rr = d.registration_request
    assert rr.name == "minilm_embedding"
    assert rr.signature.output.arrow_type == "fixed_size_list<float32, 384>"
    (inp,) = rr.signature.inputs
    assert (inp.name, inp.arrow_type, inp.nullable) == ("text", "utf8", True)


def _products_table() -> FakeTable:
    rows = [
        {
            **r,
            "embedding": [1.0 if i == j else 0.0 for j in range(4)],
        }
        for i, r in enumerate(generate_products(4, seed=3))
    ]
    return FakeTable("fe_examples_products", rows)


def test_similarity_demo_selects_extra_columns() -> None:
    hits = similarity_demo(
        _products_table(),
        vector_column="embedding",
        text_column="description",
        extra_columns=text_embed.DEMO_EXTRA_COLUMNS,
    )
    assert hits
    assert set(hits[0]) == {"title", "category", "description"}
    assert all(len(h["description"]) <= 80 for h in hits)


def test_similarity_demo_falls_back_without_the_search_extra(
    monkeypatch, caplog
) -> None:
    def missing(*_a, **_k):
        raise ImportError("No module named 'sentence_transformers'")

    monkeypatch.setattr(minilm, "encode_query", missing)
    table = _products_table()
    table.rows[0]["embedding"] = None
    hits = similarity_demo(
        table, vector_column="embedding", text_column="description", query_text="q"
    )
    assert hits and "needs the [search] extra" in caplog.text
    assert "a row's own vector" in caplog.text


def test_similarity_demo_ignores_missing_extra_columns() -> None:
    hits = similarity_demo(
        _products_table(),
        vector_column="embedding",
        text_column="description",
        extra_columns=("title", "not_a_column", "description"),
    )
    assert set(hits[0]) == {"title", "description"}


def test_minilm_batch_encodes_only_non_blank_rows() -> None:
    """The real batch path with the checkpoint stubbed: no weights needed."""
    import numpy as np
    import pyarrow as pa

    from fe_examples.examples._shared import minilm

    seen = {}

    class FakeModel:
        def encode(self, payload, normalize_embeddings=True, convert_to_numpy=True):
            seen["payload"] = list(payload)
            return np.ones((len(payload), minilm.DIM), dtype="float32")

    fn = minilm.minilm_embedding(model_id="stub")
    fn._model = FakeModel()
    out = fn(pa.array(["hello", None, "   ", "world"], type=pa.string()))

    assert seen["payload"] == ["hello", "world"]  # blanks never reach the model
    assert out.type == pa.list_(
        pa.field("item", pa.float32(), nullable=False), minilm.DIM
    )
    rows = out.to_pylist()
    assert set(rows[1]) == {0.0} and set(rows[2]) == {0.0}  # NULL/blank -> zeros
    assert set(rows[0]) == {1.0} and set(rows[3]) == {1.0}
    fn.close()
    assert fn._model is None


def test_minilm_checkpoint_is_an_initialization_field(cfg) -> None:
    from fe_examples.examples._shared import minilm

    fields = {
        f.name: f
        for f in minilm.build_minilm_udf(
            cfg
        ).registration_request.signature.initialization
    }
    assert set(fields) == {"model_id", "max_seq_length"}
    assert minilm.minilm_initialization() == {}
    assert minilm.minilm_initialization(model_id="org/m", max_seq_length=128) == {
        "model_id": "org/m",
        "max_seq_length": 128,
    }
    assert minilm.MODEL_ID == "sentence-transformers/all-MiniLM-L6-v2"


def test_appending_products_adds_new_products(monkeypatch, cfg) -> None:
    from fe_examples.examples.text import ingest

    conn = FakeConn()
    monkeypatch.setattr(ingest, "connect", lambda _cfg: conn)
    ingest.run(cfg, rows=5)
    ingest.run(cfg, rows=3, overwrite=False)
    rows = conn.tables[cfg.table(ingest.TABLE)].rows
    ids = [r["product_id"] for r in rows]
    assert len(ids) == 8 and len(set(ids)) == 8
    assert ids[5:] == ["prod-00005", "prod-00006", "prod-00007"]
    # New products, not the first three again.
    assert [r["description"] for r in rows[5:]] != [r["description"] for r in rows[:3]]
    # Overwriting starts again from the same catalog.
    ingest.run(cfg, rows=5)
    again = conn.tables[cfg.table(ingest.TABLE)].rows
    assert [r["description"] for r in again] == [r["description"] for r in rows[:5]]
