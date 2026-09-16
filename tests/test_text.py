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
from tests._fakes import FakeTable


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
    assert params["input_column"].default == "description"
    assert params["query_text"].default == text_embed.DEFAULT_QUERY
    assert params["dim"].default == 0
    ingest_params = {p.name: p for p in ex.step("ingest-products").params}
    assert ingest_params["rows"].default == 200 and ingest_params["seed"].default == 42
    assert ingest_params["overwrite"].type is bool
    assert "materialized-view" in ex.description.lower()


def test_embed_products_reuses_minilm_udf(cfg) -> None:
    d = minilm.build_minilm_udf(cfg)
    rr = d.registration_request
    assert rr.name == "fe_examples.minilm_embedding"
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


def test_similarity_demo_ignores_missing_extra_columns() -> None:
    hits = similarity_demo(
        _products_table(),
        vector_column="embedding",
        text_column="description",
        extra_columns=("title", "not_a_column", "description"),
    )
    assert set(hits[0]) == {"title", "description"}
