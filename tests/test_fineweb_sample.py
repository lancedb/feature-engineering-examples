"""The fineweb sample's client-side filtering and batching (no Hugging Face)."""

from __future__ import annotations

import pytest

from fe_examples.examples.fineweb.sample import SCHEMA, sample_batches


def _doc(i: int, tokens: int | None, text: str | None = "words") -> dict:
    return {
        "id": f"d{i}",
        "url": f"https://x/{i}",
        "text": text,
        "token_count": tokens,
        "score": 3.5,
        "language": "en",
        "dump": "CC-MAIN-2024-10",  # dropped: not in SCHEMA
        "int_score": 4,
    }


def test_sample_batches_filters_projects_and_batches() -> None:
    rows = [
        _doc(0, 100),  # too short
        _doc(1, 300),
        _doc(2, 5000),  # too long
        _doc(3, 400, text=""),  # no text
        _doc(4, None),  # no token count
        _doc(5, 200),  # bounds are inclusive
        _doc(6, 2000),
        _doc(7, 500),
    ]
    batches = sample_batches(
        rows, limit=10, min_tokens=200, max_tokens=2000, batch_size=2
    )
    assert [b.num_rows for b in batches] == [2, 2]
    assert all(b.schema == SCHEMA for b in batches)
    ids = [r["id"] for b in batches for r in b.to_pylist()]
    assert ids == ["d1", "d5", "d6", "d7"]


def test_sample_batches_stops_reading_at_the_limit() -> None:
    pulled: list[int] = []

    def stream():
        for i in range(100):
            pulled.append(i)
            yield _doc(i, 300)

    batches = sample_batches(
        stream(), limit=3, min_tokens=0, max_tokens=1000, batch_size=10
    )
    assert sum(b.num_rows for b in batches) == 3
    assert pulled == [0, 1, 2]


def test_sample_batches_rejects_inverted_bounds() -> None:
    with pytest.raises(ValueError, match="exceeds max_tokens"):
        sample_batches([], limit=1, min_tokens=10, max_tokens=5, batch_size=1)
