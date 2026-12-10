"""The fused ``pdf_chunks`` Function: body, packaging metadata, artifact exec."""

from __future__ import annotations

import base64

import pytest

from fe_examples.core.functions import describe_udf
from fe_examples.core.package_specs import pdf_pip
from fe_examples.core.utils.pdfs import PDF_SCHEMA, rows_to_batches
from fe_examples.examples import pdf as pdf_example
from fe_examples.examples.pdf import document
from fe_examples.examples.pdf.chunk import chunk_preview
from fe_examples.examples.pdf.ingest import SAMPLE_DOCS, synthetic_pdf_rows

_EMPTY = {"page_count": 0, "pages": [], "chunks": []}


def _artifact_source(udf_def) -> str:
    return base64.b64decode(udf_def.registration_request.artifact.content.data).decode()


# --- body ---------------------------------------------------------------------


def test_pdf_chunks_extracts_pages_and_chunks(pdf_bytes) -> None:
    out = document.pdf_chunks(pdf_bytes)
    assert tuple(out) == document.CHUNK_FIELDS
    assert out["page_count"] == 2 == len(out["pages"])
    assert [p["page_number"] for p in out["pages"]] == [0, 1]
    assert "LanceDB" in out["pages"][0]["text"]
    assert "Feature Engineering" in out["pages"][1]["text"]
    assert out["chunks"], "expected at least one chunk"
    for c in out["chunks"]:
        assert set(c) == {"page_number", "chunk_id", "chunk"}
        assert isinstance(c["chunk_id"], int) and c["chunk"]
    # The default window (2048) holds a whole ~1 KB page: one chunk per page.
    assert [(c["page_number"], c["chunk_id"]) for c in out["chunks"]] == [
        (0, 0),
        (1, 0),
    ]


def test_pdf_chunks_chunk_id_restarts_per_page(monkeypatch, pdf_bytes) -> None:
    monkeypatch.setattr(document, "CHUNK_SIZE", 300)
    monkeypatch.setattr(document, "CHUNK_OVERLAP", 30)
    out = document.pdf_chunks(pdf_bytes)
    by_page: dict[int, list[int]] = {}
    for c in out["chunks"]:
        by_page.setdefault(c["page_number"], []).append(c["chunk_id"])
    assert set(by_page) == {0, 1}
    for ids in by_page.values():
        assert len(ids) > 1, "a 300-char window must split a ~1 KB page"
        assert ids == list(range(len(ids)))
    for c in out["chunks"]:
        assert len(c["chunk"]) <= 300


def test_pdf_chunks_null_and_garbage_are_neutral() -> None:
    assert document.pdf_chunks(None) == _EMPTY
    assert document.pdf_chunks(b"") == _EMPTY
    assert document.pdf_chunks(b"%PDF-1.4 not really") == _EMPTY


# --- packaging ----------------------------------------------------------------


def test_pdf_chunks_udf_signature(cfg) -> None:
    d = document.build_pdf_chunks_udf(cfg)
    rr = d.registration_request
    assert rr.name == "pdf_chunks"
    assert rr.runtime.python_version == "3.12"
    assert rr.runtime.kind == "python" and rr.runtime.gpu is None
    (inp,) = rr.signature.inputs
    assert (inp.name, inp.arrow_type, inp.nullable) == ("pdf_bytes", "binary", True)
    out = rr.signature.output
    assert out.kind == "named_struct"
    fields = {f.name: f for f in out.fields}
    assert list(fields) == list(document.CHUNK_FIELDS)
    assert fields["page_count"].arrow_type == "int32"
    # list<struct> is outside the compact grammar: canonical exact JSON.
    for name in ("pages", "chunks"):
        assert fields[name].arrow_type.startswith('{"fields":[{"name":"item"')
        assert '"type":"list"' in fields[name].arrow_type
        assert fields[name].nullable is False
    assert '"name":"chunk_id"' in fields["chunks"].arrow_type
    assert '"name":"text"' in fields["pages"].arrow_type
    assert list(rr.runtime.environment.packages) == sorted(pdf_pip())
    assert any(p.startswith("pypdf==") for p in rr.runtime.environment.packages)
    assert "pdf_chunks(pdf_bytes: binary?) -> struct{page_count: int32" in describe_udf(
        d
    )


def test_pdf_chunks_overrides_inlined_then_restored(cfg) -> None:
    d = document.build_pdf_chunks_udf(cfg, chunk_size=512, chunk_overlap=64)
    src = _artifact_source(d)
    assert "CHUNK_SIZE = 512" in src and "CHUNK_OVERLAP = 64" in src
    assert document.CHUNK_SIZE == 2048 and document.CHUNK_OVERLAP == 200
    # Different constants -> different content-addressed digest.
    plain = document.build_pdf_chunks_udf(cfg).registration_request.artifact.digest
    assert d.registration_request.artifact.digest != plain


@pytest.mark.parametrize(
    ("size", "overlap"), [(150, 0), (300, 300), (0, 2048), (100, 200)]
)
def test_pdf_chunks_refuses_an_overlap_not_under_the_size(cfg, size, overlap) -> None:
    with pytest.raises(ValueError, match="lower --chunk-overlap"):
        document.build_pdf_chunks_udf(cfg, chunk_size=size, chunk_overlap=overlap)


def test_pdf_chunks_artifact_runs_standalone(cfg, pdf_bytes) -> None:
    d = document.build_pdf_chunks_udf(cfg, chunk_size=300, chunk_overlap=30)
    rr = d.registration_request
    src = _artifact_source(d)
    assert "fe_examples" not in src
    ns: dict = {}
    exec(src, ns)
    fn = ns[rr.artifact.entrypoint]
    out = fn(pdf_bytes)
    assert out["page_count"] == 2
    assert len(out["chunks"]) > 2
    assert all(len(c["chunk"]) <= 300 for c in out["chunks"])
    assert fn(None) == _EMPTY


# --- ingest helpers + step ----------------------------------------------------


def test_synthetic_pdf_rows_parse() -> None:
    rows = synthetic_pdf_rows()
    assert [r["doc_id"] for r in rows] == list(SAMPLE_DOCS)
    assert len(rows) == 3
    for r in rows:
        out = document.pdf_chunks(r["pdf_bytes"])
        assert out["page_count"] == len(SAMPLE_DOCS[r["doc_id"]]) >= 2
        assert all(p["text"].strip() for p in out["pages"])
    batches = rows_to_batches(rows, 1)
    assert len(batches) == 3 and batches[0].schema.equals(PDF_SCHEMA)


def test_chunk_preview_summarizes_rows() -> None:
    rows = [
        {
            "doc_id": "a",
            "page_count": 2,
            "chunks": [
                {"page_number": 0, "chunk_id": 0, "chunk": "x" * 100},
                {"page_number": 1, "chunk_id": 0, "chunk": "y"},
            ],
        },
        {"doc_id": "b", "page_count": 0, "chunks": []},
    ]
    out = chunk_preview(rows, prefix_len=10)
    assert out[0] == {
        "doc_id": "a",
        "page_count": 2,
        "n_chunks": 2,
        "first_chunk": "x" * 10,
    }
    assert out[1]["n_chunks"] == 0 and out[1]["first_chunk"] == ""


def test_pdf_example_spec() -> None:
    ex = pdf_example.EXAMPLE
    assert ex.name == "pdf" and ex.modality == "pdf"
    assert [s.key for s in ex.steps] == ["ingest-pdfs", "chunk-pdfs"]
    assert ex.step("chunk-pdfs").requires == "run ingest-pdfs first"
    assert not any(s.gpu for s in ex.steps)
    chunk_params = {p.name: p for p in ex.step("chunk-pdfs").params}
    assert chunk_params["chunk_size"].default == 0
    assert set(chunk_params) == {"chunk_size", "chunk_overlap"}
    assert [p.name for p in ex.step("ingest-pdfs").params] == ["pdf_dir"]
    assert "fused" in ex.description.lower() or "chaining" in ex.description.lower()
