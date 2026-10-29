"""Load local PDF files into PyArrow record batches for ingest."""

from __future__ import annotations

import logging
from pathlib import Path

import pyarrow as pa

logger = logging.getLogger(__name__)

PDF_SCHEMA = pa.schema(
    [
        pa.field("doc_id", pa.string()),
        # Plain `binary`, not `large_binary`: large_binary is outside the
        # Function type grammar, so a `pdf_bytes: bytes` input could not bind.
        pa.field("pdf_bytes", pa.binary()),
    ]
)


def list_pdfs(pdf_dir: str | Path) -> list[Path]:
    """Sorted ``*.pdf`` files directly under ``pdf_dir`` (empty if none/missing)."""
    folder = Path(pdf_dir).expanduser()
    if not folder.is_dir():
        return []
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() == ".pdf" and not p.name.startswith(".")
    )


def load_pdf_batches(
    pdf_dir: str | Path,
    frag_size: int = 1,
) -> list[pa.RecordBatch]:
    """Read every ``*.pdf`` under ``pdf_dir`` into ``doc_id`` + ``pdf_bytes`` batches.

    Each file's stem becomes ``doc_id`` and its raw bytes ``pdf_bytes`` — the
    parameter name the ``pdf_chunks`` Function binds to. ``frag_size`` rows per
    batch; the default of 1 puts each PDF in its own fragment. Duplicate stems
    get a ``-N`` suffix so ``doc_id`` stays unique.
    """
    paths = list_pdfs(pdf_dir)
    if not paths:
        raise FileNotFoundError(f"no .pdf files in {Path(pdf_dir).expanduser()}")
    rows = []
    seen: dict[str, int] = {}
    for path in paths:
        stem = path.stem
        count = seen.get(stem, 0)
        seen[stem] = count + 1
        doc_id = stem if count == 0 else f"{stem}-{count}"
        logger.info(
            "reading %s -> doc_id %s (%d bytes)", path.name, doc_id, path.stat().st_size
        )
        rows.append({"doc_id": doc_id, "pdf_bytes": path.read_bytes()})
    return rows_to_batches(rows, frag_size)


def rows_to_batches(rows: list[dict], frag_size: int) -> list[pa.RecordBatch]:
    """Split ``doc_id``/``pdf_bytes`` rows into record batches of ``frag_size``."""
    return [
        pa.RecordBatch.from_pylist(rows[i : i + frag_size], schema=PDF_SCHEMA)
        for i in range(0, len(rows), max(1, frag_size))
    ]


def make_sample_pdf(paragraphs: list[str]) -> bytes:
    """Hand-assemble a minimal but valid PDF, one page per paragraph.

    Used when ``data/pdfs`` is empty so the example runs out of the box. Built
    with a correct xref table so pypdf parses it and extracts the text.
    """

    def _escape(text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objects: list[bytes] = []
    n_pages = max(1, len(paragraphs)) or 1
    # 1 catalog, 2 pages, 3 font, then per page: page object + content stream.
    page_ids = [4 + 2 * i for i in range(n_pages)]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i in range(n_pages):
        text = paragraphs[i] if i < len(paragraphs) else ""
        content = f"BT /F1 12 Tf 72 720 Td ({_escape(text)}) Tj ET".encode(
            "latin-1", "replace"
        )
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_ids[i] + 1} 0 R >>".encode()
        )
        objects.append(
            b"<< /Length "
            + str(len(content)).encode()
            + b" >>\nstream\n"
            + content
            + b"\nendstream"
        )
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{idx} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(out)
