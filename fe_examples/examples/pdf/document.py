"""A fused PDF page-extraction + chunking Function, and its builder.

Page extraction and chunking are naturally two chained steps
(``extract_pages(pdf_bytes) -> pages`` then ``chunk_pages(pages) -> chunks``).
Early LanceDB Functions servers blocked a Function over another Function's
column, so the two were fused into one named struct over ``pdf_bytes`` (server 1.17 allows the chain;
this one is kept):

* ``page_count`` — number of pages pypdf parsed;
* ``pages`` — ``list<struct{page_number, text}>`` (0-based page numbers);
* ``chunks`` — ``list<struct{page_number, chunk_id, chunk}>``, overlapping
  windows from LangChain's ``RecursiveCharacterTextSplitter``; ``chunk_id``
  restarts at 0 on every page.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from lancedb import function

from fe_examples.core.functions import DEFAULT_WORKER_ENV
from fe_examples.core.package_specs import pdf_pip
from fe_examples.core.types import (
    input_schema,
    list_of_struct,
    nullable_input,
    struct_out,
)

CHUNK_SIZE = 2048
CHUNK_OVERLAP = 200

# Result fields of the named-struct output; the step expands them into sibling
# columns of the same names.
CHUNK_FIELDS = ("page_count", "pages", "chunks")


class pdf_chunks:
    """Extract pages and overlapping chunks. NULL or invalid PDFs yield empty lists."""

    def __init__(
        self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def __call__(self, pdf_bytes: bytes) -> dict:
        from io import BytesIO

        empty = {"page_count": 0, "pages": [], "chunks": []}
        if pdf_bytes is None:
            return empty
        try:
            from pypdf import PdfReader

            reader = PdfReader(BytesIO(bytes(pdf_bytes)))
            pages = []
            for number, page in enumerate(reader.pages):
                try:
                    text = page.extract_text() or ""
                except Exception:  # noqa: BLE001 - a broken page is data, not a job failure
                    text = ""
                pages.append({"page_number": int(number), "text": str(text)})
        except Exception:  # noqa: BLE001 - an unparseable PDF is data, not a job failure
            return empty

        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
        )
        chunks = []
        for page in pages:
            for chunk_id, piece in enumerate(splitter.split_text(page["text"])):
                chunks.append(
                    {
                        "page_number": page["page_number"],
                        "chunk_id": int(chunk_id),
                        "chunk": str(piece),
                    }
                )
        return {"page_count": len(pages), "pages": pages, "chunks": chunks}


def pdf_chunks_initialization(
    *, chunk_size: int = 0, chunk_overlap: int = 0
) -> dict[str, int]:
    """Validate the effective window before binding. CLI zero selects the default."""
    size = int(chunk_size) or CHUNK_SIZE
    overlap = int(chunk_overlap) or CHUNK_OVERLAP
    if overlap >= size:
        raise ValueError(
            f"chunk overlap {overlap} must be smaller than the chunk size {size} "
            f"(0 means the default, {CHUNK_SIZE} and {CHUNK_OVERLAP}): lower "
            "--chunk-overlap"
        )
    return {"chunk_size": size, "chunk_overlap": overlap}


def build_pdf_chunks_udf(cfg: Any):
    """Register one definition for every choice of chunk size and overlap."""
    return function(
        name=cfg.function("pdf_chunks"),
        input_schema=input_schema(nullable_input("pdf_bytes", pa.binary())),
        output_schema=struct_out(
            page_count=pa.int32(),
            pages=list_of_struct("pages", page_number=pa.int32(), text=pa.string()),
            chunks=list_of_struct(
                "chunks",
                page_number=pa.int32(),
                chunk_id=pa.int32(),
                chunk=pa.string(),
            ),
        ),
        pip=pdf_pip(),
        env=DEFAULT_WORKER_ENV,
        gpu=False,  # CPU work: never takes the config's GPU marker
    )(pdf_chunks)
