"""PDF chunk-extraction pipeline — a self-contained example.

Load local PDFs (or three synthetic ones), then compute per-page text and
overlapping text chunks with one fused Function. Geneva chained two UDFs
(``extract_pages`` then ``chunk_pages`` over its output); Feature Engineering V2
blocks a Function over another Function's column, so both stages live in a
single named-struct Function whose ``pages`` and ``chunks`` fields are
``list<struct>`` columns.
"""

from __future__ import annotations

from fe_examples.core.spec import COMMON_HELP, Example, Step, params_from_signature
from fe_examples.examples.pdf import chunk, ingest

_HELP = COMMON_HELP | {
    "pdf_dir": "Local directory of *.pdf files (empty = three synthetic docs).",
    "chunk_size": "Characters per chunk (0 = the default, 2048).",
    "chunk_overlap": "Characters of overlap between chunks (0 = the default, 200).",
}

INGEST = Step(
    key="ingest-pdfs",
    title="Ingest PDFs",
    description=(
        "Load every `*.pdf` under `--pdf-dir` into a `pdfs` table (`doc_id` + "
        "`pdf_bytes` as plain binary). If the directory has no PDFs, three short "
        "synthetic documents are generated so the example runs out of the box."
    ),
    run=ingest.run,
    tables=(ingest.TABLE,),
    params=params_from_signature(ingest.run, help=_HELP),
)

CHUNK = Step(
    key="chunk-pdfs",
    title="Extract pages + chunks",
    description=(
        "Register the fused `pdf_chunks` Function (pypdf + LangChain's "
        "RecursiveCharacterTextSplitter) and expand its struct into sibling "
        "columns `page_count`, `pages` (list<struct{page_number, text}>) and "
        "`chunks` (list<struct{page_number, chunk_id, chunk}>). Fused because a "
        "Function cannot read another Function's column."
    ),
    run=chunk.run,
    requires="run ingest-pdfs first",
    tables=(ingest.TABLE,),
    params=params_from_signature(
        chunk.run,
        help=_HELP,
        bounds={"chunk_size": (0, None), "chunk_overlap": (0, None)},
    ),
)

EXAMPLE = Example(
    name="pdf",
    title="PDF chunk-extraction pipeline",
    description=(
        "Load your own PDFs (or synthetic ones), then extract per-page text and "
        "overlapping chunks with one fused Function — Function→Function "
        "chaining is blocked, so extraction and chunking share a single "
        "struct output with two `list<struct>` fields.\n\n"
        "Order: **ingest-pdfs → chunk-pdfs**."
    ),
    modality="pdf",
    steps=(INGEST, CHUNK),
)
