"""Step: load local PDFs (or synthetic ones) into a prefixed ``pdfs`` table."""

from __future__ import annotations

import logging

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.tables import write_table
from fe_examples.core.utils.pdfs import (
    list_pdfs,
    load_pdf_batches,
    make_sample_pdf,
    rows_to_batches,
)

logger = logging.getLogger(__name__)

# Used when --pdf-dir holds no *.pdf files, so the example runs out of the box.
# One page per paragraph; plain ASCII so the hand-built PDF extracts cleanly.
SAMPLE_DOCS: dict[str, list[str]] = {
    "lancedb-overview": [
        "LanceDB is a database for multimodal AI. Tables hold vectors, text, "
        "images and other binary data side by side in the Lance columnar format, "
        "and every table is versioned so a write never destroys what came before.",
        "Queries combine vector search, full-text search and SQL filters in one "
        "call. Indexes are built per column and refreshed incrementally as new "
        "fragments land, which keeps large tables searchable while they grow.",
        "LanceDB Enterprise adds a managed control plane: remote tables, jobs and "
        "a Function catalog so compute can run next to the data.",
    ],
    "feature-engineering": [
        "Feature engineering turns raw rows into model-ready columns. In LanceDB "
        "a feature is a computed column: either a SQL expression evaluated by "
        "DataFusion, or a registered Python Function bound to input columns.",
        "A Function is plain Python source shipped to the cluster with a pinned "
        "package list. The server bakes an environment once, then refresh jobs "
        "compute only the rows whose value is still NULL, so re-running is cheap.",
        "Because outputs are typed Arrow columns, a struct result can expand into "
        "sibling columns and a list result can hold every chunk of a document.",
    ],
    "pdf-chunking": [
        "Retrieval systems rarely index whole documents. They split each page "
        "into overlapping windows so an embedding sees a coherent passage, and "
        "keep the page number with every chunk for citation.",
        "This example fuses extraction and chunking into one Function: pypdf reads "
        "the page text and a recursive character splitter cuts it into windows of "
        "about two thousand characters with a two hundred character overlap.",
    ],
}


def synthetic_pdf_rows() -> list[dict]:
    """``doc_id`` + ``pdf_bytes`` rows built from :data:`SAMPLE_DOCS`."""
    return [
        {"doc_id": doc_id, "pdf_bytes": make_sample_pdf(paragraphs)}
        for doc_id, paragraphs in SAMPLE_DOCS.items()
    ]


def run(
    cfg: Config,
    *,
    table_name: str = "pdfs",
    pdf_dir: str = "./data/pdfs",
    frag_size: int = 1,
    overwrite: bool = True,
    table_write_retries: int = 5,
    table_write_retry_sleep_s: float = 2.0,
) -> None:
    """Write every ``*.pdf`` under ``pdf_dir`` (or three synthetic docs) to the table."""
    conn = connect(cfg)
    target = cfg.table(table_name)
    if list_pdfs(pdf_dir):
        logger.info("loading PDFs from %s -> %s", pdf_dir, target)
        batches = load_pdf_batches(pdf_dir, frag_size=frag_size)
    else:
        logger.info(
            "no *.pdf files in %s; writing %d synthetic documents to %s",
            pdf_dir,
            len(SAMPLE_DOCS),
            target,
        )
        batches = rows_to_batches(synthetic_pdf_rows(), frag_size)
    table = write_table(
        conn,
        target,
        batches,
        overwrite=overwrite,
        retries=table_write_retries,
        sleep_s=table_write_retry_sleep_s,
    )
    table.checkout_latest()
    logger.info("%s has %d rows", target, table.count_rows())
    rows = table.search().select(["doc_id", "pdf_bytes"]).limit(5).to_list()
    logger.info("sample:\n%s", format_sample(rows))
