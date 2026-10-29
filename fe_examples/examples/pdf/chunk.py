"""Step: expand the fused ``pdf_chunks`` Function into sibling columns."""

from __future__ import annotations

import logging
from datetime import timedelta

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples.pdf.document import CHUNK_FIELDS, build_pdf_chunks_udf

logger = logging.getLogger(__name__)


def chunk_preview(rows: list[dict], prefix_len: int = 60) -> list[dict]:
    """Per-doc summary rows: page count, number of chunks, first chunk prefix."""
    out = []
    for r in rows:
        chunks = r.get("chunks")
        if not isinstance(chunks, list):
            chunks = []
        first = (
            chunks[0].get("chunk", "") if chunks and isinstance(chunks[0], dict) else ""
        )
        out.append(
            {
                "doc_id": r.get("doc_id"),
                "page_count": r.get("page_count"),
                "n_chunks": len(chunks),
                "first_chunk": str(first)[:prefix_len],
            }
        )
    return out


def run(
    cfg: Config,
    *,
    table_name: str = "pdfs",
    input_column: str = "pdf_bytes",
    chunk_size: int = 0,
    chunk_overlap: int = 0,
    register_timeout_min: int = 30,
    refresh_timeout_min: int = 60,
    poll_s: float = 5.0,
) -> None:
    conn = connect(cfg)
    target = cfg.table(table_name)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=build_pdf_chunks_udf(
            cfg, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        ),
        inputs={"pdf_bytes": input_column},
        output={f: f for f in CHUNK_FIELDS},
        register_timeout=timedelta(minutes=register_timeout_min),
        refresh_timeout=timedelta(minutes=refresh_timeout_min),
        poll_s=poll_s,
    )
    logger.info("done: %s", out.summary())
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    rows = table.search().select(["doc_id", "page_count", "chunks"]).limit(5).to_list()
    logger.info("sample:\n%s", format_sample(chunk_preview(rows)))
