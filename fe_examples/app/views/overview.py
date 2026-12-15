"""Overview: the target database and every example, with which tables exist."""

from __future__ import annotations

from collections.abc import Mapping

import streamlit as st

from fe_examples.app import data
from fe_examples.app.model import example_sections, example_table_names, table_sources
from fe_examples.app.widgets import (
    badge_markdown,
    page_header,
    refresh_button,
    require_config,
)
from fe_examples.examples import all_examples

# Every section uses the same grid, so cards are the same width on every row.
_GRID = 4


def render(example_pages: Mapping[str, st.Page]) -> None:
    t, cfg = require_config()
    examples = all_examples()
    row = page_header("LanceDB Functions")
    refresh_button(row, key="overview.refresh")
    st.markdown(
        "Ingest text, images, PDFs, audio and video into LanceDB tables, then "
        "compute feature columns with **SQL computed columns** and registered "
        "**Python Functions** that run on the cluster. Every step here runs the "
        "same generated CLI as `uv run <step>`."
    )
    st.caption(
        f"Functions register in namespace "
        f"`{'.'.join(cfg.namespace_path) or '(root)'}`. Model Functions run on "
        f"{'GPU' if cfg.gpu else 'CPU'} workers by default; the rest always run "
        "on CPU.",
        help=f"Host `{cfg.host_override}`, region `{cfg.lancedb_region}`.",
    )
    try:
        prefixed, shared = data.list_tables(t.key)
        present = set(prefixed) | set(shared)
    except Exception as exc:  # noqa: BLE001 - the cards still render
        st.error(f"Listing tables failed: {data.error_text(exc)}")
        present = set()

    active = data.registry().active()
    if active:
        with st.container(border=True):
            st.markdown(f"**{len(active)} running**")
            for run in active:
                st.markdown(
                    f"{badge_markdown(run.status)} &nbsp; {run.label} · run #{run.id}"
                )

    for section, members in example_sections(examples):
        st.subheader(section, anchor=False)
        grid = st.columns(_GRID)
        for i, (ex, entry) in enumerate(members):
            sources = table_sources(ex, examples)
            tables = [
                n
                for n in example_table_names(ex, cfg.table_prefix)
                if n.removeprefix(cfg.table_prefix) not in sources
            ]
            have = [n for n in tables if n in present]
            with grid[i % _GRID].container(border=True, height="stretch"):
                st.markdown(f"#### {entry.label}")
                st.caption(f"{ex.title} · {len(ex.steps)} steps")
                st.markdown(
                    "\n".join(f"{n}. {s.short}" for n, s in enumerate(ex.steps, 1))
                )
                st.markdown(
                    " ".join(
                        f":green-badge[{n.removeprefix(cfg.table_prefix)}]"
                        if n in present
                        else f":gray-badge[{n.removeprefix(cfg.table_prefix)}]"
                        for n in tables
                    )
                    + f"  \n{len(have)} of {len(tables)} tables created"
                )
                if sources:
                    st.caption(
                        "Reads tables from "
                        + " and ".join(sorted(set(sources.values())))
                    )
                # Push the link to the bottom, so it lines up across a row.
                st.space("stretch")
                page = example_pages.get(ex.name)
                if page is not None:
                    st.page_link(page, label=f"Open {entry.label}", icon=entry.icon)
