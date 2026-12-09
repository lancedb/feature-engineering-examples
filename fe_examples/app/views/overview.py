"""Overview: the target database and every example, with which tables exist."""

from __future__ import annotations

from collections.abc import Mapping

import streamlit as st

from fe_examples.app import data
from fe_examples.app.model import example_sections, example_table_names
from fe_examples.app.widgets import badge, refresh_button, require_config
from fe_examples.examples import all_examples


def render(example_pages: Mapping[str, st.Page]) -> None:
    t, cfg = require_config()
    head = st.columns([6, 1], vertical_alignment="bottom")
    head[0].title("Feature Engineering V2 examples")
    with head[1]:
        refresh_button(key="overview.refresh")
    st.markdown(
        "Ingest text, images, PDFs, audio and video into LanceDB tables, then "
        "compute feature columns with **SQL computed columns** and registered "
        "**Python Functions** that run on the cluster. Every step here runs the "
        "same generated CLI as `uv run <step>` and the TUI."
    )
    st.caption(
        f"Target `{cfg.db_uri}` via `{cfg.host_override}` ({cfg.lancedb_region}) · "
        f"table prefix `{cfg.table_prefix}` · Function namespace "
        f"`{'.'.join(cfg.namespace_path) or '(root)'}` · default worker: "
        f"{'GPU' if cfg.gpu else 'CPU'}"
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
                cols = st.columns([1, 6], vertical_alignment="center")
                with cols[0]:
                    badge(run.status)
                cols[1].markdown(f"{run.label} · run #{run.id}")

    for section, members in example_sections(all_examples()):
        st.subheader(section)
        grid = st.columns(4 if len(members) > 3 else 3)
        for i, (ex, entry) in enumerate(members):
            tables = example_table_names(ex, cfg.table_prefix)
            have = [n for n in tables if n in present]
            with grid[i % len(grid)].container(border=True, height="stretch"):
                st.markdown(f"#### {entry.label}")
                st.caption(f"{ex.title} · {len(ex.steps)} steps")
                st.markdown(" → ".join(f"`{s.key}`" for s in ex.steps))
                st.markdown(
                    " ".join(
                        f":green-badge[{n.removeprefix(cfg.table_prefix)}]"
                        if n in present
                        else f":gray-badge[{n.removeprefix(cfg.table_prefix)}]"
                        for n in tables
                    )
                    + f"  \n{len(have)}/{len(tables)} tables created"
                )
                page = example_pages.get(ex.name)
                if page is not None:
                    st.page_link(page, label=f"Open {entry.label}", icon=entry.icon)
