"""Tables: the example tables plus the shared ones, each in the table viewer."""

from __future__ import annotations

import streamlit as st

from fe_examples.app import data
from fe_examples.app.widgets import refresh_button, require_config, table_viewer


def render() -> None:
    t, cfg = require_config()
    head = st.columns([6, 1], vertical_alignment="bottom")
    head[0].title("Tables")
    with head[1]:
        refresh_button(key="tables.refresh")
    try:
        prefixed, shared = data.list_tables(t.key)
    except Exception as exc:  # noqa: BLE001 - shown on the page
        st.error(data.error_text(exc))
        return
    st.caption(
        f"{len(prefixed)} example tables (prefix `{cfg.table_prefix}`) on "
        f"`{cfg.db_uri}`" + (f" · shared: {', '.join(shared)}" if shared else "")
    )
    options = [*prefixed, *shared]
    if not options:
        st.info("No example tables on this database yet — run an ingest step.")
        return
    name = st.selectbox(
        "Table",
        options,
        format_func=lambda n: f"{n} (shared)" if n in shared else n,
        key="tables.selected",
        persist_state="session",
    )
    if name:
        table_viewer(name, key="tables")
