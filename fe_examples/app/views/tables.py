"""Tables: the example tables plus the shared ones, each in the table viewer."""

from __future__ import annotations

import streamlit as st

from fe_examples.app import data
from fe_examples.app.model import plural
from fe_examples.app.widgets import (
    page_header,
    refresh_button,
    require_config,
    table_viewer,
)


def render() -> None:
    t, cfg = require_config()
    row = page_header("Tables")
    refresh_button(row, key="tables.refresh")
    try:
        prefixed, shared = data.list_tables(t.key)
    except Exception as exc:  # noqa: BLE001 - shown on the page
        st.error(data.error_text(exc))
        return
    st.caption(
        f"{plural(len(prefixed), 'example table')} (prefix `{cfg.table_prefix}`) "
        f"on `{cfg.db_uri}`" + (f" · shared: {', '.join(shared)}" if shared else "")
    )
    options = [*prefixed, *shared]
    if not options:
        st.info("No example tables on this database yet. Run an example's step 1.")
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
