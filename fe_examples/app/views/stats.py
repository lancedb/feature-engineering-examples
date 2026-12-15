"""Stats: every example table at a glance, then one table in depth.

Read straight from the database, cached like every other read (Refresh rereads):
headline numbers, one row per table with how far its computed columns are
filled, and for the selected table its fill progress per computed column,
schema, vector norms and a few sample rows. The same report as text, ``uv run
stats``, is in an expander at the bottom.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from fe_examples.app import data
from fe_examples.app.model import (
    display_rows,
    fill_fraction,
    fill_state,
    group_label,
    schema_rows,
    tool_run_key,
    vector_columns,
    vector_norms,
    view_tables,
)
from fe_examples.app.views.tools import start_tool, tool_busy
from fe_examples.app.widgets import (
    page_header,
    refresh_button,
    require_config,
    run_panel,
)
from fe_examples.examples import all_examples

_NONCE = "stats.nonce"
_STATE_BADGES = {
    "filled": ":green-badge[:material/check: filled]",
    "filling": ":orange-badge[:material/hourglass_top: filling]",
    "no ƒ columns": ":gray-badge[no ƒ columns]",
    "view": ":gray-badge[:material/visibility: view]",
    "empty": ":gray-badge[empty]",
    "unknown": ":gray-badge[unknown]",
}


def render() -> None:
    t, cfg = require_config()
    refresh_button(page_header("Stats"), key="stats.refresh", on_refresh=_reread)
    try:
        prefixed, shared = data.list_tables(t.key)
    except Exception as exc:  # noqa: BLE001 - shown on the page
        st.error(f"Listing tables failed: {data.error_text(exc)}")
        return
    with_shared = bool(shared) and st.toggle(
        "Include shared tables",
        key="stats.shared",
        persist_state="session",
        help="Also summarize the shared tables the examples read: "
        + ", ".join(shared)
        + ".",
    )
    names = prefixed + (shared if with_shared else [])
    if not names:
        st.info(
            f"No example tables (prefix `{cfg.table_prefix}`) on `{cfg.db_uri}` "
            "yet. Run an example's step 1."
        )
        _command_line()
        return
    views = {f"{cfg.table_prefix}{v}" for v in view_tables(all_examples())}

    statuses: list[data.TableStatus] = []
    with st.spinner(f"Reading {len(names)} tables…"):
        for name in names:
            try:
                statuses.append(data.table_status(t.key, name))
            except Exception as exc:  # noqa: BLE001 - one bad table, not the page
                st.warning(f"`{name}`: {data.error_text(exc)}")

    _headline(statuses, cfg.db_uri)
    selected = _summary(statuses, cfg.table_prefix, set(shared), with_shared, views)
    if selected is None:
        st.caption(
            "Select a table to see its fill progress, schema, vectors and sample rows."
        )
    else:
        _table_detail(t, selected, cfg.table_prefix, selected.name in views)
    _command_line()


def _reread() -> None:
    data.clear_reads()
    # A new grid key drops the selection, which may point at another row now.
    st.session_state[_NONCE] = st.session_state.get(_NONCE, 0) + 1


def _short(name: str, prefix: str, shared: set[str]) -> str:
    return f"{name} (shared)" if name in shared else name.removeprefix(prefix)


def _headline(statuses: list[data.TableStatus], db_uri: str) -> None:
    rows = sum(s.rows for s in statuses)
    computed = sum(s.n_computed for s in statuses)
    groups = [(s.rows, g) for s in statuses for g in s.groups if g.filled is not None]
    cells = sum(n for n, _ in groups)
    filled = sum(g.filled for _, g in groups)
    cols = st.columns(4, border=True)
    cols[0].metric("Tables", len(statuses), help=f"On `{db_uri}`.")
    cols[1].metric("Rows", f"{rows:,}")
    cols[2].metric(
        "Computed columns",
        computed,
        help="SQL and Function columns, counted per column.",
    )
    cols[3].metric(
        "Filled",
        f"{filled / cells:.0%}" if cells else "—",
        help="Computed cells filled, across every table (a refresh fills NULLs).",
    )


def _summary(
    statuses: list[data.TableStatus],
    prefix: str,
    shared: set[str],
    with_shared: bool,
    views: set[str],
) -> data.TableStatus | None:
    """One row per table; returns the selected one."""
    rows: list[dict[str, Any]] = []
    for s in statuses:
        rows.append(
            {
                "table": _short(s.name, prefix, shared),
                "rows": s.rows,
                "version": f"v{s.version}" if s.version is not None else "",
                "columns": s.n_columns,
                "ƒ columns": s.n_computed,
                "filled": fill_fraction(s.rows, s.groups),
                "state": fill_state(s.rows, s.groups, view=s.name in views),
            }
        )
    event = st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        height=min(420, 38 + 35 * len(rows)),
        column_config={
            "rows": st.column_config.NumberColumn(format="localized"),
            "filled": st.column_config.ProgressColumn(
                min_value=0.0, max_value=1.0, format="percent"
            ),
        },
        on_select="rerun",
        selection_mode="single-row",
        key=f"stats.grid.{st.session_state.get(_NONCE, 0)}.{with_shared}",
    )
    picked = list(getattr(getattr(event, "selection", None), "rows", []) or [])
    return statuses[picked[0]] if picked else None


def _table_detail(
    t: data.Target, s: data.TableStatus, prefix: str, is_view: bool = False
) -> None:
    with st.container(border=True):
        state = fill_state(s.rows, s.groups, view=is_view)
        st.subheader(s.name, anchor=False)
        st.markdown(_STATE_BADGES.get(state, ""))
        cols = st.columns(4)
        cols[0].metric("Rows", f"{s.rows:,}")
        cols[1].metric(
            "Version",
            f"v{s.version}" if s.version is not None else "—",
            help=f"{s.n_versions} versions" if s.n_versions is not None else None,
        )
        cols[2].metric("Columns", s.n_columns)
        cols[3].metric("ƒ columns", s.n_computed)

        st.markdown("**Computed columns**")
        if not s.groups and is_view:
            st.caption("None: a view's columns come from its SELECT.")
        elif not s.groups:
            st.caption("None yet. A feature step adds them.")
        for g in s.groups:
            label = f"ƒ {group_label(g.columns)} ← {g.source}"
            if g.filled is None or not s.rows:
                st.progress(0.0, text=f"{label} · count unavailable")
                continue
            st.progress(
                min(1.0, g.filled / s.rows), text=f"{label} · {g.filled:,}/{s.rows:,}"
            )

        try:
            view = data.read_table(t.key, s.name, limit=5)
        except Exception as exc:  # noqa: BLE001 - shown in place
            st.error(f"Reading `{s.name}` failed: {data.error_text(exc)}")
            return
        left, right = st.columns(2, gap="medium")
        with left:
            st.markdown("**Schema**")
            st.table(
                [
                    {
                        "column": f"ƒ {r.column}" if r.computed else r.column,
                        "type": r.type,
                        "computed": r.computed,
                        "from": r.source,
                    }
                    for r in schema_rows(view.schema, view.computed)
                ],
                hide_index=True,
                border="horizontal",
            )
        with right:
            vectors = [c for c in vector_columns(view.schema) if c in view.columns]
            if vectors:
                st.markdown("**Vectors** (sampled rows)")
                st.table(
                    [vector_norms(view.rows, c) for c in vectors],
                    hide_index=True,
                    border="horizontal",
                )
            st.markdown(f"**Sample** (first {len(view.rows)} of {view.total:,})")
            if view.rows:
                shown = [c for c in view.columns if c not in vectors]
                st.dataframe(
                    display_rows(view.rows, shown, view.computed),
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.caption("No rows yet.")
            if view.hidden:
                st.caption(
                    "Blob columns not read: " + ", ".join(f"`{c}`" for c in view.hidden)
                )
        st.caption(
            "Every row, the image gallery and nearest neighbours are on **Browse → "
            f"Tables** (`{s.name}`)."
        )


def _command_line() -> None:
    with st.expander("Command line: `uv run stats`"):
        st.caption(
            "The same report as text, from the stats CLI, with a few more samplers "
            "(id values, text previews)."
        )
        with st.form("stats.form"):
            cols = st.columns(2)
            sample = cols[0].number_input(
                "Rows to sample",
                value=5,
                min_value=0,
                step=1,
                help="Rows to sample per table (0 to skip).",
            )
            all_tables = cols[1].checkbox(
                "Include shared tables",
                help="Also summarize the shared tables (fineweb_edu).",
            )
            busy = tool_busy("stats")
            go = st.form_submit_button(
                "Run", icon=":material/play_arrow:", type="primary", disabled=busy
            )
        if go and not busy:
            start_tool(
                "stats",
                ["--sample", str(int(sample))]
                + (["--all-tables"] if all_tables else []),
            )
            st.rerun()
        run_panel(tool_run_key("stats"))
