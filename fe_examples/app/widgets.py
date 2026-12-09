"""Streamlit components shared by the pages: run panels, the table viewer, dialogs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

from fe_examples.app import data
from fe_examples.app.model import (
    AUDIO_SAMPLE_RATE,
    audio_columns,
    caption_for,
    column_header,
    detail_text,
    display_rows,
    image_columns,
    schema_rows,
    vector_columns,
    vector_summary,
)
from fe_examples.app.runner import Run, format_duration
from fe_examples.core.config import Config

# Run/job status → badge colour. Status is the first thing you look for in a
# list of runs or jobs, so it carries the colour (as in the TUI).
STATUS_COLORS = {
    "running": "blue",
    "finished": "green",
    "failed": "red",
    "cancelled": "orange",
    "stopped": "orange",
}
STATUS_ICONS = {
    "running": ":material/progress_activity:",
    "finished": ":material/check_circle:",
    "failed": ":material/error:",
    "cancelled": ":material/cancel:",
    "stopped": ":material/stop_circle:",
}
_RUN_POLL_S = 1.0
# The newest lines, shown in place (a code block does not follow its tail).
_LOG_TAIL = 30
_ROW_LIMITS = (25, 50, 100, 250, 500)


def badge(status: str) -> None:
    st.badge(
        status,
        icon=STATUS_ICONS.get(status),
        color=STATUS_COLORS.get(status, "gray"),  # type: ignore[arg-type]
    )


def require_config() -> tuple[data.Target, Config]:
    """The sidebar's target and its config, or an error on the page and a stop."""
    t = data.target()
    cfg, err = data.config(t)
    if err or cfg is None:
        st.error(
            f"**No usable target.** {err}\n\n"
            "Set a config path or `db_uri` in the sidebar, or copy "
            "`config-example.yaml` to `config.yaml`."
        )
        st.stop()
    return t, cfg  # type: ignore[return-value]


def refresh_button(label: str = "Refresh", key: str | None = None) -> bool:
    """A refresh button that drops cached reads when pressed."""
    if st.button(label, icon=":material/refresh:", key=key):
        data.clear_reads()
        return True
    return False


# --- runs ------------------------------------------------------------------


def run_panel(run_key: str, *, empty: str = "Not run yet from this app.") -> None:
    """The latest run launched under ``run_key``, live while it is going."""
    run = data.registry().latest(run_key)
    if run is None:
        st.caption(empty)
        return
    show_run(run)


def show_run(run: Run, *, key: str = "") -> None:
    """Render a run; poll it every second (a fragment) until it ends.

    When a run this panel was watching finishes, the cached reads are dropped
    and the whole page reruns, so table status and listings show what the run
    just wrote.
    """
    live = not run.done
    view = st.fragment(_run_fragment, run_every=_RUN_POLL_S if live else None)
    view(run.id, live, key or f"run{run.id}")


def _run_fragment(run_id: int, was_live: bool, key: str) -> None:
    run = data.registry().get(run_id)
    if run is None:
        st.caption("This run was cleared.")
        return
    if was_live and run.done:
        data.clear_reads()
        st.rerun()
    head = st.columns([5, 2], vertical_alignment="center")
    with head[0]:
        cols = st.columns([1, 4], vertical_alignment="center")
        with cols[0]:
            badge(run.status)
        cols[1].markdown(
            f"**{run.label}** · run #{run.id} · {format_duration(run.duration())}"
            + (f" · exit {run.returncode}" if run.done else "")
        )
    if not run.done and head[1].button(
        "Stop", icon=":material/stop:", key=f"{key}.stop", width="stretch"
    ):
        data.registry().stop(run)
        st.rerun(scope="fragment")
    st.code(run.display, language="bash", wrap_lines=True)
    st.code(run.log(tail=_LOG_TAIL) or "(no output yet)", language=None)
    if len(run.lines) + run.dropped > _LOG_TAIL:
        with st.expander(f"Full output ({len(run.lines) + run.dropped:,} lines)"):
            full = run.log()
            st.code(full, language=None, height=480)
            st.download_button(
                "Download log",
                full,
                file_name=f"run-{run.id}-{run.label.replace(':', '-')}.log",
                icon=":material/download:",
                key=f"{key}.download",
                on_click="ignore",
            )
    if not run.done:
        st.caption(
            "Stop ends the local CLI only; a server job it started keeps running "
            "(cancel it on the Jobs page)."
        )


# --- dialogs -----------------------------------------------------------------


def confirm(
    title: str,
    question: str,
    detail: str,
    action: str,
    on_confirm: Callable[[], None],
    *,
    cancel: str = "Cancel",
    key: str,
) -> None:
    """Open an "are you sure?" dialog; ``on_confirm`` runs only on the action button.

    A dialog rather than an inline button: dropping a table, cancelling a job
    or dropping a Function version cannot be undone, so it should interrupt.
    """

    def _body() -> None:
        st.markdown(f"**{question}**")
        st.caption(detail)
        left, right = st.columns(2)
        if left.button(cancel, key=f"{key}.no", width="stretch"):
            st.rerun()
        if right.button(action, type="primary", key=f"{key}.yes", width="stretch"):
            on_confirm()
            st.rerun()

    st.dialog(title)(_body)()


# --- table viewer --------------------------------------------------------------


def table_viewer(name: str, *, key: str) -> None:
    """Browse one table: filter, sample, schema, gallery, row detail, neighbours."""
    st.fragment(_table_fragment)(name, key)


def _table_fragment(name: str, key: str) -> None:
    t = data.target()
    controls = st.columns([6, 2, 1], vertical_alignment="bottom")
    where = controls[0].text_input(
        "where",
        key=f"{key}.where",
        placeholder="SQL filter, e.g. embedding IS NULL (Enter to apply)",
        persist_state="session",
    )
    limit = controls[1].selectbox(
        "rows", _ROW_LIMITS, index=2, key=f"{key}.limit", persist_state="session"
    )
    if controls[2].button(
        "", icon=":material/refresh:", key=f"{key}.reread", help="Re-read"
    ):
        data.read_table.clear()
    try:
        view = data.read_table(t.key, name, where or None, int(limit))
    except Exception as exc:  # noqa: BLE001 - shown in place of the table
        st.error(f"**{name}**: {data.error_text(exc)}")
        return

    bits = [
        f"**{name}** — {view.total:,} rows × {len(view.schema)} cols "
        f"(showing {len(view.rows)})"
    ]
    if view.version is not None:
        bits.append(
            f"v{view.version}"
            + (f" ({view.n_versions} versions)" if view.n_versions is not None else "")
        )
    bits.append(f"{len(view.computed)} computed")
    if view.where:
        bits.append(f"where `{view.where}`")
    if view.hidden:
        bits.append(f"not read: {', '.join(view.hidden)} (blob)")
    st.markdown(" · ".join(bits))

    images = image_columns(view.columns, view.rows)
    tab_names = ["Rows", "Schema"] + (["Gallery"] if images else [])
    tabs = st.tabs(tab_names)
    with tabs[0]:
        _rows_tab(t, view, key, images)
    with tabs[1]:
        st.dataframe(
            [r.__dict__ for r in schema_rows(view.schema, view.computed)],
            hide_index=True,
            width="stretch",
        )
        st.caption("`ƒ` marks computed columns: a SQL expression or a bound Function.")
    if images:
        with tabs[2]:
            _gallery(view, images[0], key)


def _rows_tab(
    t: data.Target, view: data.TableRead, key: str, images: list[str]
) -> None:
    if not view.rows:
        st.info("No rows match." if view.where else "The table is empty.")
        return
    event = st.dataframe(
        display_rows(view.rows, view.columns, view.computed),
        hide_index=True,
        width="stretch",
        height=min(420, 38 + 35 * len(view.rows)),
        on_select="rerun",
        selection_mode="single-row",
        key=f"{key}.grid.{view.name}.{view.where}.{len(view.rows)}",
    )
    selected = list(getattr(getattr(event, "selection", None), "rows", []) or [])
    if not selected:
        st.caption(
            "Select a row to see its full values (images, audio and vectors included)."
        )
        return
    row = view.rows[selected[0]]
    _row_detail(t, view, row, key, images)


def _row_detail(
    t: data.Target,
    view: data.TableRead,
    row: dict[str, Any],
    key: str,
    images: list[str],
) -> None:
    audio = audio_columns(view.schema, view.columns, [row])
    vectors = [c for c in vector_columns(view.schema) if c in view.columns]
    with st.container(border=True):
        st.markdown(f"**Row** · {caption_for(row, view.columns) or 'selected'}")
        for column in view.columns:
            value = row.get(column)
            label = column_header(column, view.computed)
            if column in images and value is not None:
                st.markdown(f"`{label}`")
                st.image(bytes(value), width=320)
            elif column in audio and value:
                import numpy as np

                st.markdown(
                    f"`{label}` · {len(value) / AUDIO_SAMPLE_RATE:.1f}s at "
                    f"{AUDIO_SAMPLE_RATE} Hz"
                )
                st.audio(
                    np.asarray(value, dtype=np.float32), sample_rate=AUDIO_SAMPLE_RATE
                )
            elif column in vectors and value is not None:
                st.markdown(f"`{label}` · {vector_summary(value)}")
            elif isinstance(value, (dict, list)) and value:
                st.markdown(f"`{label}`")
                st.json(value, expanded=False)
            else:
                text = detail_text(value)
                if "\n" in text or len(text) > 120:
                    st.markdown(f"`{label}`")
                    st.code(text, language=None, wrap_lines=True, height="content")
                else:
                    st.markdown(f"`{label}` &nbsp; {text}")
        live_vectors = [c for c in vectors if row.get(c) is not None]
        if live_vectors:
            _neighbours(t, view, row, live_vectors, key)


def _neighbours(
    t: data.Target,
    view: data.TableRead,
    row: dict[str, Any],
    vectors: list[str],
    key: str,
) -> None:
    st.divider()
    cols = st.columns([3, 2], vertical_alignment="bottom")
    column = cols[0].selectbox("Find similar rows by", vectors, key=f"{key}.vec")
    if not cols[1].button("Nearest 5", icon=":material/near_me:", key=f"{key}.near"):
        return
    shown = [
        c
        for c in view.columns
        if c not in vectors and c not in vector_columns(view.schema)
    ]
    try:
        hits = data.similar_rows(t.key, view.name, column, list(row[column]), shown)
    except Exception as exc:  # noqa: BLE001 - shown in place of the hits
        st.error(data.error_text(exc))
        return
    images = image_columns(shown, hits)
    if images:
        st.image(
            [bytes(h[images[0]]) for h in hits if h.get(images[0]) is not None],
            caption=[
                f"{caption_for(h, shown)} · d={h.get('_distance', 0):.3f}"
                for h in hits
                if h.get(images[0]) is not None
            ],
            width=160,
        )
    st.dataframe(
        display_rows(hits, [*shown, "_distance"], view.computed),
        hide_index=True,
        width="stretch",
    )


def _gallery(view: data.TableRead, column: str, key: str) -> None:
    images = [r for r in view.rows if r.get(column) is not None]
    per_row = st.select_slider(
        "per row", (3, 4, 6, 8), value=6, key=f"{key}.per_row", persist_state="session"
    )
    st.caption(f"`{column}` of the {len(images)} rows read")
    for start in range(0, len(images), int(per_row)):
        cols = st.columns(int(per_row))
        for col, row in zip(cols, images[start : start + int(per_row)], strict=False):
            col.image(
                bytes(row[column]), caption=caption_for(row, view.columns) or None
            )
