"""Runs: every step and tool this server launched, with its output."""

from __future__ import annotations

import time

import streamlit as st

from fe_examples.app import data
from fe_examples.app.runner import format_duration
from fe_examples.app.widgets import show_run


def render() -> None:
    registry = data.registry()
    head = st.columns([5, 2], vertical_alignment="bottom")
    head[0].title("Runs")
    if head[1].button("Clear finished", icon=":material/clear_all:", key="runs.clear"):
        n = registry.clear_finished()
        data.flash(f"cleared {n} finished runs" if n else "nothing to clear", "info")
        st.rerun()
    runs = registry.runs()
    st.caption(
        "Steps and tools started from this app run as subprocesses of its server, "
        "so they keep going while you browse — and are lost when the server stops."
    )
    if not runs:
        st.info("Nothing run yet. Start a step from an example page, or a tool.")
        return
    now = time.time()
    event = st.dataframe(
        [
            {
                "#": r.id,
                "run": r.label,
                "status": r.status,
                "started": time.strftime("%H:%M:%S", time.localtime(r.started)),
                "duration": format_duration(r.duration(now)),
                "exit": r.returncode,
            }
            for r in runs
        ],
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key=f"runs.grid.{len(runs)}",
    )
    rows = list(getattr(getattr(event, "selection", None), "rows", []) or [])
    run = runs[rows[0]] if rows else runs[0]
    st.subheader(f"#{run.id} {run.label}")
    show_run(run, key="runs.detail")
