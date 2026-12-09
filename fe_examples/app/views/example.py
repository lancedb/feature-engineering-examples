"""One page per example: pipeline status, a tab per step, and the example's data.

The step forms are generated from the step's ``Param`` spec — the same spec the
CLI options and the TUI forms come from — and **Run** launches the step's
generated CLI with the sidebar's connection controls, exactly as the TUI does.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from fe_examples.app import data
from fe_examples.app.model import (
    GPU_CHOICES,
    build_argv,
    common_argv,
    example_table_names,
    group_label,
    nav_entry,
    shell_line,
    step_run_key,
    step_tab_label,
)
from fe_examples.app.runner import step_command
from fe_examples.app.widgets import (
    refresh_button,
    require_config,
    run_panel,
    table_viewer,
)
from fe_examples.core.spec import Example, Param, Step
from fe_examples.tui.forms import initial_text


def render(example: Example) -> None:
    t, cfg = require_config()
    entry = nav_entry(example)
    head = st.columns([6, 1], vertical_alignment="bottom")
    head[0].title(entry.label)
    with head[1]:
        refresh_button(key=f"{example.name}.refresh")
    st.caption(
        f"{entry.section} · {example.title} · {len(example.steps)} steps · "
        f"`{' → '.join(s.key for s in example.steps)}`"
    )
    st.markdown(example.description)

    tables = example_table_names(example, cfg.table_prefix)
    present = _present(t, tables)
    _pipeline(t, tables, present)

    st.subheader("Steps")
    tabs = st.tabs([step_tab_label(i, step) for i, step in enumerate(example.steps, 1)])
    for tab, step in zip(tabs, example.steps, strict=True):
        with tab:
            _step(example, step, t)

    st.subheader("Data")
    existing = [n for n in tables if n in present]
    if not existing:
        st.info("None of this example's tables exist yet — run the first step.")
        return
    name = st.segmented_control(
        "Table",
        existing,
        default=existing[0],
        key=f"{example.name}.table",
        persist_state="session",
    )
    table_viewer(name or existing[0], key=f"ex.{example.name}")


def _present(t: data.Target, tables: list[str]) -> set[str]:
    try:
        prefixed, shared = data.list_tables(t.key)
    except Exception as exc:  # noqa: BLE001 - shown on the page
        st.error(f"Listing tables failed: {data.error_text(exc)}")
        return set()
    return set(prefixed) | set(shared)


def _pipeline(t: data.Target, tables: list[str], present: set[str]) -> None:
    """Each table the steps touch: does it exist, and how full is each ƒ column."""
    rows: list[dict[str, Any]] = []

    def row(name: str, n: int | None, column: str, source: str = "", filled=None):
        fraction = filled / n if filled is not None and n else None
        rows.append(
            {
                "table": name,
                "rows": n,
                "computed column": column,
                "filled": fraction,
                "filled rows": f"{filled:,}/{n:,}"
                if filled is not None and n is not None
                else "",
                "source": source,
            }
        )

    for name in tables:
        if name not in present:
            row(name, None, "(not created yet)")
            continue
        try:
            status = data.table_status(t.key, name)
        except Exception as exc:  # noqa: BLE001 - one bad table, not the page
            row(name, None, data.error_text(exc))
            continue
        if not status.groups:
            row(name, status.rows, "(none yet)")
        for group in status.groups:
            row(
                name,
                status.rows,
                f"ƒ {group_label(group.columns)}",
                group.source,
                group.filled,
            )
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        column_config={
            "rows": st.column_config.NumberColumn(format="%d"),
            "filled": st.column_config.ProgressColumn(
                min_value=0.0, max_value=1.0, format="percent"
            ),
        },
    )


def _step(example: Example, step: Step, t: data.Target) -> None:
    st.markdown(f"#### {step.title}")
    st.markdown(step.description)
    notes = []
    if step.requires:
        notes.append(f":material/info: Requires: {step.requires}.")
    if step.gpu:
        notes.append(
            ":material/memory: Model Function — the gpu choice registers it for a "
            "GPU worker (default: the config `gpu` marker)."
        )
    for note in notes:
        st.caption(note)

    run_key = step_run_key(example, step)
    active = (latest := data.registry().latest(run_key)) is not None and not latest.done
    prefix = f"{example.name}.{step.key}"
    with st.form(key=f"form.{prefix}", border=True):
        gpu = "default"
        if step.gpu:
            gpu = (
                st.segmented_control(
                    "gpu",
                    list(GPU_CHOICES),
                    format_func=GPU_CHOICES.get,
                    default="default",
                    key=f"{prefix}.gpu",
                    persist_state="session",
                )
                or "default"
            )
        values: dict[str, Any] = {}
        cols = st.columns(2)
        for i, param in enumerate(step.params):
            with cols[i % 2]:
                values[param.name] = _field(param, f"{prefix}.{param.name}")
        submitted = st.form_submit_button(
            "Run", icon=":material/play_arrow:", type="primary", disabled=active
        )
    if active:
        st.caption("A run of this step is still going — see below.")
    if submitted and not active:
        argv = build_argv(
            step, values, gpu=gpu, common=common_argv(t.config, t.db_uri, t.log_level)
        )
        data.registry().start(
            f"{example.name}:{step.key}",
            run_key,
            step_command(step.key, argv),
            shell_line(step.key, argv),
        )
        st.rerun()
    run_panel(run_key)


def _field(param: Param, key: str) -> Any:
    """One form widget for a ``Param``: checkbox, select, number or text."""
    help_text = param.help
    if param.type is bool:
        return st.checkbox(
            param.name,
            value=bool(param.default),
            help=help_text,
            key=key,
            persist_state="session",
        )
    if param.choices is not None:
        options = list(param.choices)
        index = options.index(param.default) if param.default in options else 0
        return st.selectbox(
            param.name,
            options,
            index=index,
            help=help_text,
            key=key,
            persist_state="session",
        )
    if param.type is int and param.default is not None:
        return st.number_input(
            param.name,
            value=int(param.default),
            step=1,
            min_value=int(param.min) if param.min is not None else None,
            max_value=int(param.max) if param.max is not None else None,
            help=help_text,
            key=key,
            persist_state="session",
        )
    if param.type is float and param.default is not None:
        return st.number_input(
            param.name,
            value=float(param.default),
            step=0.5,
            min_value=float(param.min) if param.min is not None else None,
            max_value=float(param.max) if param.max is not None else None,
            help=help_text,
            key=key,
            persist_state="session",
        )
    return st.text_input(
        param.name,
        value=initial_text(param),
        help=help_text,
        placeholder="(step default)" if not initial_text(param) else None,
        key=key,
        persist_state="session",
    )
