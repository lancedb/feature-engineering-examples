"""One page per example: table status, a tab per step, and the example's data.

The step forms are generated from the step's ``Param`` spec — the same spec the
CLI options come from — and **Run** launches the step's generated CLI with the
sidebar's connection controls.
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
    field_label,
    gpu_choices,
    group_label,
    initial_text,
    nav_entry,
    requires_text,
    run_label,
    shell_line,
    step_run_key,
    step_tab_label,
    table_sources,
    text_placeholder,
    ui_text,
    zero_placeholder,
)
from fe_examples.app.runner import step_command
from fe_examples.app.widgets import (
    page_header,
    refresh_button,
    require_config,
    run_panel,
    table_viewer,
)
from fe_examples.core.config import Config
from fe_examples.core.spec import Example, Param, Step
from fe_examples.examples import all_examples


def render(example: Example) -> None:
    t, cfg = require_config()
    examples = all_examples()
    row = page_header(nav_entry(example).label)
    refresh_button(row, key=f"{example.name}.refresh")
    st.caption(f"{example.title} · {len(example.steps)} steps")
    st.markdown(example.description)

    tables = example_table_names(example, cfg.table_prefix)
    sources = table_sources(example, examples)
    present = _present(t, tables)
    st.subheader("Status", anchor=False)
    views = {v for step in example.steps for v in step.views}
    _status(t, tables, present, cfg.table_prefix, sources, views)

    st.subheader("Steps", anchor=False)
    tabs = st.tabs([step_tab_label(i, step) for i, step in enumerate(example.steps, 1)])
    for tab, step in zip(tabs, example.steps, strict=True):
        with tab:
            _step(example, step, t, cfg, examples)

    st.subheader("Data", anchor=False)
    existing = [n for n in tables if n in present]
    if not existing:
        st.info("None of this example's tables exist yet. Run step 1 first.")
        return
    name = existing[0]
    if len(existing) > 1:
        name = (
            st.segmented_control(
                "Table",
                existing,
                default=existing[0],
                format_func=lambda n: n.removeprefix(cfg.table_prefix),
                key=f"{example.name}.table",
                persist_state="session",
            )
            or existing[0]
        )
    table_viewer(name, key=f"ex.{example.name}")


def _present(t: data.Target, tables: list[str]) -> set[str]:
    try:
        prefixed, shared = data.list_tables(t.key)
    except Exception as exc:  # noqa: BLE001 - shown on the page
        st.error(f"Listing tables failed: {data.error_text(exc)}")
        return set()
    return set(prefixed) | set(shared)


def _status(
    t: data.Target,
    tables: list[str],
    present: set[str],
    prefix: str,
    sources: dict[str, str],
    views: set[str],
) -> None:
    """Each table the steps touch: does it exist, and how full is each ƒ column.

    The example's own tables come first; tables another example creates (the
    OpenAI steps read FineWeb-Edu's and Product search's) follow, marked. A
    view (``views``, unprefixed) takes its columns from its SELECT, so it has
    no ƒ columns to wait for.
    """
    rows: list[dict[str, Any]] = []

    def row(name: str, n: int | None, column: str, source: str = "", filled=None):
        short = name.removeprefix(prefix)
        if short in sources:
            short = f"{short} (from {sources[short]})"
        rows.append(
            {
                "table": short,
                "rows": f"{n:,}" if n is not None else "—",
                "computed column": column,
                "filled": filled / n if filled is not None and n else None,
                "source": source,
            }
        )

    ordered = [n for n in tables if n.removeprefix(prefix) not in sources] + [
        n for n in tables if n.removeprefix(prefix) in sources
    ]
    for name in ordered:
        if name not in present:
            row(name, None, "(not created yet)")
            continue
        try:
            status = data.table_status(t.key, name)
        except Exception as exc:  # noqa: BLE001 - one bad table, not the page
            row(name, None, data.error_text(exc))
            continue
        if not status.groups:
            view = name.removeprefix(prefix) in views
            row(name, status.rows, "(view)" if view else "(none yet)")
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
        height=38 + 35 * len(rows),
        column_config={
            "rows": st.column_config.TextColumn(alignment="right"),
            "filled": st.column_config.ProgressColumn(
                min_value=0.0, max_value=1.0, format="percent"
            ),
        },
    )


def _step(
    example: Example,
    step: Step,
    t: data.Target,
    cfg: Config,
    examples: list[Example],
) -> None:
    st.markdown(f"#### {step.title}")
    st.caption(f"Command line: `uv run {step.key}`")
    st.markdown(ui_text(step.description, example, examples, step))
    if step.requires:
        st.caption(f":material/info: {requires_text(example, step, examples)}")

    run_key = step_run_key(example, step)
    active = (latest := data.registry().latest(run_key)) is not None and not latest.done
    prefix = f"{example.name}.{step.key}"
    with st.form(key=f"form.{prefix}", border=True):
        gpu = "default"
        if step.gpu:
            labels = gpu_choices(cfg.gpu)
            gpu = (
                st.segmented_control(
                    "Worker",
                    list(GPU_CHOICES),
                    format_func=labels.get,
                    default="default",
                    key=f"{prefix}.gpu",
                    help="This step registers a model Function. The default "
                    "follows the `gpu` setting in config.yaml; GPU and CPU "
                    "override it (`--gpu` / `--no-gpu`).",
                    persist_state="session",
                )
                or "default"
            )
        values: dict[str, Any] = {}
        fields = [p for p in step.params if p.type is not bool]
        flags = [p for p in step.params if p.type is bool]
        # Row by row, so related fields stay side by side; checkboxes last.
        for group in (fields, flags):
            for start in range(0, len(group), 2):
                cols = st.columns(2)
                for col, param in zip(cols, group[start : start + 2], strict=False):
                    with col:
                        values[param.name] = _field(
                            param,
                            f"{prefix}.{param.name}",
                            ui_text(param.help, example, examples, step),
                        )
        submitted = st.form_submit_button(
            "Run", icon=":material/play_arrow:", type="primary", disabled=active
        )
    if active:
        st.caption("A run of this step is still going. Its output is below.")
    if submitted and not active:
        argv = build_argv(
            step, values, gpu=gpu, common=common_argv(t.config, t.db_uri, t.log_level)
        )
        data.registry().start(
            run_label(example, step),
            run_key,
            step_command(step.key, argv),
            shell_line(step.key, argv),
        )
        st.rerun()
    run_panel(run_key)


def _field(param: Param, key: str, help_text: str) -> Any:
    """One form widget for a ``Param``: checkbox, select, number or text."""
    label = field_label(param)
    if param.type is bool:
        return st.checkbox(
            label,
            value=bool(param.default),
            help=help_text,
            key=key,
            persist_state="session",
        )
    if param.choices is not None:
        options = list(param.choices)
        index = options.index(param.default) if param.default in options else 0
        return st.selectbox(
            label,
            options,
            index=index,
            help=help_text,
            key=key,
            persist_state="session",
        )
    if param.type in (int, float) and param.default is not None:
        cast = int if param.type is int else float
        # A number whose 0 means "the default" starts blank, showing that
        # default; blank is left off the command line.
        placeholder = zero_placeholder(param)
        return st.number_input(
            label,
            value=None if placeholder is not None else cast(param.default),
            step=1 if param.type is int else 0.5,
            min_value=cast(param.min) if param.min is not None else None,
            max_value=cast(param.max) if param.max is not None else None,
            placeholder=placeholder,
            help=help_text,
            key=key,
            persist_state="session",
        )
    initial = initial_text(param)
    return st.text_input(
        label,
        value=initial,
        help=help_text,
        placeholder=None if initial else text_placeholder(param),
        key=key,
        persist_state="session",
    )
