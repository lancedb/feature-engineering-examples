"""Tools: Cleanup (the ops CLI, run like a step) and Delete table.

One page each (Stats, a viewer, has its own module and sits under Browse).
Cleanup drops every example table, so it lists its targets and asks first, then
runs ``cleanup --yes``. Delete table drops one table, checked against a fresh
read of the database (never the listing on screen) and confirmed in a dialog.
"""

from __future__ import annotations

import streamlit as st

from fe_examples.app import data
from fe_examples.app.model import (
    common_argv,
    plural,
    shell_line,
    tool_label,
    tool_run_key,
)
from fe_examples.app.runner import tool_command
from fe_examples.app.widgets import confirm, page_header, require_config, run_panel
from fe_examples.core.tables import is_protected

_NONCE = "delete.nonce"


def start_tool(name: str, extra: list[str]) -> None:
    t = data.target()
    argv = [*extra, *common_argv(t.config, t.db_uri, t.log_level)]
    data.registry().start(
        tool_label(name),
        tool_run_key(name),
        tool_command(name, argv),
        shell_line(name, argv),
    )


def tool_busy(name: str) -> bool:
    run = data.registry().latest(tool_run_key(name))
    return run is not None and not run.done


# --- cleanup -------------------------------------------------------------------


def cleanup() -> None:
    t, cfg = require_config()
    page_header("Cleanup")
    st.markdown(
        f"Drop **every** example table (prefix `{cfg.table_prefix}`) on "
        f"`{cfg.db_uri}`. The shared `fineweb_edu` is never touched. "
        "**Dry run** lists what would be dropped. **Cleanup** asks first, then "
        "runs `uv run cleanup --yes`."
    )
    functions = st.checkbox(
        "Also drop the example Functions (`--functions`)",
        key="cleanup.functions",
        persist_state="session",
        help=f"Every catalog entry in namespace "
        f"`{'.'.join(cfg.namespace_path) or '(root)'}`.",
    )
    extra = ["--functions"] if functions else []
    busy = tool_busy("cleanup")
    buttons = st.container(horizontal=True)
    if buttons.button(
        "Dry run",
        icon=":material/list:",
        type="primary",
        disabled=busy,
        width="content",
    ):
        start_tool("cleanup", ["--dry-run", *extra])
        st.rerun()
    if buttons.button(
        "Cleanup",
        icon=":material/delete_sweep:",
        disabled=busy,
        width="content",
    ):
        try:
            targets = data.deletable(t.key)
        except Exception as exc:  # noqa: BLE001 - shown on the page
            st.error(data.error_text(exc))
            targets = None
        if targets is not None:
            listing = ", ".join(targets) if targets else "(no tables)"
            confirm(
                "Cleanup",
                f"Drop {plural(len(targets), 'example table')} on {cfg.db_uri}?",
                f"{listing}."
                + (" Also every example Function version." if functions else "")
                + " This cannot be undone.",
                "Cleanup",
                lambda: start_tool("cleanup", ["--yes", *extra]),
                key="cleanup.confirm",
            )
    run_panel(tool_run_key("cleanup"))


# --- delete table ----------------------------------------------------------------


def delete_table() -> None:
    t, cfg = require_config()
    page_header("Delete table")
    st.markdown(
        f"Drop one example table (prefix `{cfg.table_prefix}`). Shared tables are "
        "refused, and the name is checked against the database before you "
        "confirm."
    )
    try:
        names = data.deletable(t.key)
    except Exception as exc:  # noqa: BLE001 - shown on the page
        st.error(data.error_text(exc))
        return
    if not names:
        st.info("No deletable example tables on this database.")
    # A new key after each drop empties the control: the dropped name is gone.
    nonce = st.session_state.get(_NONCE, 0)
    picked = st.selectbox(
        "Table",
        names,
        index=None,
        placeholder=f"Pick one of {plural(len(names), 'example table')}, or type a name",
        accept_new_options=True,
        key=f"delete.pick.{nonce}",
        width=480,
    )
    name = (picked or "").strip()
    if not st.button(
        "Delete", icon=":material/delete:", type="primary", disabled=not name
    ):
        return
    problem = _refusal(name, cfg.table_prefix, names)
    if problem:
        st.error(problem)
        return
    confirm(
        "Delete table",
        f"Are you sure you want to delete {name}?",
        "This permanently drops the table and every row in it.",
        "Delete",
        lambda: _drop(name),
        key=f"delete.confirm.{name}",
    )


def _refusal(name: str, prefix: str, names: list[str]) -> str | None:
    """Why ``name`` may not be dropped, or ``None``."""
    if is_protected(name):
        return f"{name} is a shared table, so it can't be deleted."
    if not name.startswith(prefix):
        return (
            f"{name} is not an example table (prefix {prefix!r}), so it can't be "
            "deleted here."
        )
    if name not in names:
        return f"No table named {name!r} on this database."
    return None


def _drop(name: str) -> None:
    try:
        data.drop_table(data.target().key, name)
    except Exception as exc:  # noqa: BLE001 - reported on the page
        data.flash(f"{name}: {data.error_text(exc)}", "error")
        return
    data.flash(f"Dropped {name}.")
    st.session_state[_NONCE] = st.session_state.get(_NONCE, 0) + 1
