"""Tools: Stats and Cleanup (the ops CLIs, run like a step) and Delete table.

The TUI's Tools section, one page each. Stats is read-only. Cleanup drops every
example table, so it lists its targets and asks first, then runs
``cleanup --yes``. Delete table drops one table, checked against a fresh read
of the database (never the listing on screen) and confirmed in a dialog.
"""

from __future__ import annotations

import streamlit as st

from fe_examples.app import data
from fe_examples.app.model import common_argv, shell_line, tool_run_key
from fe_examples.app.runner import tool_command
from fe_examples.app.widgets import confirm, require_config, run_panel
from fe_examples.core.tables import is_protected

_NONCE = "delete.nonce"


def _start_tool(name: str, extra: list[str]) -> None:
    t = data.target()
    argv = [*extra, *common_argv(t.config, t.db_uri, t.log_level)]
    data.registry().start(
        name, tool_run_key(name), tool_command(name, argv), shell_line(name, argv)
    )


def _busy(name: str) -> bool:
    run = data.registry().latest(tool_run_key(name))
    return run is not None and not run.done


# --- stats -------------------------------------------------------------------


def stats() -> None:
    require_config()
    st.title("Stats")
    st.markdown(
        "Summarize every example table: rows, version, schema with `ƒ` markers on "
        "computed columns, how many rows each has filled, and a few samples. "
        "Read-only — runs `uv run stats`."
    )
    with st.form("stats.form"):
        cols = st.columns(2)
        sample = cols[0].number_input(
            "sample",
            value=5,
            min_value=0,
            step=1,
            help="Rows to sample per table (0 to skip).",
        )
        all_tables = cols[1].checkbox(
            "all tables", help="Also summarize the shared tables (fineweb_edu)."
        )
        busy = _busy("stats")
        go = st.form_submit_button(
            "Run", icon=":material/play_arrow:", type="primary", disabled=busy
        )
    if go and not busy:
        _start_tool(
            "stats",
            ["--sample", str(int(sample))] + (["--all-tables"] if all_tables else []),
        )
        st.rerun()
    run_panel(tool_run_key("stats"))


# --- cleanup -------------------------------------------------------------------


def cleanup() -> None:
    t, cfg = require_config()
    st.title("Cleanup")
    st.markdown(
        f"Drop **every** example table (prefix `{cfg.table_prefix}`) on "
        f"`{cfg.db_uri}`. The shared `fineweb_edu` is never touched. "
        "**Dry run** lists the targets; **Cleanup** asks first, then runs "
        "`uv run cleanup --yes`."
    )
    functions = st.checkbox(
        "Also drop the example Functions (`--functions`)",
        key="cleanup.functions",
        persist_state="session",
        help=f"Every catalog entry in namespace "
        f"`{'.'.join(cfg.namespace_path) or '(root)'}`.",
    )
    extra = ["--functions"] if functions else []
    busy = _busy("cleanup")
    cols = st.columns([1, 1, 4])
    if cols[0].button(
        "Dry run", icon=":material/list:", disabled=busy, width="stretch"
    ):
        _start_tool("cleanup", ["--dry-run", *extra])
        st.rerun()
    if cols[1].button(
        "Cleanup",
        icon=":material/delete_sweep:",
        type="primary",
        disabled=busy,
        width="stretch",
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
                f"Drop {len(targets)} example tables on {cfg.db_uri}?",
                f"{listing}."
                + (" Also every example Function version." if functions else "")
                + " This cannot be undone.",
                "Cleanup",
                lambda: _start_tool("cleanup", ["--yes", *extra]),
                key="cleanup.confirm",
            )
    run_panel(tool_run_key("cleanup"))


# --- delete table ----------------------------------------------------------------


def delete_table() -> None:
    t, cfg = require_config()
    st.title("Delete table")
    st.markdown(
        f"Drop one example table (prefix `{cfg.table_prefix}`). Shared tables are "
        "refused; the name is checked against the database before the "
        "confirmation."
    )
    try:
        names = data.deletable(t.key)
    except Exception as exc:  # noqa: BLE001 - shown on the page
        st.error(data.error_text(exc))
        return
    if not names:
        st.info("No deletable example tables on this database.")
    # A new key after each drop empties both controls: the dropped name is gone.
    nonce = st.session_state.get(_NONCE, 0)
    picked = st.selectbox(
        f"{len(names)} example tables",
        names,
        index=None,
        placeholder="pick a table, or type one below",
        key=f"delete.pick.{nonce}",
    )
    typed = st.text_input("…or its name", key=f"delete.typed.{nonce}")
    name = (typed or picked or "").strip()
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
        return f"{name} is a shared table — it can't be deleted."
    if not name.startswith(prefix):
        return (
            f"{name} is not an example table (prefix {prefix!r}); refusing to drop it."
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
    data.flash(f"dropped {name}")
    st.session_state[_NONCE] = st.session_state.get(_NONCE, 0) + 1
