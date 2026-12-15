"""Jobs: every server-side job, newest first; one job's record, followed live.

The same reads as the ``jobs`` CLI: ``list_jobs``
for the listing (every state — in a browser the interesting job is usually the
one that already finished or failed) and ``open_job`` + ``events()`` for one
record. **Follow** re-reads a running job every few seconds, as ``jobs tail``
does; **Cancel job** asks first.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from fe_examples.app import data
from fe_examples.app.model import humanize
from fe_examples.app.widgets import (
    badge,
    confirm,
    page_header,
    refresh_button,
    require_config,
    status_color,
)
from fe_examples.core.jobs import ALL_STATUSES

_FOLLOW_S = 3.0
_NONCE = "jobs.nonce"


def render() -> None:
    t, cfg = require_config()
    refresh_button(page_header("Jobs"), key="jobs.refresh", on_refresh=_reread)
    filters = st.columns([2, 3, 3, 3], vertical_alignment="bottom")
    limit = filters[0].selectbox(
        "Show newest",
        data.JOB_LIMITS,
        key="jobs.limit",
        persist_state="session",
        help="How many of the newest jobs to read. The listing is paginated; "
        "on a busy cluster reading the whole history takes minutes.",
    )
    try:
        jobs = data.list_jobs(t.key, int(limit or data.JOB_LIMITS[0]))
    except Exception as exc:  # noqa: BLE001 - shown on the page
        st.error(data.error_text(exc))
        return

    counts: dict[str, int] = {}
    for job in jobs:
        counts[job.status] = counts.get(job.status, 0) + 1
    statuses = filters[1].multiselect(
        "Status", ALL_STATUSES, key="jobs.status", persist_state="session"
    )
    # A shared cluster runs its own jobs too (exports, archives, cleanups); by
    # default only the jobs on this repo's tables are listed.
    mine = filters[3].toggle(
        "Example tables only",
        value=True,
        key="jobs.mine",
        persist_state="session",
        help=f"Only jobs on tables with the prefix `{cfg.table_prefix}`.",
    )
    pool = [j for j in jobs if not mine or j.table.startswith(cfg.table_prefix)]
    tables = sorted({j.table for j in pool if j.table and j.table != "-"})
    table = filters[2].selectbox(
        "Table",
        ["(all)", *tables],
        format_func=lambda n: n if n == "(all)" else n.removeprefix(cfg.table_prefix),
        key="jobs.table",
        persist_state="session",
    )
    st.caption(
        f"The newest {len(jobs)} jobs on `{cfg.db_uri}`: "
        + (", ".join(f"{counts[s]} {s}" for s in ALL_STATUSES if s in counts) or "none")
        + "."
    )
    shown = [
        j
        for j in pool
        if (not statuses or j.status in statuses)
        and (table in (None, "(all)") or j.table == table)
    ]
    if not shown:
        if not jobs:
            st.info("No jobs on this database yet.")
        elif mine and not pool:
            st.info(
                f"None of the newest {len(jobs)} jobs is on an example table. "
                "Show more of them, or turn off *Example tables only*."
            )
        else:
            st.info("No jobs match.")
        return

    grid = pd.DataFrame(
        [
            {
                "status": j.status,
                "type": humanize(j.type),
                "age": j.age(),
                "created (UTC)": j.created,
                "table": j.table.removeprefix(cfg.table_prefix),
                "job id": j.job_id,
            }
            for j in shown
        ]
    )
    event = st.dataframe(
        grid.style.map(status_color, subset=["status"]),
        hide_index=True,
        width="stretch",
        height=min(380, 38 + 35 * len(shown)),
        on_select="rerun",
        selection_mode="single-row",
        key=(
            f"jobs.grid.{st.session_state.get(_NONCE, 0)}.{','.join(statuses)}"
            f".{table}.{mine}.{limit}"
        ),
    )
    rows = list(getattr(getattr(event, "selection", None), "rows", []) or [])
    if not rows:
        st.caption("Select a job to see its spec, result, failure and events.")
        return
    job = shown[rows[0]]
    follow = st.toggle(
        f"Follow (re-read every {_FOLLOW_S:g}s while it runs)",
        key="jobs.follow",
        persist_state="session",
    )
    st.fragment(_job_fragment, run_every=_FOLLOW_S if follow else None)(
        job.job_id, job.table, follow
    )


def _job_fragment(job_id: str, table: str, follow: bool) -> None:
    t = data.target()
    try:
        view = data.read_job(t.key, job_id, table if table != "-" else None)
    except ValueError:  # JobNotFoundError
        st.error(f"No such job `{job_id}` on this database.")
        return
    except Exception as exc:  # noqa: BLE001 - shown in place of the record
        st.error(f"`{job_id}`: {data.error_text(exc)}")
        return
    with st.container(border=True):
        head = st.columns([1, 6, 2], vertical_alignment="center")
        with head[0]:
            badge(view.status)
        head[1].markdown(f"**{view.job_id}** · {view.target} · {view.age} ago")
        if not view.terminal and head[2].button(
            "Cancel job",
            icon=":material/cancel:",
            key=f"jobs.cancel.{job_id}",
            width="stretch",
        ):
            confirm(
                "Cancel job",
                f"Cancel job {job_id}?",
                "The server stops the refresh; rows already written stay.",
                "Cancel job",
                lambda: _cancel(job_id),
                cancel="Keep running",
                key=f"jobs.confirm.{job_id}",
            )
        if view.progress:
            st.caption(f"Progress: {view.progress}")
        if follow and view.terminal:
            st.caption("This job has finished, so there is nothing more to follow.")
        st.code(view.detail, language=None, height=520)


def _cancel(job_id: str) -> None:
    try:
        ok = data.cancel_job(data.target().key, job_id)
    except Exception as exc:  # noqa: BLE001 - reported on the page
        data.flash(f"Cancelling {job_id} failed: {data.error_text(exc)}", "error")
        return
    if ok:
        data.flash(f"Cancelled {job_id}.")
    else:
        data.flash(f"The server did not cancel {job_id}.", "warning")


def _reread() -> None:
    data.list_jobs.clear()
    # A new grid key drops the selection: row N of the new listing is
    # probably not the job that was row N before.
    st.session_state[_NONCE] = st.session_state.get(_NONCE, 0) + 1
