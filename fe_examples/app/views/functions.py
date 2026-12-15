"""Functions: the catalog's versions in the example namespace, and Drop version."""

from __future__ import annotations

import streamlit as st

from fe_examples.app import data
from fe_examples.app.model import plural, short_timestamp
from fe_examples.app.widgets import confirm, page_header, refresh_button, require_config

_NONCE = "functions.nonce"


def render() -> None:
    t, cfg = require_config()
    namespace = tuple(cfg.namespace_path)
    refresh_button(
        page_header("Functions"), key="functions.refresh", on_refresh=_reread
    )
    try:
        versions = data.list_functions(t.key, namespace)
    except Exception as exc:  # noqa: BLE001 - shown on the page
        st.error(data.error_text(exc))
        return
    names = sorted({v.name for v in versions})
    st.caption(
        f"{plural(len(versions), 'version')} of {plural(len(names), 'Function')} "
        f"in namespace `{'.'.join(namespace) or '(root)'}` on `{cfg.db_uri}`. A "
        "version is immutable and content-addressed: re-registering an unchanged "
        "Function returns the existing one."
    )
    if not versions:
        st.info("No Functions registered yet. Any Function step registers one.")
        return
    name = st.selectbox(
        "Function", ["(all)", *names], key="functions.name", persist_state="session"
    )
    shown = [v for v in versions if name in (None, "(all)") or v.name == name]
    event = st.dataframe(
        [
            {
                "name": v.name,
                "version": v.version,
                "state": v.state,
                "image": v.image[:19],
                "created (UTC)": short_timestamp(v.created),
            }
            for v in shown
        ],
        hide_index=True,
        width="stretch",
        height=min(380, 38 + 35 * len(shown)),
        on_select="rerun",
        selection_mode="single-row",
        key=f"functions.grid.{st.session_state.get(_NONCE, 0)}.{name}",
    )
    rows = list(getattr(getattr(event, "selection", None), "rows", []) or [])
    if not rows:
        st.caption("Select a version to see its metadata, signature and source.")
        return
    fv = shown[rows[0]]
    with st.container(border=True):
        head = st.columns([6, 2], vertical_alignment="center")
        head[0].subheader(f"{fv.name}@{fv.version}", anchor=False)
        if head[1].button(
            "Drop version",
            icon=":material/delete:",
            key=f"functions.drop.{fv.name}.{fv.version}",
            width="stretch",
        ):
            confirm(
                "Drop Function version",
                f"Drop Function {fv.name}@{fv.version}?",
                "Tables bound to this version keep their columns but can no "
                "longer refresh them.",
                "Drop",
                lambda: _drop(fv.name, fv.version, namespace),
                key=f"functions.confirm.{fv.name}.{fv.version}",
            )
        _detail(fv, t)


def _detail(fv: data.FunctionRow, t: data.Target) -> None:
    """Metadata and signature tables, then the source this repo ships for it."""
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("**Metadata**")
        st.table(fv.metadata, hide_index=True, border="horizontal")
    with right:
        st.markdown("**Signature**")
        if fv.signature:
            st.table(fv.signature, hide_index=True, border="horizontal")
        else:
            st.caption("The catalog reports no signature for this version.")

    st.markdown("**Source**")
    local = data.local_functions(t.key).get(fv.name)
    if local is None:
        st.info(
            f"This repo has no Function named `{fv.name}`, and the catalog keeps "
            "only the source's digest, not the source."
        )
        return
    if fv.source_digest and fv.source_digest == local.digest:
        verdict = ":green-badge[:material/check: matches this version]"
    elif fv.source_digest:
        verdict = ":orange-badge[:material/difference: differs from this version]"
    else:
        verdict = ":gray-badge[no source digest to compare]"
    st.markdown(
        f"{verdict} `{local.path}` · `{local.builder.split(':')[1]}` · "
        f"digest `{local.digest[:19]}…`"
    )
    if fv.source_digest and fv.source_digest != local.digest:
        st.caption(
            "This version was registered from other code, or with step options "
            "that are inlined into the source (a chunk size, a model id). The "
            "catalog keeps only the digest, so below is this repo's source with "
            "default settings."
        )
    else:
        st.caption(
            "What the worker runs: the source this repo ships, with module "
            "constants inlined and imports re-emitted."
        )
    if local.packages:
        st.caption("pip: " + " · ".join(f"`{p}`" for p in local.packages))
    lines = local.source.count("\n") + 1
    st.code(
        local.source,
        language="python",
        line_numbers=True,
        height=640 if lines > 36 else "content",
    )


def _drop(name: str, version: str, namespace: tuple[str, ...]) -> None:
    try:
        ok = data.drop_function(data.target().key, name, version, namespace)
    except Exception as exc:  # noqa: BLE001 - reported on the page
        data.flash(f"{name}@{version}: {data.error_text(exc)}", "error")
        return
    if ok:
        data.flash(f"Dropped {name}@{version}.")
        st.session_state[_NONCE] = st.session_state.get(_NONCE, 0) + 1
    else:
        data.flash(f"{name}@{version} was not found.", "warning")


def _reread() -> None:
    data.list_functions.clear()
    # A new grid key drops the selection, which may point at another row now.
    st.session_state[_NONCE] = st.session_state.get(_NONCE, 0) + 1
