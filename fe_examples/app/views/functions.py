"""Functions: the catalog's versions in the example namespace, and Drop version."""

from __future__ import annotations

import streamlit as st

from fe_examples.app import data
from fe_examples.app.widgets import confirm, require_config

_NONCE = "functions.nonce"


def render() -> None:
    t, cfg = require_config()
    namespace = tuple(cfg.namespace_path)
    head = st.columns([6, 1], vertical_alignment="bottom")
    head[0].title("Functions")
    if head[1].button("Refresh", icon=":material/refresh:", key="functions.refresh"):
        data.list_functions.clear()
        st.session_state[_NONCE] = st.session_state.get(_NONCE, 0) + 1
    try:
        versions = data.list_functions(t.key, namespace)
    except Exception as exc:  # noqa: BLE001 - shown on the page
        st.error(data.error_text(exc))
        return
    names = sorted({v.name for v in versions})
    st.caption(
        f"{len(versions)} versions of {len(names)} Functions in namespace "
        f"`{'.'.join(namespace) or '(root)'}` on `{cfg.db_uri}`. A version is "
        "immutable and content-addressed: re-registering an unchanged Function "
        "returns the existing one."
    )
    if not versions:
        st.info("No Functions registered yet — any Function step registers one.")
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
                "namespace": v.namespace,
                "state": v.state,
                "image": v.image[:19],
                "created": v.created,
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
        st.caption("Select a version to see its signature, image and secrets.")
        return
    fv = shown[rows[0]]
    with st.container(border=True):
        head = st.columns([6, 2], vertical_alignment="center")
        head[0].markdown(f"**{fv.name}@{fv.version}**")
        if head[1].button(
            "Drop version",
            icon=":material/delete:",
            type="primary",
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
        st.code(fv.detail, language=None)


def _drop(name: str, version: str, namespace: tuple[str, ...]) -> None:
    try:
        ok = data.drop_function(data.target().key, name, version, namespace)
    except Exception as exc:  # noqa: BLE001 - reported on the page
        data.flash(f"{name}@{version}: {data.error_text(exc)}", "error")
        return
    if ok:
        data.flash(f"dropped {name}@{version}")
        st.session_state[_NONCE] = st.session_state.get(_NONCE, 0) + 1
    else:
        data.flash(f"{name}@{version} was not found", "warning")
