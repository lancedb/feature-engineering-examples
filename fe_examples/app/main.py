"""Streamlit entrypoint: page config, the sidebar's connection controls, navigation.

Run it with ``uv run app`` from the repository root, so ``.streamlit/config.toml``
(the lancedb.com theme the Reverie demos use) applies. The sidebar controls are
rendered here, on every page, so the target follows you around the app.

The top navigation groups the examples by kind (``model.EXAMPLE_NAV``), then the
read-only viewers (Browse) and the tools that drop things (Tools).
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from fe_examples.app import data
from fe_examples.app.model import example_sections, plural
from fe_examples.app.views import (
    example,
    functions,
    jobs,
    overview,
    runs,
    stats,
    tables,
    tools,
)
from fe_examples.core.spec import Example
from fe_examples.examples import all_examples

ASSETS = Path(__file__).parent / "assets"
APP_TITLE = "LanceDB Functions"

_FLASH = {
    "success": st.success,
    "info": st.info,
    "warning": st.warning,
    "error": st.error,
}


def _example_page(ex: Example, title: str, url: str, icon: str) -> st.Page:
    def page() -> None:
        example.render(ex)

    return st.Page(page, title=title, icon=icon, url_path=url)


def _sidebar() -> None:
    with st.sidebar:
        st.subheader("Connection", anchor=False)
        st.text_input(
            "Config file",
            key=data.CONFIG_KEY,
            placeholder="config.yaml",
            help="Path to the config file. Blank uses ./config.yaml, or the "
            "LANCEDB_* environment variables.",
            persist_state="session",
        )
        st.text_input(
            "Database URI",
            key=data.DB_URI_KEY,
            placeholder="From the config file",
            help="Overrides the config's `db_uri`, e.g. `db://demos`. Every page "
            "reads from this database and every run writes to it.",
            persist_state="session",
        )
        st.selectbox(
            "Log level",
            data.LOG_LEVELS,
            key=data.LOG_LEVEL_KEY,
            help="Passed to every step and tool as `--log-level`.",
            persist_state="session",
        )
        cfg, err = data.config()
        if err or cfg is None:
            st.error(err)
        else:
            st.caption(f"`{cfg.db_uri}` · table prefix `{cfg.table_prefix}`")
        if st.button("Reconnect", icon=":material/sync:", width="stretch"):
            data.reconnect()
        active = data.registry().active()
        if active:
            st.info(
                f"{plural(len(active), 'run')} in progress: "
                + ", ".join(r.label for r in active)
            )


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=str(ASSETS / "lancedb-icon.svg"),
        layout="wide",
    )
    st.logo(
        str(ASSETS / "lancedb-logo.svg"),
        icon_image=str(ASSETS / "lancedb-icon.svg"),
        link="https://lancedb.com",
        size="large",
    )
    sections = {
        section: [
            (ex.name, _example_page(ex, entry.label, entry.url, entry.icon))
            for ex, entry in members
        ]
        for section, members in example_sections(all_examples())
    }
    example_pages = {
        name: page for members in sections.values() for name, page in members
    }

    def home() -> None:
        overview.render(example_pages)

    pages = {
        "": [
            st.Page(
                home,
                title="Overview",
                icon=":material/home:",
                url_path="overview",
                default=True,
            ),
        ],
        **{
            section: [page for _, page in members]
            for section, members in sections.items()
        },
        "Browse": [
            st.Page(
                tables.render,
                title="Tables",
                icon=":material/table:",
                url_path="tables",
            ),
            st.Page(
                stats.render,
                title="Stats",
                icon=":material/query_stats:",
                url_path="stats",
            ),
            st.Page(
                jobs.render,
                title="Jobs",
                icon=":material/work_history:",
                url_path="jobs",
            ),
            st.Page(
                functions.render,
                title="Functions",
                icon=":material/functions:",
                url_path="functions",
            ),
            st.Page(
                runs.render, title="Runs", icon=":material/terminal:", url_path="runs"
            ),
        ],
        "Tools": [
            st.Page(
                tools.cleanup,
                title="Cleanup",
                icon=":material/delete_sweep:",
                url_path="cleanup",
            ),
            st.Page(
                tools.delete_table,
                title="Delete table",
                icon=":material/delete:",
                url_path="delete-table",
            ),
        ],
    }
    nav = st.navigation(pages, position="top")
    # One title per page, so several open tabs can be told apart.
    if nav.title != "Overview":
        st.set_page_config(page_title=f"{nav.title} · {APP_TITLE}")
    _sidebar()
    for kind, message in data.pop_flashes():
        _FLASH.get(kind, st.info)(message)
    nav.run()


main()
