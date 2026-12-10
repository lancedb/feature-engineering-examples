"""``uv run app``: serve the Streamlit app.

Arguments are passed to ``streamlit run`` ahead of the script, so server
options work as usual: ``uv run app --server.port 8502``. Usage statistics are
off unless you turn them back on.
"""

from __future__ import annotations

import sys
from pathlib import Path

MISSING = (
    "The Streamlit app needs the [app] extra. Install it together with the extras "
    "you already use, e.g.\n\n    uv sync --group dev --all-extras\n"
)


def argv(args: list[str]) -> list[str]:
    """``streamlit run [options] main.py`` for the given user options."""
    script = str(Path(__file__).with_name("main.py"))
    options = list(args)
    if not any(a.startswith("--browser.gatherUsageStats") for a in options):
        options.append("--browser.gatherUsageStats=false")
    return ["streamlit", "run", *options, script]


def main() -> None:
    try:
        from streamlit.web import cli as stcli
    except ImportError:
        sys.exit(MISSING)
    sys.argv = argv(sys.argv[1:])
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
