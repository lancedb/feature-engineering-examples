"""Start the three runs the plan approves from the app's own buttons, and shoot each run panel.

    uv run --no-project --with playwright==1.64.0 python tools/app_runs.py \
        --out screens --which text-stats|stats|dry-run

text-stats  FineWeb-Edu page, tab "3 - Text stats", Run (binds and fills
            the text_stats Function columns on fe_examples_fineweb_sample)
stats       Stats page, "Command line: uv run stats" expander, Run (read-only)
dry-run     Cleanup page, Dry run (lists targets, drops nothing; the
            "also drop the Functions" box must be unticked)

Each click goes through `approved_click`, which checks the button's label and
that exactly one such button is visible. Nothing else is clicked except tabs
and the expander. Cleanup, Stop, Delete and the rest stay refused.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture as cap

DONE = re.compile(r"\b(finished|failed|cancelled|stopped)\b")
RUN_LINE = re.compile(r"run #(\d+) · [^\n]*?(?: · exit (-?\d+))?$", re.M)


def approved_click(scope, label: str) -> None:
    buttons = scope.get_by_role(
        "button", name=re.compile(rf"(^|\s){re.escape(label)}$")
    ).filter(visible=True)
    n = buttons.count()
    if n != 1:
        raise RuntimeError(f"expected one visible {label!r} button, found {n}")
    text = buttons.first.inner_text().strip()
    if not text.endswith(label) or "Cleanup" in text or "Delete" in text:
        raise RuntimeError(f"refusing to click {text!r}")
    print(f"   clicking {text!r}", flush=True)
    buttons.first.click()


def wait_for_run(page: Page, scope, timeout: float) -> str:
    """Poll the run panel in ``scope`` until its summary line shows an exit code.

    The panel reads "<badge> <label> · run #N · <duration>" (the label is
    "FineWeb-Edu · 3 - Text stats"), and gains
    " · exit <code>" once the command has ended.
    """
    start, shown = time.time(), -1
    while time.time() - start < timeout:
        text = scope.inner_text()
        m = RUN_LINE.search(text)
        if m and m.group(2) is not None:
            badge = DONE.findall(text[: m.start()])
            status = f"{badge[-1] if badge else 'ended'}, exit {m.group(2)}"
            print(f"   run #{m.group(1)}: {status}", flush=True)
            cap.settle(page, floor=3.0)
            return status
        minutes = int(time.time() - start) // 60
        if minutes != shown:
            shown = minutes
            print(f"   ... {minutes} min", flush=True)
        time.sleep(5)
    print(f"   ! no exit code after {timeout:.0f}s", flush=True)
    return "timed out"


def text_stats(page: Page, base: str, out: Path, timeout: float) -> None:
    cap.goto(page, base, "fineweb")
    if not cap.click_tab(page, "3 - Text stats"):
        raise RuntimeError("no '3 - Text stats' tab")
    tabs = page.locator('[data-testid="stTabs"]').first
    panel = tabs.locator('[role="tabpanel"]').filter(visible=True).first
    approved_click(panel, "Run")
    time.sleep(4)
    cap.el_shot(tabs, out, "20-run-text-stats-live", "while running")
    status = wait_for_run(page, panel, timeout)
    tabs = page.locator('[data-testid="stTabs"]').first
    cap.el_shot(tabs, out, "20-run-text-stats", status)
    cap.goto(page, base, "fineweb")
    cap.shot(page, out, "03-fineweb-page", "after text-stats")


def stats(page: Page, base: str, out: Path, timeout: float) -> None:
    cap.goto(page, base, "stats")
    exp = (
        page.locator('[data-testid="stExpander"]').filter(has_text="uv run stats").first
    )
    exp.locator("summary").first.click()
    time.sleep(1.5)
    approved_click(exp, "Run")
    status = wait_for_run(page, exp, timeout)
    exp = (
        page.locator('[data-testid="stExpander"]').filter(has_text="uv run stats").first
    )
    if "Run" not in exp.inner_text():
        exp.locator("summary").first.click()
        time.sleep(1.5)
    cap.el_shot(exp, out, "21-run-stats", status)


def dry_run(page: Page, base: str, out: Path, timeout: float) -> None:
    cap.goto(page, base, "cleanup")
    box = page.get_by_role(
        "checkbox", name=re.compile("Also drop the example Functions")
    )
    if box.count() and box.first.is_checked():
        raise RuntimeError(
            "the 'also drop the Functions' box is ticked; not touching it"
        )
    main = page.locator('[data-testid="stMain"]').first
    approved_click(main, "Dry run")
    status = wait_for_run(page, main, timeout)
    cap.shot(page, out, "22-run-cleanup-dry-run", status)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="http://localhost:8501")
    ap.add_argument(
        "--which", required=True, choices=["text-stats", "stats", "dry-run"]
    )
    ap.add_argument("--timeout", type=float, default=3600)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        ctx = browser.new_context(
            viewport={"width": cap.WIDTH, "height": 900},
            device_scale_factor=2.0,
            color_scheme="dark",
        )
        page = ctx.new_page()
        {"text-stats": text_stats, "stats": stats, "dry-run": dry_run}[args.which](
            page, args.base, out, args.timeout
        )
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
