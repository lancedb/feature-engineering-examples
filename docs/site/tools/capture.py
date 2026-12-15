"""Screenshot every page of the running LanceDB Functions Streamlit app, view-only.

Usage:
    uv run --offline --no-project --with playwright==1.64.0 \
        python tools/capture.py --out DIR [--base http://localhost:8501]

Never clicks a control that starts work or deletes something (see FORBIDDEN):
it opens pages, switches tabs, picks a table/Function in a select box, selects
a row in a grid, opens an expander, and asks for the 5 nearest neighbours
(a read-only vector search).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

FORBIDDEN = re.compile(
    r"^\s*(Run|Stop|Cancel job|Drop version|Drop|Cleanup|Dry run|Delete|"
    r"Clear finished|Reconnect|Keep running)\s*$",
    re.I,
)
EXAMPLES = ["fineweb", "products", "openai", "images", "pdfs", "audio", "video"]
WIDTH = 1440
LOG: list[dict] = []


def note(name: str, path: Path | None, msg: str = "") -> None:
    LOG.append({"name": name, "path": str(path) if path else None, "note": msg})
    print(f"[{len(LOG):02d}] {name} {msg}", flush=True)


READY_JS = """() => {
  const q = s => document.querySelectorAll(s);
  const sw = document.querySelector('[data-testid="stStatusWidget"]');
  const block = document.querySelector('[data-testid="stMainBlockContainer"]');
  const imgs = [...document.querySelectorAll('img')];
  return {
    running: !!(sw && (sw.innerText || '').trim()),
    busy: q('[data-testid="stSpinner"]').length + q('[data-testid="stSkeleton"]').length,
    height: block ? block.scrollHeight : 0,
    text: block ? block.innerText.length : 0,
    images: imgs.every(i => i.complete && i.naturalWidth > 0),
  };
}"""


def settle(
    page: Page, extra: float = 1.0, timeout: float = 180, floor: float = 3.0
) -> None:
    """Wait until the page has really finished: Streamlit's Stop widget gone, no
    spinners, content present, height and text unchanged for 3 polls, images
    decoded. ``floor`` seconds always pass first, so a rerun has time to start."""
    page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=timeout * 1000)
    start = time.time()
    last, steady = None, 0
    while time.time() - start < timeout:
        s = page.evaluate(READY_JS)
        sig = (s["height"], s["text"])
        quiet = not s["running"] and not s["busy"] and s["text"] > 0 and s["images"]
        steady = steady + 1 if quiet and sig == last else 0
        last = sig
        if steady >= 3 and time.time() - start >= floor:
            break
        time.sleep(0.5)
    else:
        print(f"   ! settle timed out after {timeout}s on {page.url}", flush=True)
    time.sleep(extra)


MASK_JS = r"""() => {
  const rules = [
    [/https?:\/\/k8s-[^\s)'"]+/g, 'https://<your-cluster-endpoint>'],
    [/[a-z0-9-]+\.elb\.amazonaws\.com(:\d+)?/g, '<your-cluster-endpoint>'],
    [/s3:\/\/[^\s"',)]+/g, 's3://<bucket>/…'],
    [/lancedb-prod-datasets-[a-z0-9-]+/g, '<bucket>'],
    // Job records name the API key that started them; never show it.
    [/api_key:[A-Za-z0-9_]+/g, 'api_key:<key-id>'],
    [/\bpk_[a-z0-9]{16,}/g, '<key-id>'],
    [/\bsk-[A-Za-z0-9_-]{8,}/g, 'sk-<redacted>'],
  ];
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let n, changed = 0;
  while ((n = walk.nextNode())) {
    let t = n.nodeValue, u = t;
    for (const [re, rep] of rules) u = u.replace(re, rep);
    if (u !== t) { n.nodeValue = u; changed++; }
  }
  return changed;
}"""


# What must never be visible once the page is masked.
LEAKS = re.compile(
    r"elb\.amazonaws\.com|k8s-lancedb|s3://(?!<bucket>)|lancedb-prod-datasets|\bpk_[a-z0-9]{16,}|\bsk-[A-Za-z0-9_-]{8,}"
)


def mask(page: Page) -> None:
    page.evaluate(MASK_JS)
    text = page.evaluate("() => document.body.innerText")
    leak = LEAKS.search(text)
    if leak:
        raise RuntimeError(
            f"unmasked {leak.group(0)[:24]!r} on {page.url}; refusing to shoot"
        )


def fit(page: Page, min_h: int = 900, max_h: int = 9000) -> int:
    """Grow the viewport to the main column's height so one shot holds the page."""
    h = page.evaluate(
        """() => {
          const main = document.querySelector('[data-testid="stMain"]');
          const block = document.querySelector('[data-testid="stMainBlockContainer"]');
          if (!block) return document.documentElement.scrollHeight;
          const top = block.getBoundingClientRect().top + (main ? main.scrollTop : 0);
          return Math.ceil(top + block.scrollHeight + 64);
        }"""
    )
    h = max(min_h, min(max_h, int(h)))
    page.set_viewport_size({"width": WIDTH, "height": h})
    time.sleep(1.2)
    return h


def park_mouse(page: Page) -> None:
    """Move the pointer off the content so no hover toolbar is in the shot."""
    page.mouse.move(4, 4)
    time.sleep(0.4)


def shot(page: Page, out: Path, name: str, msg: str = "") -> None:
    fit(page)
    park_mouse(page)
    mask(page)
    path = out / f"{name}.png"
    page.screenshot(path=str(path))
    note(name, path, msg)


def el_shot(locator, out: Path, name: str, msg: str = "") -> None:
    path = out / f"{name}.png"
    # A viewport as tall as the page means no scrolling, so the app's fixed
    # header cannot cover the top of the element.
    fit(locator.page)
    locator.scroll_into_view_if_needed()
    park_mouse(locator.page)
    mask(locator.page)
    locator.screenshot(path=str(path))
    note(name, path, msg)


def safe_click(locator) -> None:
    label = (locator.inner_text(timeout=5000) or "").strip()
    if FORBIDDEN.match(label):
        raise RuntimeError(f"refusing to click {label!r}")
    locator.click()


def goto(page: Page, base: str, path: str) -> None:
    page.set_viewport_size({"width": WIDTH, "height": 900})
    page.goto(f"{base}/{path}", wait_until="domcontentloaded")
    settle(page)


def pick(page: Page, label: str, text: str) -> bool:
    """Choose an option in the select box labelled ``label`` by typing ``text``."""
    box = page.locator('[data-testid="stSelectbox"]').filter(
        has=page.get_by_text(label, exact=True)
    )
    if not box.count():
        return False
    box.first.locator("input").first.click()
    page.keyboard.type(text)
    time.sleep(0.6)
    options = page.locator('[role="option"]')
    if not options.count():
        page.keyboard.press("Escape")
        return False
    page.keyboard.press("Enter")
    settle(page)
    return True


def select_row(page: Page, grid_index: int = 0, row: int = 0) -> bool:
    """Tick the row marker of ``row`` in the ``grid_index``-th dataframe."""
    grids = page.locator('[data-testid="stDataFrame"]')
    if grids.count() <= grid_index:
        return False
    grid = grids.nth(grid_index)
    grid.scroll_into_view_if_needed()
    box = grid.bounding_box()
    if not box:
        return False
    page.mouse.click(box["x"] + 18, box["y"] + 35 + 35 * row + 17)
    settle(page, floor=2.5)
    return True


def row_of(
    page: Page, grid_index: int, text: str, cols: tuple[int, ...] = (0, 1)
) -> int | None:
    grid = page.locator('[data-testid="stDataFrame"]').nth(grid_index)
    for r in range(0, 60):
        cells = [grid.locator(f'[data-testid="glide-cell-{c}-{r}"]') for c in cols]
        cells = [c for c in cells if c.count()]
        if not cells:
            return None
        if any(text == (c.first.inner_text() or "").strip() for c in cells):
            return r
    return None


def click_tab(page: Page, name: str) -> bool:
    tab = page.get_by_role("tab", name=re.compile(rf"^{re.escape(name)}$"))
    if not tab.count():
        return False
    tab.first.click()
    settle(page, floor=1.5)
    return True


def capture(page: Page, base: str, out: Path) -> None:
    # Overview and the sidebar.
    goto(page, base, "")
    shot(page, out, "01-overview")
    sidebar = page.locator('[data-testid="stSidebar"]')
    if sidebar.count():
        page.set_viewport_size({"width": WIDTH, "height": 900})
        time.sleep(0.8)
        el_shot(sidebar.first, out, "01-sidebar")

    # Top navigation: open each menu in turn.
    for section in ("Text", "Media", "Browse", "Tools"):
        try:
            goto(page, base, "")
            page.get_by_text(section, exact=True).first.click()
            time.sleep(0.8)
            mask(page)
            page.screenshot(path=str(out / f"02-nav-{section.lower()}.png"))
            note(f"02-nav-{section.lower()}", out / f"02-nav-{section.lower()}.png")
            page.keyboard.press("Escape")
        except Exception as exc:  # noqa: BLE001
            note(f"02-nav-{section.lower()}", None, f"skipped: {exc}")

    # One page per example, then each step tab on its own.
    for n, slug in enumerate(EXAMPLES, 3):
        try:
            goto(page, base, slug)
            shot(page, out, f"{n:02d}-{slug}-page")
            # Step tabs read "3 - Text stats"; name each shot by the step's
            # key, which the tab shows as "Command line: uv run <key>".
            tabs = page.get_by_role("tab", name=re.compile(r"^\d+ - "))
            for i in range(tabs.count()):
                tabs.nth(i).click()
                settle(page, floor=1.5)
                panel = page.locator('[role="tabpanel"]').filter(visible=True).first
                m = re.search(r"uv run (\S+)", panel.inner_text())
                step = m.group(1) if m else f"tab{i + 1}"
                container = page.locator('[data-testid="stTabs"]').first
                el_shot(container, out, f"{n:02d}-{slug}-step{i + 1}-{step}")
                # The form alone, for the step-form pages at the back.
                form = page.locator('[role="tabpanel"]:visible [data-testid="stForm"]')
                if form.count():
                    el_shot(form.first, out, f"{n:02d}-{slug}-step{i + 1}-{step}-form")
        except Exception as exc:  # noqa: BLE001
            note(f"{slug}", None, f"error: {exc}")
            traceback.print_exc()

    # Browse → Tables: for each table, the rows, a row in detail, its
    # nearest neighbours, the schema and the gallery.
    for table, stem in (
        ("video_frames", "10-tables"),
        ("images", "10b-images"),
        ("audio_wav", "10c-audio"),
    ):
        try:
            goto(page, base, "tables")
            picked = pick(page, "Table", table)
            if not picked:
                note(stem, None, f"skipped: no {table}")
                continue
            shot(page, out, stem, f"picked {table}")
            if select_row(page, 0, 0):
                shot(page, out, f"{stem}-row-detail")
                near = page.get_by_role("button", name=re.compile(r"Nearest 5"))
                if near.count():
                    safe_click(near.first)
                    settle(page, extra=2.0)
                    shot(page, out, f"{stem}-neighbours")
            if click_tab(page, "Schema"):
                shot(page, out, f"{stem}-schema")
            if click_tab(page, "Gallery"):
                shot(page, out, f"{stem}-gallery")
        except Exception as exc:  # noqa: BLE001
            note(stem, None, f"error: {exc}")
            traceback.print_exc()

    capture_jobs(page, base, out)
    capture_browse(page, base, out)


def capture_jobs(page: Page, base: str, out: Path) -> None:
    """Browse → Jobs: the listing, the newest Function refresh, then a failed job."""
    try:
        goto(page, base, "jobs")
        shot(page, out, "11-jobs")
        # The newest job is often a Cleanup the server ran by itself; the page
        # describes a Function refresh, so select the newest one of those.
        row = row_of(page, 0, "Function refresh", cols=(0, 1, 2, 3))
        if select_row(page, 0, row if row is not None else 0):
            shot(page, out, "11-jobs-detail")
        goto(page, base, "jobs")
        # Read the newest 1,000 jobs, so the repo's own demo-errors failures
        # are in the pool (the newest 100 may hold only other tables' jobs).
        newest = page.locator('[data-testid="stSelectbox"]').filter(
            has=page.get_by_text("Show newest", exact=True)
        )
        if newest.count():
            newest.first.click()
            time.sleep(1.0)
            option = page.get_by_role("option", name="1000", exact=True)
            if option.count():
                option.first.click()
                settle(page, floor=5.0, timeout=600)
            else:
                page.keyboard.press("Escape")
        status = page.locator('[data-testid="stMultiSelect"]').first
        if status.count():
            status.locator("input").first.click()
            page.keyboard.type("failed")
            time.sleep(0.6)
            page.keyboard.press("Enter")
            page.keyboard.press("Escape")
            settle(page)
            shot(page, out, "11-jobs-failed")
            if select_row(page, 0, 0):
                shot(page, out, "11-jobs-failed-detail")
    except Exception as exc:  # noqa: BLE001
        note("jobs", None, f"error: {exc}")
        traceback.print_exc()


def capture_browse(page: Page, base: str, out: Path) -> None:
    """Browse → Functions, Runs and Stats; Tools → Cleanup and Delete table."""
    # Browse → Functions: the catalog, then one version's metadata and source.
    try:
        goto(page, base, "functions")
        shot(page, out, "12-functions")
        for fn in ("image_info", "minilm_embedding"):
            goto(page, base, "functions")
            if pick(page, "Function", fn) and select_row(page, 0, 0):
                shot(page, out, f"12-functions-detail-{fn}")
    except Exception as exc:  # noqa: BLE001
        note("functions", None, f"error: {exc}")
        traceback.print_exc()

    # Browse → Runs.
    try:
        goto(page, base, "runs")
        shot(page, out, "13-runs")
    except Exception as exc:  # noqa: BLE001
        note("runs", None, f"error: {exc}")

    # Browse → Stats: headline, a table in depth, the CLI expander.
    try:
        goto(page, base, "stats")
        shot(page, out, "14-stats")
        for table in ("products", "fineweb_sample", "images"):
            goto(page, base, "stats")
            r = row_of(page, 0, table)
            if r is not None and select_row(page, 0, r):
                shot(page, out, f"14-stats-detail-{table}")
        exp = page.locator('[data-testid="stExpander"]').filter(has_text="uv run stats")
        if exp.count():
            exp.first.locator("summary").first.click()
            time.sleep(1.0)
            el_shot(exp.first, out, "14-stats-cli")
    except Exception as exc:  # noqa: BLE001
        note("stats", None, f"error: {exc}")
        traceback.print_exc()

    # Tools → Cleanup and Delete table (pages only; nothing is clicked).
    for slug, name in (("cleanup", "15-cleanup"), ("delete-table", "16-delete-table")):
        try:
            goto(page, base, slug)
            shot(page, out, name)
        except Exception as exc:  # noqa: BLE001
            note(name, None, f"error: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="http://localhost:8501")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument(
        "--only", choices=["jobs"], help="Retake one group of shots, not all of them."
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        dark = browser.new_context(
            viewport={"width": WIDTH, "height": 900},
            device_scale_factor=args.scale,
            color_scheme="dark",
        )
        if args.only == "jobs":
            capture_jobs(dark.new_page(), args.base, out)
            browser.close()
            print(f"done: {sum(1 for e in LOG if e['path'])} shots in {out}")
            return 0
        capture(dark.new_page(), args.base, out)
        light = browser.new_context(
            viewport={"width": WIDTH, "height": 900},
            device_scale_factor=args.scale,
            color_scheme="light",
        )
        page = light.new_page()
        goto(page, args.base, "")
        shot(page, out, "90-overview-light")
        goto(page, args.base, "video")
        shot(page, out, "90-video-light")
        browser.close()
    (out / "manifest.json").write_text(json.dumps(LOG, indent=2))
    print(f"done: {sum(1 for e in LOG if e['path'])} shots in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
