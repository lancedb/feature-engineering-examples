#!/usr/bin/env python3
"""Build the static site from book.yaml, glossary.yaml and pages/*.html.

    python tools/build.py [--out build/site]

Writes index.html (the cover and the contents) and one HTML file per book.yaml
entry, then copies the stylesheets, site.js, img/ and assets/ beside them.
Needs PyYAML (the repo's venv has it). Tokens the fragments may use:

    {{p:p27}}        a link to a book.yaml entry, its title as the text
    {{n:steps}}      a count: examples, steps, scripts, functions, app_pages, terms
    {{title}} {{edition}} {{captured}} {{toc}} {{finder}} {{glossary}}
    {{step_matrix}} {{step_cards}} {{script_list}} {{versions}} {{docs_sources}}

Counts come from book.yaml and are checked against the repo (found at $FE_REPO,
default the repo this folder sits in); a mismatch stops the build, so no page
can quote a stale number.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("FE_REPO", HERE.parents[1]))
FONTS = (
    "https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600"
    "&family=JetBrains+Mono:wght@400;500&family=Space+Grotesk:wght@300;400;500"
    "&display=block"
)

# Run inside the repo's own venv: the counts the booklet quotes, the step spec
# (every example, step and option) and the versions page 40 prints.
REPO_SCRIPT = r"""
import json, pathlib, re, subprocess, sys, tomllib
from importlib.metadata import version
sys.path.insert(0, ".")
from lancedb import FunctionDefinition
from fe_examples.app.catalog import function_sources
from fe_examples.examples import all_examples
from fe_examples.app.model import EXAMPLE_NAV, HIDDEN_EXAMPLES, field_label
ex = all_examples()
sources = function_sources().values()
decorated = sum(isinstance(s, FunctionDefinition) for s in sources)
scripts = tomllib.loads(pathlib.Path("pyproject.toml").read_text())["project"]["scripts"]
main = pathlib.Path("fe_examples/app/main.py").read_text()
fixed = len(re.findall(r'st\.Page\(\s*[\w.]+,\s*title="', main))
shown = [e for e in ex if e.name not in HIDDEN_EXAMPLES]
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
def param(p):
    return {"name": p.name, "label": field_label(p), "type": p.type.__name__,
            "default": p.default, "help": p.help,
            "choices": list(p.choices) if p.choices else None, "min": p.min, "max": p.max}
print(json.dumps({
    "counts": {
        "examples": len(ex),
        "steps": sum(len(e.steps) for e in ex),
        "app_steps": sum(len(e.steps) for e in shown),
        "scripts": len(scripts),
        "functions": len(sources),
        "decorated": decorated,
        "builders": len(sources) - decorated,
        "app_pages": fixed + len(shown),
    },
    "examples": [{
        "name": e.name, "title": e.title, "description": e.description,
        "hidden": e.name in HIDDEN_EXAMPLES,
        "section": EXAMPLE_NAV[e.name].section if e.name in EXAMPLE_NAV else "",
        "label": EXAMPLE_NAV[e.name].label if e.name in EXAMPLE_NAV else e.title,
        "steps": [{"key": s.key, "title": s.title, "short": s.short, "description": s.description,
                   "gpu": s.gpu, "requires": s.requires, "tables": list(s.tables),
                   "params": [param(p) for p in s.params]} for s in e.steps],
    } for e in ex],
    "scripts": sorted(scripts),
    "versions": {"lancedb": version("lancedb"), "pyarrow": version("pyarrow"),
                 "streamlit": version("streamlit"),
                 "commit": git("rev-parse", "--short", "HEAD"),
                 "commit_date": git("log", "-1", "--format=%cs"),
                 "branch": git("rev-parse", "--abbrev-ref", "HEAD")},
}, default=str))
"""


def repo_data() -> dict | None:
    python = REPO / ".venv/bin/python"
    if not python.exists():
        return None
    # The repo's own interpreter running this file's fixed script: no outside input.
    out = subprocess.run(  # noqa: S603
        [str(python), "-I", "-c", REPO_SCRIPT],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


# The Google Fonts latin subsets have no arrow, so an arrow in repo text would
# fall back to a system font: draw it instead.
ARROW = (
    '<svg class="arr" width="10" height="7" viewBox="0 0 10 7" aria-label="to">'
    '<path d="M0 3.5h8.4M5.8 1l2.6 2.5L5.8 6" stroke="currentColor" '
    'stroke-width="1" fill="none"/></svg>'
)


def inline(text: str) -> str:
    """Escape text and turn `backticks` into <code>; arrows become drawn ones."""
    parts = re.split(r"`([^`]+)`", text)
    return "".join(
        f"<code>{html.escape(p)}</code>"
        if i % 2
        else html.escape(p).replace("→", ARROW)
        for i, p in enumerate(parts)
    )


def md(text: str) -> str:
    """Escape text; `code` becomes <code>, **bold** becomes <b>."""
    out = inline(text)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)


class Book:
    def __init__(self, repo: dict) -> None:
        self.repo = repo
        self.data = yaml.safe_load((HERE / "book.yaml").read_text())
        self.terms = yaml.safe_load((HERE / "glossary.yaml").read_text())["terms"]
        self.parts = self.data["parts"]
        self.counts = dict(self.data["counts"])
        self.counts["terms"] = len(self.terms)
        self.pages = self.data["pages"]
        self.by_key = {p["key"]: p for p in self.pages}
        # The cover and the contents share index.html; every other entry gets
        # its own file, named from its fragment ("27-jobs.html" -> jobs.html).
        self.href: dict[str, str] = {}
        for p in self.pages:
            if p["part"] == "front" and p["key"] in ("p01", "p02"):
                self.href[p["key"]] = (
                    "index.html" if p["key"] == "p01" else "index.html#contents"
                )
            else:
                self.href[p["key"]] = re.sub(r"^\d+-", "", p["file"])
        # Pages in reading order, for the sidebar and the previous/next links.
        self.order = [p for p in self.pages if p["key"] not in ("p01", "p02")]

    # ---- tokens ---------------------------------------------------------------

    def title(self, key: str) -> str:
        """An entry's title as plain text (titles may hold {{n:...}} tokens)."""
        return self.fill(self.by_key[key]["title"], html_ok=False)

    def link(self, key: str) -> str:
        return f'<a class="pref" href="{self.href[key]}">{inline(self.title(key))}</a>'

    def fill(self, text: str, *, html_ok: bool = True) -> str:
        def sub(m: re.Match[str]) -> str:
            kind, _, arg = m.group(1).partition(":")
            if kind == "p":
                return self.link(arg) if html_ok else self.title(arg)
            if kind == "n":
                return f"{self.counts[arg]:,}"
            if kind == "title":
                return html.escape(self.data["title"])
            if kind == "edition":
                return html.escape(self.data["edition"])
            if kind == "captured":
                return html.escape(str(self.data.get("captured", "")))
            if kind == "toc":
                return self.toc()
            if kind == "finder":
                return self.finder()
            if kind == "glossary":
                return self.glossary()
            if kind == "step_matrix":
                return self.step_matrix()
            if kind == "step_cards":
                return self.step_cards()
            if kind == "versions":
                return self.versions()
            if kind == "script_list":
                return self.script_list()
            if kind == "docs_sources":
                return self.docs_sources()
            raise KeyError(f"unknown token {m.group(0)}")

        return re.sub(r"\{\{([a-z_]+(?::[\w-]+)?)\}\}", sub, text)

    # ---- generated from the repo's step spec --------------------------------------

    def examples(self, *, app_only: bool = False) -> list[dict]:
        order = self.data["example_order"]
        found = sorted(self.repo["examples"], key=lambda e: order.index(e["name"]))
        return [e for e in found if not (app_only and e["hidden"])]

    @staticmethod
    def flag(prm: dict) -> str:
        name = prm["name"].replace("_", "-")
        return f"--{name}/--no-{name}" if prm["type"] == "bool" else f"--{name}"

    @staticmethod
    def default_text(prm: dict) -> str:
        d = prm["default"]
        if prm["type"] == "bool":
            return "on" if d else "off"
        if d in ("", None):
            return "blank"
        if prm["type"] == "float" and float(d) == int(float(d)):
            return str(int(float(d)))
        if prm["type"] == "int":
            return f"{int(d):,}"
        return str(d)

    def where(self, e: dict) -> str:
        return (
            f"{e['section']} › {e['label']}" if not e["hidden"] else "Command line only"
        )

    def step_matrix(self) -> str:
        rows = []
        for e in self.examples():
            page = self.href[self.data["example_pages"][e["name"]]]
            rows.append(
                f'<tr class="grp"><td colspan="5"><a href="{page}">{html.escape(self.where(e))}</a>'
                f'<span class="n">{len(e["steps"])} steps</span></td></tr>'
            )
            for st in e["steps"]:
                tables = ", ".join(st["tables"]) or "none"
                opts = (
                    " ".join(
                        f"<code>{html.escape(self.flag(p))}</code>"
                        for p in st["params"]
                    )
                    or '<span class="none">none</span>'
                )
                gpu = '<span class="dot" title="GPU"></span>' if st["gpu"] else ""
                rows.append(
                    f'<tr><td class="k">{html.escape(st["key"])}</td><td>{md(st["title"])}</td>'
                    f'<td class="g">{gpu}</td><td class="t">{html.escape(tables)}</td><td class="o">{opts}</td></tr>'
                )
        return (
            '<table class="matrix"><thead><tr><th>Step</th><th>What it does</th><th>GPU</th>'
            "<th>Tables</th><th>Options</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table>"
        )

    def step_cards(self) -> str:
        out = []
        for e in self.examples(app_only=True):
            page = self.href[self.data["example_pages"][e["name"]]]
            out.append(
                f'<div class="grp"><a href="{page}">{html.escape(self.where(e))}</a></div>'
            )
            for i, st in enumerate(e["steps"], 1):
                params = (
                    "".join(
                        f'<div class="pr"><span class="pf"><span class="pl">{html.escape(p["label"])}</span>'
                        f"<code>{html.escape(self.flag(p))}</code></span>"
                        f'<span class="pd">{html.escape(self.default_text(p))}</span>'
                        f'<span class="ph">{md(p["help"])}</span></div>'
                        for p in st["params"]
                    )
                    or '<div class="pr none">No options: the step always does the same thing.</div>'
                )
                gpu = '<span class="chip job">GPU</span>' if st["gpu"] else ""
                req = (
                    f'<div class="rq">{html.escape(st["requires"])}</div>'
                    if st["requires"]
                    else ""
                )
                out.append(
                    f'<div class="scard"><div class="sh"><span class="sn">{i}</span>'
                    f'<span class="sl">{html.escape(st["short"])}</span>'
                    f'<span class="sk">uv run {html.escape(st["key"])}</span>{gpu}</div>'
                    f'<div class="st">{md(st["title"])}</div>{req}'
                    f'<p class="sd">{md(st["description"])}</p><div class="sp">{params}</div></div>'
                )
        return "\n".join(out)

    def script_list(self) -> str:
        """Every console script: the steps by example, then the tools."""
        groups, listed = [], set()
        for e in self.examples():
            rows = "".join(
                f'<div class="se"><code>{html.escape(st["key"])}</code><span>{md(st["title"])}</span></div>'
                for st in e["steps"]
            )
            listed |= {st["key"] for st in e["steps"]}
            groups.append(
                f'<div class="sgroup"><div class="sg">{html.escape(self.where(e))}</div>{rows}</div>'
            )
        ops = {o["name"]: o["line"] for o in self.data["ops"]}
        rest = [name for name in self.repo["scripts"] if name not in listed]
        missing = [name for name in rest if name not in ops]
        if missing:
            raise KeyError(f"book.yaml ops has no line for {missing}")
        rows = "".join(
            f'<div class="se"><code>{html.escape(n)}</code><span>{html.escape(ops[n])}</span></div>'
            for n in sorted(rest, key=list(ops).index)
        )
        groups.append(
            f'<div class="sgroup"><div class="sg">Tools and the app</div>{rows}</div>'
        )
        if len(listed) + len(rest) != self.counts["scripts"]:
            raise ValueError("script list does not add up to counts.scripts")
        return '<div class="scripts">' + "".join(groups) + "</div>"

    def versions(self) -> str:
        v = self.repo["versions"]
        capture = self.data.get("captured", "")
        rows = [
            (
                "Repo",
                f"feature-engineering-examples at {v['commit']} ({v['commit_date']})",
            ),
            (
                "Build environment",
                f"lancedb {v['lancedb']} · pyarrow {v['pyarrow']} · streamlit {v['streamlit']}",
            ),
            (
                "Compatibility test",
                "Enterprise 1.18.0-beta.0 (d96aef7610a6), Python 3.12. "
                "Original definitions on lancedb 0.43.0b8 and native definitions on 0.43.0b15.",
            ),
            (
                "App walkthrough",
                f"Enterprise 1.17.0-beta.0 on {capture}. The CLI runs covered fineweb-embed, "
                "Product search, Images, PDFs, Audio and Video. The app ran fineweb-text-stats, "
                "stats and a cleanup dry run.",
            ),
            (
                "Screens",
                f"the app, 1440 px wide at 2x, captured {capture}, with hostnames, bucket paths "
                "and job owners masked",
            ),
            (
                "Recorded runs",
                "OpenAI figures from the README on 2026-11-10 (lancedb 0.42.0b9, openai 3.46.0). "
                "The debugging screenshot uses a job from 2026-11-21.",
            ),
            ("Reference docs", "LanceDB Enterprise 1.16.1, read 2026-12-14"),
        ]
        return (
            '<div class="vlist">'
            + "".join(
                f'<div class="vr"><span class="vk">{html.escape(k)}</span><span>{html.escape(t)}</span></div>'
                for k, t in rows
            )
            + "</div>"
        )

    def docs_sources(self) -> str:
        base = self.data["docs_base"]
        items = "".join(
            f'<li><a href="{html.escape(base + d["path"])}"><span class="dt">{html.escape(d["title"])}</span>'
            f'<span class="du">{html.escape(d["path"])}</span></a></li>'
            for d in self.data["docs"]
        )
        return (
            f'<div class="dbase">{html.escape(base)}</div><ol class="docs">{items}</ol>'
        )

    # ---- generated blocks ------------------------------------------------------

    def toc(self) -> str:
        """The contents: each part, then its pages with their blurbs."""
        out: list[str] = []
        for part_key, part in self.parts.items():
            entries = [
                p for p in self.order if p["part"] == part_key and p.get("toc", True)
            ]
            if not entries:
                continue
            out.append('<div class="toc-part">')
            if part.get("name"):
                out.append(
                    f'<div class="pl">{html.escape(part["label"])}</div>'
                    f"<h3>{html.escape(part['name'])}</h3>"
                )
            for p in entries:
                title = inline(self.title(p["key"]))
                blurb = inline(self.fill(p.get("blurb", ""), html_ok=False))
                out.append(
                    f'<a class="toc-entry" href="{self.href[p["key"]]}">'
                    f'<span><span class="t">{title}</span>'
                    f'<span class="b">{blurb}</span></span></a>'
                )
            out.append("</div>")
        return "\n".join(out)

    def finder(self) -> str:
        """The app's menus, each item linked to the page that covers it."""
        cols = []
        for menu in self.data["menus"]:
            rows = "".join(
                f'<a class="fi" href="{self.href[i["page"]]}">{html.escape(i["label"])}</a>'
                for i in menu["items"]
            )
            cols.append(
                f'<div><div class="m">{html.escape(menu["menu"])}</div>{rows}</div>'
            )
        return f'<div class="finder">{"".join(cols)}</div>'

    def glossary(self) -> str:
        def key(t: dict) -> str:
            return str(t.get("sort", t["term"])).strip("`").lower()

        out: list[str] = []
        letter = None
        for t in sorted(self.terms, key=key):
            first = key(t)[0].upper()
            if first != letter:
                letter = first
                out.append(f'<div class="letter">{letter}</div>')
            out.append(
                f'<div class="term" id="{html.escape(slug(t["term"]))}">'
                f'<span class="w">{inline(t["term"])}</span>'
                f'<span class="tag">{html.escape(t["tag"])}</span>'
                f"{inline(self.fill(t['def'], html_ok=False))}"
                f' <a class="ref" href="{self.href[t["page"]]}">{inline(self.title(t["page"]))}</a></div>'
            )
        return "\n".join(out)

    # ---- pages -------------------------------------------------------------------

    def sidebar(self, current: str) -> str:
        out = [
            '<nav class="sidenav" id="sidenav" aria-label="Contents">',
            f'<a class="home{" on" if current == "p01" else ""}" href="index.html">Contents</a>',
        ]
        for part_key, part in self.parts.items():
            entries = [p for p in self.order if p["part"] == part_key]
            if not entries:
                continue
            if part.get("name"):
                out.append(
                    f'<div class="np">{html.escape(part["label"])} · {html.escape(part["name"])}</div>'
                )
            for p in entries:
                on = ' class="on" aria-current="page"' if p["key"] == current else ""
                out.append(
                    f'<a{on} href="{self.href[p["key"]]}">{inline(self.title(p["key"]))}</a>'
                )
        out.append("</nav>")
        return "\n".join(out)

    def pager(self, key: str) -> str:
        keys = [p["key"] for p in self.order]
        i = keys.index(key) if key in keys else -1
        prev = keys[i - 1] if i > 0 else ("p01" if i == 0 else None)
        nxt = keys[i + 1] if 0 <= i < len(keys) - 1 else (keys[0] if i < 0 else None)

        def a(k: str | None, cls: str, label: str) -> str:
            if k is None:
                return "<span></span>"
            title = "Contents" if k == "p01" else inline(self.title(k))
            return f'<a class="{cls}" href="{self.href[k]}"><small>{label}</small><span>{title}</span></a>'

        return f'<nav class="pager">{a(prev, "prev", "Previous")}{a(nxt, "next", "Next")}</nav>'

    def sheet(self, page: dict, sid: str | None = None) -> str:
        classes = " ".join(["page", *page.get("class", "").split()])
        body = self.fill((HERE / "pages" / page["file"]).read_text())
        ident = f' id="{sid}"' if sid else ""
        return f'<section class="{classes}"{ident}>\n{body}\n</section>'

    def document(self, key: str, title: str, sheets: str) -> str:
        site = self.data["title"]
        full = site if key == "p01" else f"{title} · {site}"
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(full)}</title>
<link rel="icon" href="assets/lancedb-icon.svg">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{FONTS}">
<link rel="stylesheet" href="book.css">
<link rel="stylesheet" href="site.css">
<script src="site.js" defer></script>
</head>
<body class="site">
<header class="topbar">
  <button class="navtoggle" aria-controls="sidenav" aria-expanded="false">Contents</button>
  <a class="brand" href="index.html"><img src="assets/lancedb-logo.svg" alt="LanceDB"><span class="divider"></span><span>{html.escape(site)}</span></a>
  <span class="edition">{html.escape(self.data["edition"])}</span>
</header>
{self.sidebar(key)}
<main class="sheets">
{sheets}
{self.pager(key)}
</main>
</body>
</html>
"""

    def write(self, out: Path) -> list[str]:
        """Write every page into ``out``; return the file names written."""
        written = []
        cover, contents = self.by_key["p01"], self.by_key["p02"]
        pages = {
            "index.html": self.document(
                "p01",
                self.data["title"],
                self.sheet(cover) + "\n" + self.sheet(contents, "contents"),
            )
        }
        for p in self.order:
            pages[self.href[p["key"]]] = self.document(
                p["key"], self.title(p["key"]), self.sheet(p)
            )
        for name, text in pages.items():
            # JetBrains Mono has no ƒ (U+0192); set the app's column mark in Inter.
            # Only in text: a span inside an attribute (an alt) or the <title>
            # would break the tag or show as markup.
            text = FX.sub(lambda m: m.group(1) or FX_SPAN, text)
            (out / name).write_text(text)
            written.append(name)
        return written


FX = re.compile(r"(<title>.*?</title>|<[^>]*>)|ƒ", re.S)
FX_SPAN = '<span class="fx">ƒ</span>'


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.strip("`").lower()).strip("-")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(HERE / "build" / "site"))
    args = ap.parse_args()

    cache = HERE / "build" / "repo.json"
    repo = repo_data()
    if repo is None:
        if not cache.exists():
            sys.exit(f"no repo at {REPO} and no {cache}; set FE_REPO")
        print(f"warning: no repo at {REPO}; using {cache}", file=sys.stderr)
        repo = json.loads(cache.read_text())
    else:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(repo, indent=1))
    book = Book(repo=repo)
    stale = {
        k: (book.counts.get(k), v)
        for k, v in repo["counts"].items()
        if book.counts.get(k) != v
    }
    if stale:
        sys.exit(f"book.yaml counts differ from the repo (book, repo): {stale}")
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in ("book.css", "site.css", "site.js"):
        shutil.copy2(HERE / name, out / name)
    for folder in ("img", "assets"):
        shutil.copytree(HERE / folder, out / folder)
    written = book.write(out)
    print(f"{len(written)} pages written to {out}")


if __name__ == "__main__":
    main()
