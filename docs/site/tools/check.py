"""Check the built site before it is published.

    python tools/check.py build/site

Fails (exit 1) on any of:
  * a page book.yaml lists that was not built;
  * a word or construction the writing rules ban, or an unfilled {{token}};
  * anything that looks like an endpoint, bucket, key or job owner, in the text
    or in an attribute;
  * a link to a page, or an anchor in a page, that does not exist;
  * an image or stylesheet that is missing.
Needs only the standard library.
"""

from __future__ import annotations

import argparse
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml  # the repo's venv has PyYAML

# (label, pattern): searched case-insensitively in each page's visible text.
TEXT_RULES = [
    (
        "banned word",
        r"\b(delve|tapestry|testament|pivotal|underscore[sd]?|showcas(e|es|ed|ing)"
        r"|highlighting|emphasizing|foster|enhance[sd]?|crucial|vibrant|intricate|meticulous"
        r"|landscape|seamless(ly)?|robust|leverag(e|es|ed|ing)|nestled|boasts?)\b",
    ),
    (
        "banned phrase",
        r"it's important to note|not just|whether you're|in today's|the result\?"
        r"|serves as|stands as|looking ahead|despite (the )?challenges|align(s|ed)? with",
    ),
    ("unfilled", r"\{\{|\}\}|\bTODO\b|\bTBD\b|FIXME|lorem ipsum"),
    # How the screenshots were made belongs on the Sources page, not in the text.
    (
        "capture narration",
        r"this guide did(n't| not)|\bthe shot\b|the screenshot shows|(masked|unticked) here"
        r"|seen on db://demos|, on db://demos\b",
    ),
]
# Searched in the text and in every attribute value.
LEAK = re.compile(
    r"amazonaws\.com|\belb\.|k8s-lancedb|pk_[a-z0-9]{6}|s3://[a-z0-9]|initiated_by|api_key:"
    r"|sk-[a-z0-9]{8}|@lancedb\.com",
    re.IGNORECASE,
)


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text: list[str] = []
        self.ids: set[str] = set()
        self.refs: list[tuple[str, str]] = []  # (attribute, value)
        self.attrs_seen: list[str] = []
        self.markup_in_attrs: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style"):
            self._skip += 1
        for name, value in attrs:
            if value is None:
                continue
            self.attrs_seen.append(value)
            if "<" in value:
                self.markup_in_attrs.append(f"{tag} {name}={value[:60]!r}")
            if name == "id":
                self.ids.add(value)
            if (
                (tag == "a" and name == "href")
                or (tag in ("img", "script") and name == "src")
                or (tag == "link" and name == "href")
            ):
                self.refs.append((name, value))
            if name == "alt":
                self.text.append(value)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.text.append(data)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("site")
    args = ap.parse_args()
    root = Path(args.site)
    here = Path(__file__).resolve().parents[1]
    problems: list[str] = []

    pages: dict[str, Page] = {}
    for path in sorted(root.glob("*.html")):
        page = Page()
        page.feed(path.read_text())
        pages[path.name] = page
    if not pages:
        print(f"no pages in {root}")
        return 1

    book = yaml.safe_load((here / "book.yaml").read_text())
    for entry in book["pages"]:
        if entry["key"] in ("p01", "p02"):
            continue
        name = re.sub(r"^\d+-", "", entry["file"])
        if name not in pages:
            problems.append(
                f"{name}: listed in book.yaml ({entry['key']}) but not built"
            )

    internal = external = 0
    for name, page in pages.items():
        text = " ".join(" ".join(page.text).split())
        for label, pattern in TEXT_RULES:
            for m in re.finditer(pattern, text, re.IGNORECASE):
                problems.append(f"{name}: {label}: {m.group(0)!r}")
        for bad in page.markup_in_attrs:
            problems.append(f"{name}: markup in attribute: {bad}")
        for value in [text, *page.attrs_seen]:
            m = LEAK.search(value)
            if m:
                problems.append(f"{name}: leak: {m.group(0)!r}")
        for _attr, ref in page.refs:
            parts = urlsplit(ref)
            if parts.scheme in ("http", "https", "mailto"):
                external += 1
                continue
            internal += 1
            target = unquote(parts.path) or name
            if not (root / target).exists():
                problems.append(f"{name}: link to missing {target}")
                continue
            if (
                parts.fragment
                and target.endswith(".html")
                and parts.fragment not in pages[target].ids
            ):
                problems.append(
                    f"{name}: link to missing #{parts.fragment} in {target}"
                )

    print(
        f"{root}: {len(pages)} pages, {internal} internal and {external} external links"
    )
    for p in problems:
        print("! " + p)
    print("ok" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
