#!/usr/bin/env python3
from __future__ import annotations

import html
import json
import re
import shutil
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import markdown


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "website"
OUTPUT = ROOT / "docs"
PAGE_GROUPS = [
    ("Welcome", [("Introduction", "index")]),
    ("Getting started", [("Install and quick start", "getting-started"), ("How it works", "concepts")]),
    ("Building a fit", [("Data", "data"), ("Fitting", "fitting"), ("Parameters", "parameters")]),
    ("After the fit", [("Results and plots", "results"), ("Orbit model", "orbit")]),
    ("Examples", [("Examples", "examples")]),
    ("Reference", [("Reference", "reference")]),
]
PAGE_SLUGS = {slug for _, pages in PAGE_GROUPS for _, slug in pages}
LINK_RE = re.compile(r"\]\(([^)]+\.md(?:#[^)]+)?)\)")


@dataclass
class Heading:
    level: int
    id: str
    title: str


@dataclass
class Page:
    slug: str
    title: str
    html: str
    headings: list[Heading]


class HeadingParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.headings: list[Heading] = []
        self._active_tag: str | None = None
        self._active_id = ""
        self._active_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"h2", "h3"}:
            self._active_tag = tag
            self._active_id = dict(attrs).get("id") or ""
            self._active_parts = []

    def handle_data(self, data: str) -> None:
        if self._active_tag is not None:
            self._active_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == self._active_tag:
            self.headings.append(
                Heading(
                    level=int(tag[1]),
                    id=self._active_id,
                    title="".join(self._active_parts).strip(),
                )
            )
            self._active_tag = None


def route(current: str, destination: str) -> str:
    current_dir = "" if current == "index" else current
    destination_dir = "" if destination == "index" else destination
    root = "." if not current_dir else ".."
    return f"{root}/{destination_dir}/" if destination_dir else f"{root}/"


def rewrite_links(source: str, current: str) -> str:
    def replace(match: re.Match[str]) -> str:
        target = match.group(1)
        name, separator, fragment = target.partition("#")
        destination = Path(name).stem
        if destination not in PAGE_SLUGS:
            raise ValueError(f"Unknown Markdown page link: {target}")
        return f"]({route(current, destination)}{separator}{fragment})"

    return LINK_RE.sub(replace, source)


def render_nav(current: str) -> str:
    groups = []
    for title, pages in PAGE_GROUPS:
        links = []
        for label, slug in pages:
            active = ' class="active" aria-current="page"' if slug == current else ""
            links.append(
                f'<a href="{route(current, slug)}"{active}>{html.escape(label)}</a>'
            )
        groups.append(f"<h6>{html.escape(title)}</h6>\n" + "\n".join(links))
    return "\n".join(groups)


def render_toc(headings: list[Heading]) -> str:
    links = []
    for heading in headings:
        title = html.escape(heading.title)
        anchor = html.escape(heading.id, quote=True)
        links.append(f'<a class="level-{heading.level}" href="#{anchor}">{title}</a>')
    return '<h6>On this page</h6>\n' + "\n".join(links) if links else ""


def main() -> None:
    layout = (SOURCE / "layout.html").read_text(encoding="utf-8")
    for generated in (OUTPUT / "assets", OUTPUT / "index"):
        if generated.is_dir():
            shutil.rmtree(generated)
    for generated in (OUTPUT / "404.html", OUTPUT / "search.json", OUTPUT / "sitemap.xml"):
        if generated.exists():
            generated.unlink()

    markdown_files = {path.stem: path for path in SOURCE.glob("*.md")}
    if set(markdown_files) != PAGE_SLUGS:
        missing = sorted(PAGE_SLUGS - set(markdown_files))
        unexpected = sorted(set(markdown_files) - PAGE_SLUGS)
        raise ValueError(f"Page list mismatch; missing={missing}, unexpected={unexpected}")

    pages: list[Page] = []
    for _, group_pages in PAGE_GROUPS:
        for _, slug in group_pages:
            source = markdown_files[slug].read_text(encoding="utf-8")
            title = next(
                (line[2:].strip() for line in source.splitlines() if line.startswith("# ")),
                None,
            )
            if not title:
                raise ValueError(f"Page is missing a top-level heading: {markdown_files[slug]}")
            rendered = markdown.markdown(
                rewrite_links(source, slug),
                extensions=["extra", "toc"],
            )
            parser = HeadingParser()
            parser.feed(rendered)
            pages.append(Page(slug, title, rendered, parser.headings))

    for page in pages:
        current = page.slug
        search_index = []
        for entry in pages:
            href = route(current, entry.slug)
            search_index.append(
                {
                    "title": entry.title,
                    "hint": "Page",
                    "href": href,
                    "text": entry.title.lower(),
                }
            )
            for heading in entry.headings:
                title = heading.title
                search_index.append(
                    {
                        "title": title,
                        "hint": entry.title,
                        "href": href + "#" + heading.id,
                        "text": title.lower(),
                    }
                )
        search_json = json.dumps(search_index, ensure_ascii=False)
        search_json = search_json.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
        page_html = layout
        replacements = {
            "{{TITLE}}": html.escape(page.title),
            "{{ROOT}}": "." if current == "index" else "..",
            "{{SLUG}}": html.escape(current or "introduction", quote=True),
            "{{NAV}}": render_nav(current),
            "{{TOC}}": render_toc(page.headings),
            "{{CONTENT}}": page.html,
            "{{SEARCH_INDEX}}": search_json,
        }
        for token, value in replacements.items():
            page_html = page_html.replace(token, value)

        page_dir = OUTPUT if current == "index" else OUTPUT / current
        page_dir.mkdir(parents=True, exist_ok=True)
        (page_dir / "index.html").write_text(page_html, encoding="utf-8")

    shutil.copy2(SOURCE / "assets" / "favicon.svg", OUTPUT / "favicon.svg")
    shutil.copy2(SOURCE / "assets" / "parameters.js", OUTPUT / "parameters.js")


if __name__ == "__main__":
    main()
