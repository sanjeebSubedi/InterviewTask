"""Generic web fetcher for blog posts / arbitrary HTML pages.

Picks the main content container (<article>/<main>/largest text block) and
splits by h1/h2/h3 headings into sections.
"""

from __future__ import annotations

import httpx
from bs4 import BeautifulSoup, NavigableString, Tag

from ..models import FetchedDocument, SourceSection


USER_AGENT = "quizgen/0.1 (https://example.invalid)"


def _choose_main(soup: BeautifulSoup) -> Tag:
    for selector in ("article", "main", "[role=main]", "#content", ".post", ".entry-content"):
        tag = soup.select_one(selector)
        if tag and len(tag.get_text(strip=True)) > 200:
            return tag
    # Largest <div> or <section> by text length.
    candidates = soup.find_all(["div", "section"])
    if candidates:
        return max(candidates, key=lambda t: len(t.get_text(strip=True)))
    return soup.body or soup


def _clean(tag: Tag) -> str:
    for sub in tag.find_all(["script", "style", "nav", "aside", "footer", "form", "noscript"]):
        sub.decompose()
    return tag.get_text(separator="\n", strip=True)


def _extract_title(soup: BeautifulSoup, main: Tag) -> str:
    h1 = main.find("h1") or soup.find("h1")
    if h1 and h1.get_text(strip=True):
        return h1.get_text(strip=True)
    if soup.title and soup.title.text.strip():
        return soup.title.text.strip()
    return "Untitled"


def fetch(url: str, *, client: httpx.Client | None = None) -> FetchedDocument:
    owns_client = client is None
    client = client or httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30)
    try:
        response = client.get(url, follow_redirects=True)
        response.raise_for_status()
        html = response.text
    finally:
        if owns_client:
            client.close()

    soup = BeautifulSoup(html, "html.parser")
    main = _choose_main(soup)
    title = _extract_title(soup, main)

    # Remove noise inside main before walking.
    for sub in main.find_all(["script", "style", "nav", "aside", "footer", "form", "noscript"]):
        sub.decompose()

    sections: list[SourceSection] = []
    current_path = title
    buf: list[str] = []

    def _flush() -> None:
        nonlocal buf
        body = "\n".join(t for t in buf if t).strip()
        if body:
            sections.append(SourceSection(section_path=current_path, text=body))
        buf = []

    for el in main.descendants:
        if isinstance(el, NavigableString):
            continue
        if not isinstance(el, Tag):
            continue
        if el.name in {"h1", "h2", "h3"}:
            _flush()
            heading = el.get_text(strip=True)
            current_path = f"{title} > {heading}" if heading and heading != title else title
        elif el.name in {"p", "li", "blockquote"}:
            text = el.get_text(separator=" ", strip=True)
            if text:
                buf.append(text)
    _flush()

    if not sections:
        sections.append(SourceSection(section_path=title, text=_clean(main)))

    return FetchedDocument(url=url, title=title, sections=sections)
