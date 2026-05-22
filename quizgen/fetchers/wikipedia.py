"""Wikipedia fetcher using the public REST HTML endpoint.

Splits the article by h2/h3 headings, building a section_path like
"<page title> > <h2> > <h3>".
"""

from __future__ import annotations

from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup, Tag

from ..models import FetchedDocument, SourceSection


REST_HTML_TEMPLATE = "https://{lang}.wikipedia.org/api/rest_v1/page/html/{title}"
USER_AGENT = "quizgen/0.1 (https://example.invalid)"
_SKIP_SECTIONS = {"References", "External links", "See also", "Notes", "Further reading", "Bibliography"}


def _parse_wikipedia_url(url: str) -> tuple[str, str]:
    """Return (lang, title) parsed from a Wikipedia URL.

    Accepts both forms:
      - https://en.wikipedia.org/wiki/<Title>
      - https://en.wikipedia.org/w/index.php?title=<Title>[&...]
    """
    parsed = urlparse(url)
    host_parts = parsed.netloc.split(".")
    lang = host_parts[0] if host_parts and host_parts[0] != "wikipedia" else "en"
    title: str | None = None
    if parsed.path.startswith("/wiki/"):
        title = unquote(parsed.path[len("/wiki/"):])
    elif parsed.path in {"/w/index.php", "/w/"}:
        qs_title = parse_qs(parsed.query).get("title", [""])[0]
        title = qs_title.replace(" ", "_") if qs_title else None
    if not title:
        raise ValueError(
            f"Unsupported Wikipedia URL: {url} "
            "(expected /wiki/<Title> or /w/index.php?title=<Title>)"
        )
    return lang, title


def _clean_section_text(container: Tag) -> str:
    for tag in container.find_all(["table", "style", "script", "sup"]):
        tag.decompose()
    # Drop edit links, citation markers, etc.
    for tag in container.select(".mw-editsection, .reference, .noprint"):
        tag.decompose()
    text = container.get_text(separator="\n", strip=True)
    # Collapse runs of blank lines.
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def fetch(url: str, *, client: httpx.Client | None = None) -> FetchedDocument:
    lang, title = _parse_wikipedia_url(url)
    endpoint = REST_HTML_TEMPLATE.format(lang=lang, title=title)
    owns_client = client is None
    client = client or httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30)
    try:
        response = client.get(endpoint, follow_redirects=True)
        response.raise_for_status()
        html = response.text
    finally:
        if owns_client:
            client.close()

    soup = BeautifulSoup(html, "html.parser")
    page_title = title.replace("_", " ")
    if soup.title and soup.title.text.strip():
        page_title = soup.title.text.strip()

    body = soup.find("body") or soup
    sections: list[SourceSection] = []

    # Lead: everything before the first <section> or first h2/h3.
    lead_buf: list[str] = []
    for child in body.children:
        if isinstance(child, Tag) and child.name in {"h2", "h3", "section"}:
            break
        if isinstance(child, Tag):
            lead_buf.append(_clean_section_text(child))
    lead_text = "\n".join(t for t in lead_buf if t).strip()
    if lead_text:
        sections.append(SourceSection(section_path=page_title, text=lead_text))

    current_h2: str | None = None
    current_h3: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        nonlocal buf
        if not buf:
            return
        path_parts = [page_title]
        if current_h2 and current_h2 not in _SKIP_SECTIONS:
            path_parts.append(current_h2)
        if current_h3:
            path_parts.append(current_h3)
        text = "\n".join(t for t in buf if t).strip()
        if text and (current_h2 is None or current_h2 not in _SKIP_SECTIONS):
            sections.append(SourceSection(section_path=" > ".join(path_parts), text=text))
        buf = []

    # Walk all descendants in order so we don't miss content inside <section> wrappers.
    for el in body.find_all(["h2", "h3", "p", "ul", "ol"]):
        if el.name == "h2":
            _flush()
            current_h2 = el.get_text(strip=True)
            current_h3 = None
        elif el.name == "h3":
            _flush()
            current_h3 = el.get_text(strip=True)
        else:
            buf.append(_clean_section_text(el))
    _flush()

    if not sections:
        # Fallback so the FetchedDocument validator is happy.
        sections.append(SourceSection(section_path=page_title, text=body.get_text(" ", strip=True)))

    return FetchedDocument(url=url, title=page_title, sections=sections)
