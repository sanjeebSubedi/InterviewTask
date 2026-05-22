"""Google Drive fetcher (public Google Docs only).

Converts a /document/d/<ID>/... share URL into the plain-text export endpoint.
Anything other than a Google Doc (Slides, Sheets, generic Drive file) raises
a clear error.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

import httpx

from ..models import FetchedDocument, SourceSection


EXPORT_TEMPLATE = "https://docs.google.com/document/d/{doc_id}/export?format=txt"
USER_AGENT = "quizgen/0.1 (https://example.invalid)"
_DOC_ID_RE = re.compile(r"/document/d/([a-zA-Z0-9_-]+)")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _doc_id_from_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.netloc not in {"docs.google.com", "drive.google.com"}:
        raise ValueError(f"Not a Google Docs/Drive URL: {url}")
    match = _DOC_ID_RE.search(parsed.path)
    if not match:
        raise ValueError(
            "Only public Google Docs are supported "
            "(URL must contain /document/d/<ID>/...)"
        )
    return match.group(1)


def _split_by_markdown_headings(text: str, fallback_title: str) -> list[SourceSection]:
    lines = text.splitlines()
    sections: list[SourceSection] = []
    current_path = fallback_title
    buf: list[str] = []

    def _flush() -> None:
        nonlocal buf
        body = "\n".join(buf).strip()
        if body:
            sections.append(SourceSection(section_path=current_path, text=body))
        buf = []

    for line in lines:
        m = _MD_HEADING_RE.match(line)
        if m:
            _flush()
            current_path = f"{fallback_title} > {m.group(2).strip()}"
        else:
            buf.append(line)
    _flush()

    if not sections:
        sections.append(SourceSection(section_path=fallback_title, text=text.strip()))
    return sections


def fetch(url: str, *, client: httpx.Client | None = None) -> FetchedDocument:
    doc_id = _doc_id_from_url(url)
    endpoint = EXPORT_TEMPLATE.format(doc_id=doc_id)
    owns_client = client is None
    client = client or httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30)
    try:
        response = client.get(endpoint, follow_redirects=True)
        if response.status_code == 401 or response.status_code == 403:
            raise PermissionError(
                f"Google Doc {doc_id} is not publicly accessible (HTTP {response.status_code})"
            )
        response.raise_for_status()
        text = response.text
    finally:
        if owns_client:
            client.close()

    # Google's plain-text export starts with the doc title on its own line.
    first_line, _, rest = text.partition("\n")
    title = first_line.strip() or f"Google Doc {doc_id}"
    body = rest.strip() or text.strip()
    sections = _split_by_markdown_headings(body, fallback_title=title)
    return FetchedDocument(url=url, title=title, sections=sections)
