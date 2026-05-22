"""Fetcher dispatch by URL host."""

from __future__ import annotations

from urllib.parse import urlparse

import httpx

from ..models import FetchedDocument
from . import gdrive, web, wikipedia


def fetch(url: str, *, client: httpx.Client | None = None) -> FetchedDocument:
    parsed = urlparse(url)
    host = (parsed.netloc or "").lower()
    if host.endswith("wikipedia.org"):
        return wikipedia.fetch(url, client=client)
    if host in {"docs.google.com", "drive.google.com"}:
        return gdrive.fetch(url, client=client)
    return web.fetch(url, client=client)


__all__ = ["fetch", "wikipedia", "gdrive", "web"]
