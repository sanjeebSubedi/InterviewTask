"""Section-aware chunker.

Splits a FetchedDocument into ChunkDrafts capped at ~MAX_CHARS each. Long
sections are split on paragraph boundaries (then sentence boundaries if a
single paragraph still exceeds the cap) while preserving the section_path.
"""

from __future__ import annotations

import re

from .models import ChunkDraft, FetchedDocument


MAX_CHARS = 6000  # ~1500 tokens at 4 chars/token
MIN_CHARS = 80    # drop sections smaller than this (likely empty / nav text)

_PARAGRAPH_RE = re.compile(r"\n\s*\n")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def _split_oversize(text: str, cap: int) -> list[str]:
    """Split `text` into pieces each <= cap chars, preferring paragraph then sentence boundaries."""
    text = text.strip()
    if len(text) <= cap:
        return [text]

    pieces: list[str] = []
    buf = ""
    for paragraph in _PARAGRAPH_RE.split(text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) > cap:
            # Flush buf, then sentence-split the paragraph.
            if buf:
                pieces.append(buf.strip())
                buf = ""
            sub_buf = ""
            for sentence in _SENTENCE_RE.split(paragraph):
                sentence = sentence.strip()
                if not sentence:
                    continue
                candidate = (sub_buf + " " + sentence).strip() if sub_buf else sentence
                if len(candidate) <= cap:
                    sub_buf = candidate
                else:
                    if sub_buf:
                        pieces.append(sub_buf)
                    # If a single sentence still exceeds the cap, hard-cut it.
                    while len(sentence) > cap:
                        pieces.append(sentence[:cap])
                        sentence = sentence[cap:]
                    sub_buf = sentence
            if sub_buf:
                pieces.append(sub_buf)
            continue

        candidate = (buf + "\n\n" + paragraph).strip() if buf else paragraph
        if len(candidate) <= cap:
            buf = candidate
        else:
            pieces.append(buf.strip())
            buf = paragraph
    if buf:
        pieces.append(buf.strip())
    return pieces


def chunk_document(doc: FetchedDocument, max_chars: int = MAX_CHARS) -> list[ChunkDraft]:
    """Convert a FetchedDocument into an ordered list of ChunkDrafts."""
    drafts: list[ChunkDraft] = []
    position = 0
    for section in doc.sections:
        text = section.text.strip()
        if len(text) < MIN_CHARS:
            continue
        for piece in _split_oversize(text, max_chars):
            if len(piece) < MIN_CHARS:
                continue
            drafts.append(
                ChunkDraft(section_path=section.section_path, position=position, text=piece)
            )
            position += 1
    return drafts
