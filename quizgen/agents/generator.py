"""Generator agent — produces an MCQ from a chunk + planner directive."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

from ..models import MCQ, GeneratorInput
from ..prompts import GENERATOR_SYSTEM, GENERATOR_USER_TEMPLATE
from ..providers import LLMProvider, ProviderError


MAX_RETRIES = 2
FUZZY_COVERAGE_THRESHOLD = 0.75

_WS_RE = re.compile(r"\s+")
_CITATION_MARKER_RE = re.compile(r"\[\d+\]|\[citation needed\]|\[edit\]", re.IGNORECASE)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_UNICODE_REPLACEMENTS = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "–": "-", "—": "-", "−": "-",
    " ": " ", " ": " ", " ": " ", "​": "",
    "…": "...",
}


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for src, dst in _UNICODE_REPLACEMENTS.items():
        if src in text:
            text = text.replace(src, dst)
    text = _CITATION_MARKER_RE.sub("", text)
    text = _WS_RE.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    return text.strip().lower()


def _quote_grounded(quote: str, source: str) -> bool:
    qn = _normalize(quote)
    if not qn:
        return False
    sn = _normalize(source)
    if qn in sn:
        return True
    # Fuzzy fallback: longest contiguous matching substring must cover most of the quote.
    matcher = SequenceMatcher(None, sn, qn, autojunk=False)
    match = matcher.find_longest_match(0, len(sn), 0, len(qn))
    if not match.size:
        return False
    return match.size / len(qn) >= FUZZY_COVERAGE_THRESHOLD


def _format_prior(stems: list[str]) -> str:
    if not stems:
        return "(none yet)"
    return "\n".join(f"- {s}" for s in stems)


class GeneratorAgent:
    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def generate(self, payload: GeneratorInput) -> MCQ:
        chunk = payload.chunk
        user = GENERATOR_USER_TEMPLATE.format(
            url=str(chunk.url),
            section_path=chunk.section_path,
            focus_topic=payload.directive.focus_topic,
            chunk_text=chunk.text,
            prior_question_stems=_format_prior(payload.prior_question_stems),
        )

        attempt = 0
        last_err: Exception | None = None
        extra_note = ""
        while attempt <= MAX_RETRIES:
            mcq = self.provider.complete_structured(
                GENERATOR_SYSTEM,
                user + extra_note,
                MCQ,
                max_retries=0,
            )
            if _quote_grounded(mcq.citation.quote, chunk.text):
                # Force the citation URL/section to match the chunk we actually used.
                mcq.citation.url = chunk.url
                mcq.citation.section = chunk.section_path
                return mcq
            last_err = ValueError(
                "citation.quote is not grounded in the source chunk"
            )
            extra_note = (
                "\n\nYour previous citation.quote could not be found in the "
                "SOURCE TEXT. Copy a short exact substring (5-200 chars) "
                "directly from the SOURCE TEXT above, preserving its exact "
                "wording and punctuation."
            )
            attempt += 1
        raise ProviderError(f"GeneratorAgent failed: {last_err}")
