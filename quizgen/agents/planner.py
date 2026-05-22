"""Planner agent — picks the next chunk_id and a focus_topic."""

from __future__ import annotations

from ..models import Chunk, PlanDirective, PlannerInput
from ..prompts import PLANNER_SYSTEM, PLANNER_USER_TEMPLATE
from ..providers import LLMProvider, ProviderError


CHUNK_PREVIEW_CHARS = 200
MAX_RETRIES = 2


def _summarize(chunks: list[Chunk]) -> str:
    lines = []
    for c in chunks:
        preview = c.text.strip().replace("\n", " ")
        if len(preview) > CHUNK_PREVIEW_CHARS:
            preview = preview[:CHUNK_PREVIEW_CHARS].rstrip() + "..."
        lines.append(f"- id={c.id} section={c.section_path!r} preview={preview!r}")
    return "\n".join(lines) if lines else "(none)"


def _format_prior(stems: list[str]) -> str:
    if not stems:
        return "(none yet)"
    return "\n".join(f"- {s}" for s in stems)


class PlannerAgent:
    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def plan(self, payload: PlannerInput) -> PlanDirective:
        valid_ids = {c.id for c in payload.available_chunks}
        chunk_summaries = _summarize(payload.available_chunks)
        prior = _format_prior(payload.prior_question_stems)
        user = PLANNER_USER_TEMPLATE.format(
            chunk_summaries=chunk_summaries,
            prior_question_stems=prior,
        )

        attempt = 0
        last_err: Exception | None = None
        extra_note = ""
        while attempt <= MAX_RETRIES:
            directive = self.provider.complete_structured(
                PLANNER_SYSTEM,
                user + extra_note,
                PlanDirective,
                max_retries=0,
            )
            if directive.chunk_id in valid_ids:
                return directive
            last_err = ValueError(
                f"chunk_id {directive.chunk_id} is not in available chunks "
                f"({sorted(valid_ids)})"
            )
            extra_note = (
                "\n\nYour previous response used an invalid chunk_id "
                f"({directive.chunk_id}). Valid chunk_ids are: "
                f"{sorted(valid_ids)}. Choose one of those."
            )
            attempt += 1
        raise ProviderError(f"PlannerAgent failed: {last_err}")
