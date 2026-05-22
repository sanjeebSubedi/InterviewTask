from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, HttpUrl, model_validator


Choice = Literal["A", "B", "C", "D"]
ProviderName = Literal["claude", "ollama"]


class StartSessionInput(BaseModel):
    urls: list[HttpUrl] = Field(min_length=1)
    provider: ProviderName = "claude"
    model: str | None = None


class NextQuestionInput(BaseModel):
    session_id: UUID


class SubmitAnswerInput(BaseModel):
    session_id: UUID
    question_id: UUID
    choice: Choice


class SourceSection(BaseModel):
    section_path: str
    text: str


class FetchedDocument(BaseModel):
    url: HttpUrl
    title: str
    sections: list[SourceSection] = Field(min_length=1)


class ChunkDraft(BaseModel):
    """A chunk produced by the chunker, before it has been written to SQLite."""

    section_path: str
    position: int
    text: str = Field(min_length=1)


class Chunk(BaseModel):
    id: int
    session_id: UUID
    url: HttpUrl
    section_path: str
    position: int
    text: str


class PlannerInput(BaseModel):
    available_chunks: list[Chunk] = Field(min_length=1)
    prior_question_stems: list[str] = Field(default_factory=list)


class PlanDirective(BaseModel):
    chunk_id: int
    focus_topic: str = Field(min_length=3, max_length=120)


class GeneratorInput(BaseModel):
    chunk: Chunk
    directive: PlanDirective
    prior_question_stems: list[str] = Field(default_factory=list)


class MCQOption(BaseModel):
    label: Choice
    text: str = Field(min_length=1)


class Citation(BaseModel):
    url: HttpUrl
    section: str
    quote: str = Field(min_length=5)


class MCQ(BaseModel):
    question: str = Field(min_length=5)
    options: list[MCQOption] = Field(min_length=4, max_length=4)
    correct_label: Choice
    citation: Citation

    @model_validator(mode="after")
    def _labels_must_be_abcd(self) -> "MCQ":
        labels = sorted(o.label for o in self.options)
        if labels != ["A", "B", "C", "D"]:
            raise ValueError("options must use labels A, B, C, D exactly once")
        return self


class SessionSourceSummary(BaseModel):
    url: HttpUrl
    title: str
    n_chunks: int


class StartSessionOutput(BaseModel):
    session_id: UUID
    provider: ProviderName
    model: str
    sources: list[SessionSourceSummary]


class NextQuestionOutput(BaseModel):
    question_id: UUID
    session_id: UUID
    question: str
    options: list[MCQOption]
    citation: Citation


class SubmitAnswerOutput(BaseModel):
    question_id: UUID
    chosen: Choice
    correct: bool
    correct_answer: Choice


class SessionRow(BaseModel):
    id: UUID
    provider: ProviderName
    model: str
    created_at: datetime


class QuestionRow(BaseModel):
    id: UUID
    session_id: UUID
    chunk_id: int
    question_text: str
    correct_label: Choice
    citation_url: HttpUrl
    citation_section: str
    citation_quote: str
    created_at: datetime
