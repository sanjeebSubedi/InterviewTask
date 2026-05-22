from uuid import UUID, uuid4

import pytest
from pydantic import BaseModel

from quizgen.agents.generator import GeneratorAgent
from quizgen.agents.planner import PlannerAgent
from quizgen.models import (
    MCQ,
    Chunk,
    Citation,
    GeneratorInput,
    MCQOption,
    PlanDirective,
    PlannerInput,
)
from quizgen.providers import LLMProvider, ProviderError


class _ScriptedProvider(LLMProvider):
    name = "claude"
    model = "stub"

    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.calls = []

    def complete_structured(self, system, user, response_model, *, max_retries=0):
        self.calls.append((system, user, response_model))
        next_obj = self.scripted.pop(0)
        if isinstance(next_obj, BaseModel):
            return next_obj
        return response_model.model_validate(next_obj)


SESSION_ID = uuid4()


def _chunk(cid: int, text: str = "Photosynthesis is how plants make food from sunlight.") -> Chunk:
    return Chunk(
        id=cid,
        session_id=SESSION_ID,
        url="https://example.com/x",
        section_path=f"X > Section {cid}",
        position=cid - 1,
        text=text,
    )


def _mcq(quote: str, *, correct: str = "B") -> MCQ:
    return MCQ(
        question="Which pigment absorbs light during photosynthesis?",
        options=[
            MCQOption(label="A", text="Hemoglobin"),
            MCQOption(label="B", text="Chlorophyll"),
            MCQOption(label="C", text="Keratin"),
            MCQOption(label="D", text="Melanin"),
        ],
        correct_label=correct,
        citation=Citation(url="https://example.com/x", section="X > Section 1", quote=quote),
    )


def test_planner_returns_directive_with_valid_chunk_id():
    provider = _ScriptedProvider([PlanDirective(chunk_id=2, focus_topic="light reactions")])
    agent = PlannerAgent(provider)
    directive = agent.plan(PlannerInput(available_chunks=[_chunk(1), _chunk(2)], prior_question_stems=[]))
    assert directive.chunk_id == 2
    assert directive.focus_topic == "light reactions"


def test_planner_retries_when_chunk_id_is_invalid():
    provider = _ScriptedProvider(
        [
            PlanDirective(chunk_id=99, focus_topic="oops"),       # invalid
            PlanDirective(chunk_id=1, focus_topic="recovered"),    # valid
        ]
    )
    agent = PlannerAgent(provider)
    directive = agent.plan(PlannerInput(available_chunks=[_chunk(1)], prior_question_stems=["prior?"]))
    assert directive.chunk_id == 1
    assert len(provider.calls) == 2
    assert "invalid chunk_id" in provider.calls[1][1]


def test_planner_raises_after_repeated_invalid_chunk_ids():
    provider = _ScriptedProvider(
        [PlanDirective(chunk_id=99, focus_topic=f"bad{i}") for i in range(5)]
    )
    agent = PlannerAgent(provider)
    with pytest.raises(ProviderError):
        agent.plan(PlannerInput(available_chunks=[_chunk(1)], prior_question_stems=[]))


def test_generator_returns_mcq_when_quote_is_verbatim():
    chunk = _chunk(1)
    provider = _ScriptedProvider([_mcq(quote="Photosynthesis is how plants make food")])
    agent = GeneratorAgent(provider)
    out = agent.generate(
        GeneratorInput(
            chunk=chunk,
            directive=PlanDirective(chunk_id=1, focus_topic="photosynthesis basics"),
            prior_question_stems=[],
        )
    )
    assert out.correct_label == "B"
    # Citation url/section get pinned to the actual chunk values.
    assert str(out.citation.url) == str(chunk.url)
    assert out.citation.section == chunk.section_path


def test_generator_retries_when_quote_not_in_source():
    chunk = _chunk(1)
    provider = _ScriptedProvider(
        [
            _mcq(quote="THIS QUOTE IS NOT IN THE TEXT"),      # invalid
            _mcq(quote="plants make food from sunlight"),     # valid (case-insensitive substring)
        ]
    )
    agent = GeneratorAgent(provider)
    out = agent.generate(
        GeneratorInput(
            chunk=chunk,
            directive=PlanDirective(chunk_id=1, focus_topic="photosynthesis"),
            prior_question_stems=["What is photosynthesis?"],
        )
    )
    assert "plants make food" in out.citation.quote.lower()
    assert len(provider.calls) == 2
    assert "could not be found" in provider.calls[1][1]


def test_generator_accepts_quotes_with_smart_quotes_and_citation_markers():
    source = (
        "Austin’s population grew rapidly[1] in the late 1800s—partly "
        "due to railroad expansion."
    )
    chunk = _chunk(1, text=source)
    # LLM emits the same sentence with straight ASCII quotes, no citation marker,
    # and a hyphen instead of an em-dash.
    llm_quote = "Austin's population grew rapidly in the late 1800s-partly due to railroad expansion."
    provider = _ScriptedProvider([_mcq(quote=llm_quote)])
    agent = GeneratorAgent(provider)
    out = agent.generate(
        GeneratorInput(
            chunk=chunk,
            directive=PlanDirective(chunk_id=1, focus_topic="population growth"),
            prior_question_stems=[],
        )
    )
    assert out.citation.quote == llm_quote
    assert len(provider.calls) == 1  # no retry needed


def test_generator_passes_prior_stems_into_prompt():
    chunk = _chunk(1)
    provider = _ScriptedProvider([_mcq(quote="Photosynthesis is")])
    agent = GeneratorAgent(provider)
    prior = ["What process makes food?", "Where does light energy come from?"]
    agent.generate(
        GeneratorInput(
            chunk=chunk,
            directive=PlanDirective(chunk_id=1, focus_topic="photosynthesis"),
            prior_question_stems=prior,
        )
    )
    rendered = provider.calls[0][1]
    for stem in prior:
        assert stem in rendered
