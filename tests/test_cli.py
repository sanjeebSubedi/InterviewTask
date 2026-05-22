import json
from pathlib import Path
from uuid import UUID

import pytest
from click.testing import CliRunner

from quizgen import cli as cli_module
from quizgen.models import (
    MCQ,
    Citation,
    FetchedDocument,
    MCQOption,
    PlanDirective,
    SourceSection,
)
from quizgen.providers import LLMProvider


class ScriptedProvider(LLMProvider):
    name = "claude"
    model = "stub-claude"

    def __init__(self, queue):
        self.queue = list(queue)

    def complete_structured(self, system, user, response_model, *, max_retries=0):
        obj = self.queue.pop(0)
        if hasattr(obj, "model_dump"):
            return obj
        return response_model.model_validate(obj)


@pytest.fixture
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "quizgen.db"
    monkeypatch.setenv("QUIZGEN_DB", str(db_path))
    return db_path


def _stub_document(url: str) -> FetchedDocument:
    long_text = (
        "Photosynthesis is the process used by plants and other organisms to "
        "convert light energy into chemical energy that can later be released "
        "to fuel the organism's activities. Chlorophyll is the primary pigment "
        "used in photosynthesis to absorb light. " * 4
    )
    return FetchedDocument(
        url=url,
        title="Photosynthesis",
        sections=[
            SourceSection(section_path="Photosynthesis > Overview", text=long_text),
            SourceSection(section_path="Photosynthesis > Pigments", text=long_text),
        ],
    )


def _build_mcq() -> MCQ:
    return MCQ(
        question="Which pigment is the primary pigment used in photosynthesis?",
        options=[
            MCQOption(label="A", text="Hemoglobin"),
            MCQOption(label="B", text="Chlorophyll"),
            MCQOption(label="C", text="Keratin"),
            MCQOption(label="D", text="Melanin"),
        ],
        correct_label="B",
        citation=Citation(
            url="https://en.wikipedia.org/wiki/Photosynthesis",
            section="Photosynthesis > Pigments",
            quote="Chlorophyll is the primary pigment used in photosynthesis",
        ),
    )


def test_end_to_end_flow(isolated_db, monkeypatch: pytest.MonkeyPatch):
    # 1. Stub fetcher.
    monkeypatch.setattr(cli_module, "_fetch_url", _stub_document)

    # 2. Stub provider: planner directive + generator MCQ.
    queue = [PlanDirective(chunk_id=1, focus_topic="primary pigment"), _build_mcq()]
    provider = ScriptedProvider(queue)
    monkeypatch.setattr(cli_module, "_provider_factory", lambda name, model: provider)

    runner = CliRunner()

    # start-session
    res = runner.invoke(
        cli_module.cli,
        ["start-session", "--url", "https://en.wikipedia.org/wiki/Photosynthesis"],
    )
    assert res.exit_code == 0, res.output
    start_out = json.loads(res.output)
    assert start_out["provider"] == "claude"
    assert start_out["sources"][0]["title"] == "Photosynthesis"
    assert start_out["sources"][0]["n_chunks"] >= 1
    session_id = UUID(start_out["session_id"])

    # next-question
    res = runner.invoke(cli_module.cli, ["next-question", "--session", str(session_id)])
    assert res.exit_code == 0, res.output
    nq_out = json.loads(res.output)
    assert nq_out["session_id"] == str(session_id)
    assert "correct_label" not in nq_out
    assert "correct_answer" not in nq_out
    assert len(nq_out["options"]) == 4
    assert {o["label"] for o in nq_out["options"]} == {"A", "B", "C", "D"}
    question_id = UUID(nq_out["question_id"])

    # submit-answer (correct)
    res = runner.invoke(
        cli_module.cli,
        [
            "submit-answer",
            "--session",
            str(session_id),
            "--qid",
            str(question_id),
            "--choice",
            "B",
        ],
    )
    assert res.exit_code == 0, res.output
    sa_out = json.loads(res.output)
    assert sa_out["correct"] is True
    assert sa_out["correct_answer"] == "B"

    # submit-answer (wrong)
    res = runner.invoke(
        cli_module.cli,
        [
            "submit-answer",
            "--session",
            str(session_id),
            "--qid",
            str(question_id),
            "--choice",
            "A",
        ],
    )
    sa_out = json.loads(res.output)
    assert sa_out["correct"] is False
    assert sa_out["correct_answer"] == "B"


def test_prior_question_stems_passed_to_planner_and_generator(
    isolated_db, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(cli_module, "_fetch_url", _stub_document)

    # Two question rounds.
    queue = [
        PlanDirective(chunk_id=1, focus_topic="primary pigment"),
        _build_mcq(),
        PlanDirective(chunk_id=1, focus_topic="energy conversion"),
        _build_mcq(),
    ]
    captured_user_prompts: list[str] = []

    class CapturingProvider(ScriptedProvider):
        def complete_structured(self, system, user, response_model, *, max_retries=0):
            captured_user_prompts.append(user)
            return super().complete_structured(system, user, response_model, max_retries=max_retries)

    provider = CapturingProvider(queue)
    monkeypatch.setattr(cli_module, "_provider_factory", lambda name, model: provider)

    runner = CliRunner()
    res = runner.invoke(
        cli_module.cli,
        ["start-session", "--url", "https://en.wikipedia.org/wiki/Photosynthesis"],
    )
    assert res.exit_code == 0
    session_id = json.loads(res.output)["session_id"]

    res = runner.invoke(cli_module.cli, ["next-question", "--session", session_id])
    assert res.exit_code == 0
    first_question = json.loads(res.output)["question"]

    res = runner.invoke(cli_module.cli, ["next-question", "--session", session_id])
    assert res.exit_code == 0

    # The second-round planner + generator prompts should contain the first question stem.
    assert any(first_question in p for p in captured_user_prompts[2:])


def test_unknown_session_errors_cleanly(isolated_db):
    runner = CliRunner()
    res = runner.invoke(
        cli_module.cli,
        ["next-question", "--session", "00000000-0000-0000-0000-000000000000"],
    )
    assert res.exit_code == 2
    assert "not found" in json.loads(res.stderr)["error"] if hasattr(res, "stderr") else "not found" in res.output


def test_invalid_url_rejected_before_any_db_write(isolated_db):
    runner = CliRunner()
    res = runner.invoke(cli_module.cli, ["start-session", "--url", "not-a-url"])
    assert res.exit_code == 1
