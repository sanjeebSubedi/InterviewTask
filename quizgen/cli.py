"""Click CLI for quizgen.

Two layers:

* `_do_start_session`, `_do_next_question`, `_do_submit_answer` are pure helpers
  that raise `QuizGenError` on failure. They are reused by both the JSON-emitting
  subcommands and the interactive `play` command.
* The Click subcommands (start-session / next-question / submit-answer / etc.)
  wrap those helpers and emit JSON envelopes for scripting.
* `play` (default when `quizgen` is run with no subcommand) wraps the same
  helpers in an interactive REPL.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Callable
from uuid import UUID, uuid4

import click
from pydantic import BaseModel, ValidationError

from . import db, fetchers
from .agents.generator import GeneratorAgent
from .agents.planner import PlannerAgent
from .chunking import chunk_document
from .models import (
    GeneratorInput,
    NextQuestionInput,
    NextQuestionOutput,
    PlannerInput,
    ProviderName,
    StartSessionInput,
    StartSessionOutput,
    SubmitAnswerInput,
    SubmitAnswerOutput,
)
from .providers import LLMProvider, create_provider


# Allow tests to inject a fake provider factory and a fake fetcher.
_provider_factory: Callable[[str, str | None], LLMProvider] = create_provider
_fetch_url = fetchers.fetch


class QuizGenError(Exception):
    """User-facing application error. Caller chooses how to surface it."""


def _emit(payload: BaseModel | dict[str, Any]) -> None:
    if isinstance(payload, BaseModel):
        click.echo(payload.model_dump_json())
    else:
        click.echo(json.dumps(payload))


def _fail(message: str, code: int = 1) -> None:
    click.echo(json.dumps({"error": message}), err=True)
    sys.exit(code)


def _validation_error_to_message(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"]) or "<input>"
        parts.append(f"{loc}: {e['msg']}")
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Pure helpers (raise QuizGenError on failure)
# ---------------------------------------------------------------------------


def _do_start_session(
    urls: list[str], provider: str, model: str | None
) -> StartSessionOutput:
    try:
        validated = StartSessionInput(urls=urls, provider=provider, model=model)
    except ValidationError as err:
        raise QuizGenError(_validation_error_to_message(err)) from err

    provider_obj = _provider_factory(validated.provider, validated.model)
    session_id = uuid4()
    summaries: list[dict[str, Any]] = []

    with db.connect() as conn:
        db.insert_session(conn, session_id, provider_obj.name, provider_obj.model)
        for url in validated.urls:
            try:
                doc = _fetch_url(str(url))
            except Exception as exc:  # noqa: BLE001
                conn.rollback()
                raise QuizGenError(f"failed to fetch {url}: {exc}") from exc
            db.insert_session_source(conn, session_id, str(url), doc.title)
            drafts = chunk_document(doc)
            if not drafts:
                conn.rollback()
                raise QuizGenError(f"no usable content extracted from {url}")
            for draft in drafts:
                db.insert_chunk(
                    conn,
                    session_id,
                    str(url),
                    draft.section_path,
                    draft.position,
                    draft.text,
                )
            summaries.append({"url": str(url), "title": doc.title, "n_chunks": len(drafts)})
        conn.commit()

    return StartSessionOutput(
        session_id=session_id,
        provider=provider_obj.name,
        model=provider_obj.model,
        sources=summaries,
    )


def _do_next_question(session_id_str: str) -> NextQuestionOutput:
    try:
        validated = NextQuestionInput(session_id=session_id_str)
    except ValidationError as err:
        raise QuizGenError(_validation_error_to_message(err)) from err

    sid = validated.session_id
    with db.connect() as conn:
        session = db.get_session(conn, sid)
        if not session:
            raise QuizGenError(f"session {sid} not found")
        chunks = db.list_session_chunks(conn, sid)
        if not chunks:
            raise QuizGenError(f"session {sid} has no chunks")
        prior_stems = db.list_prior_question_stems(conn, sid)

        provider_obj = _provider_factory(session.provider, session.model)
        planner = PlannerAgent(provider_obj)
        generator = GeneratorAgent(provider_obj)

        try:
            directive = planner.plan(
                PlannerInput(available_chunks=chunks, prior_question_stems=prior_stems)
            )
        except Exception as exc:  # noqa: BLE001
            raise QuizGenError(f"planner failed: {exc}") from exc

        chunk_by_id = {c.id: c for c in chunks}
        chunk = chunk_by_id[directive.chunk_id]

        try:
            mcq = generator.generate(
                GeneratorInput(
                    chunk=chunk,
                    directive=directive,
                    prior_question_stems=prior_stems,
                )
            )
        except Exception as exc:  # noqa: BLE001
            raise QuizGenError(f"generator failed: {exc}") from exc

        question_id = uuid4()
        db.insert_question(conn, question_id, sid, chunk.id, mcq)
        conn.commit()

    return NextQuestionOutput(
        question_id=question_id,
        session_id=sid,
        question=mcq.question,
        options=mcq.options,
        citation=mcq.citation,
    )


def _do_submit_answer(
    session_id_str: str, question_id_str: str, choice: str
) -> SubmitAnswerOutput:
    try:
        validated = SubmitAnswerInput(
            session_id=session_id_str, question_id=question_id_str, choice=choice
        )
    except ValidationError as err:
        raise QuizGenError(_validation_error_to_message(err)) from err

    with db.connect() as conn:
        question = db.get_question(conn, validated.question_id)
        if not question or question.session_id != validated.session_id:
            raise QuizGenError(
                f"question {validated.question_id} not found in session {validated.session_id}"
            )
        is_correct = question.correct_label == validated.choice
        db.insert_attempt(conn, validated.question_id, validated.choice, is_correct)
        conn.commit()

    return SubmitAnswerOutput(
        question_id=validated.question_id,
        chosen=validated.choice,
        correct=is_correct,
        correct_answer=question.correct_label,
    )


# ---------------------------------------------------------------------------
# Click commands
# ---------------------------------------------------------------------------


@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx: click.Context) -> None:
    """quizgen — generate grounded MCQs for Grade-8 students.

    Run with no subcommand for an interactive quiz session, or use one of the
    subcommands (start-session / next-question / submit-answer / list-sessions
    / show-session) for scripted, JSON-only output.
    """
    db.init_db()
    if ctx.invoked_subcommand is None:
        ctx.invoke(play_cmd)


@cli.command("start-session")
@click.option("--url", "urls", multiple=True, required=True, help="Source URL (repeatable).")
@click.option(
    "--provider",
    type=click.Choice(["claude", "ollama"]),
    default="claude",
    show_default=True,
)
@click.option("--model", default=None, help="Override the default model for the provider.")
def start_session_cmd(urls: tuple[str, ...], provider: str, model: str | None) -> None:
    """Fetch + chunk source URLs and create a new session."""
    try:
        output = _do_start_session(list(urls), provider, model)
    except QuizGenError as exc:
        _fail(str(exc))
        return
    _emit(output)


@cli.command("next-question")
@click.option("--session", "session_id", required=True, help="Session UUID.")
def next_question_cmd(session_id: str) -> None:
    """Generate the next MCQ for a session."""
    try:
        output = _do_next_question(session_id)
    except QuizGenError as exc:
        msg = str(exc)
        code = 2 if "not found" in msg or "no chunks" in msg else 1
        _fail(msg, code=code)
        return
    _emit(output)


@cli.command("submit-answer")
@click.option("--session", "session_id", required=True, help="Session UUID.")
@click.option("--qid", "question_id", required=True, help="Question UUID.")
@click.option(
    "--choice",
    type=click.Choice(["A", "B", "C", "D"]),
    required=True,
)
def submit_answer_cmd(session_id: str, question_id: str, choice: str) -> None:
    """Submit a student's answer to a question."""
    try:
        output = _do_submit_answer(session_id, question_id, choice)
    except QuizGenError as exc:
        msg = str(exc)
        code = 2 if "not found" in msg else 1
        _fail(msg, code=code)
        return
    _emit(output)


@cli.command("list-sessions")
def list_sessions_cmd() -> None:
    """List sessions stored in the local SQLite DB."""
    with db.connect() as conn:
        sessions = db.list_sessions(conn)
    _emit({"sessions": [s.model_dump(mode="json") for s in sessions]})


@cli.command("show-session")
@click.option("--session", "session_id", required=True, help="Session UUID.")
def show_session_cmd(session_id: str) -> None:
    """Show metadata, sources, and prior questions for a session."""
    try:
        sid = UUID(session_id)
    except ValueError:
        _fail(f"session must be a UUID, got {session_id!r}")
        return
    with db.connect() as conn:
        session = db.get_session(conn, sid)
        if not session:
            _fail(f"session {sid} not found", code=2)
            return
        sources = db.list_session_sources(conn, sid)
        prior_stems = db.list_prior_question_stems(conn, sid)
    _emit(
        {
            "session": session.model_dump(mode="json"),
            "sources": [s.model_dump(mode="json") for s in sources],
            "prior_question_stems": prior_stems,
        }
    )


# ---------------------------------------------------------------------------
# Interactive play mode
# ---------------------------------------------------------------------------


def _prompt_urls() -> list[str]:
    click.echo("Enter one or more source URLs (Wikipedia, blog, or public Google Doc).")
    click.echo("Press Enter on a blank line when you're done.")
    urls: list[str] = []
    while True:
        url = click.prompt(f"  url {len(urls) + 1}", default="", show_default=False).strip()
        if not url:
            break
        urls.append(url)
    return urls


def _print_question(idx: int, question: NextQuestionOutput) -> None:
    click.echo()
    click.secho(f"Q{idx}. {question.question}", bold=True)
    for opt in question.options:
        click.echo(f"   {opt.label}) {opt.text}")
    click.echo()
    click.secho(f"   source: {question.citation.section}", fg="bright_black")


def _prompt_choice() -> str | None:
    """Return the chosen letter, or None if the user wants to quit."""
    while True:
        raw = click.prompt("Your answer (A/B/C/D, or Q to quit)", default="").strip().upper()
        if raw in {"A", "B", "C", "D"}:
            return raw
        if raw in {"Q", "QUIT", "EXIT"}:
            return None
        click.secho("Please enter A, B, C, D, or Q.", fg="yellow")


@cli.command("play")
def play_cmd() -> None:
    """Run an interactive quiz session (the default when no subcommand is given)."""
    click.secho("=" * 60, fg="cyan")
    click.secho("  quizgen — interactive quiz for Grade 8 students", fg="cyan", bold=True)
    click.secho("=" * 60, fg="cyan")
    click.echo()

    urls = _prompt_urls()
    if not urls:
        click.secho("No URLs provided. Goodbye!", fg="yellow")
        return

    provider: ProviderName = click.prompt(
        "Provider",
        type=click.Choice(["claude", "ollama"]),
        default="claude",
        show_default=True,
    )
    model_raw = click.prompt(
        "Model (blank for default)", default="", show_default=False
    ).strip()
    model = model_raw or None

    click.echo()
    click.secho("Fetching and chunking sources...", fg="cyan")
    try:
        session = _do_start_session(urls, provider, model)
    except QuizGenError as exc:
        click.secho(f"Could not start session: {exc}", fg="red", bold=True)
        return

    click.secho(f"Session ready: {session.session_id}", fg="green", bold=True)
    click.echo(f"  provider: {session.provider}  model: {session.model}")
    for src in session.sources:
        click.echo(f"  - {src.title}  ({src.n_chunks} chunks)  [{src.url}]")
    click.echo()

    correct_count = 0
    asked_count = 0
    while True:
        click.secho("Generating next question...", fg="cyan")
        try:
            question = _do_next_question(str(session.session_id))
        except QuizGenError as exc:
            click.secho(f"Failed to generate a question: {exc}", fg="red", bold=True)
            break

        asked_count += 1
        _print_question(asked_count, question)

        choice = _prompt_choice()
        if choice is None:
            break

        try:
            result = _do_submit_answer(
                str(session.session_id), str(question.question_id), choice
            )
        except QuizGenError as exc:
            click.secho(f"Failed to submit answer: {exc}", fg="red", bold=True)
            break

        if result.correct:
            correct_count += 1
            click.secho("Correct!", fg="green", bold=True)
        else:
            click.secho(
                f"Wrong. The correct answer was {result.correct_answer}.",
                fg="red",
                bold=True,
            )
        click.secho(f'   citation: "{question.citation.quote}"', fg="bright_black")
        click.echo(f"   score so far: {correct_count}/{asked_count}")
        click.echo()

        again = click.prompt("Next question? [Y/n]", default="Y", show_default=False)
        if again.strip().lower() in {"n", "no", "q", "quit"}:
            break
        click.echo()

    click.echo()
    click.secho(
        f"Final score: {correct_count}/{asked_count}",
        fg="cyan",
        bold=True,
    )
    click.echo(f"Session id: {session.session_id} (re-use with --session)")


if __name__ == "__main__":
    cli()
