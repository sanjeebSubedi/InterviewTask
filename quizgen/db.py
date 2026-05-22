from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from .models import (
    Chunk,
    MCQ,
    ProviderName,
    QuestionRow,
    SessionRow,
    SessionSourceSummary,
)


SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_sources (
    session_id TEXT NOT NULL REFERENCES sessions(id),
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (session_id, url)
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    url TEXT NOT NULL,
    section_path TEXT NOT NULL,
    position INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_session ON chunks(session_id);

CREATE TABLE IF NOT EXISTS questions (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    chunk_id INTEGER NOT NULL REFERENCES chunks(id),
    question_text TEXT NOT NULL,
    correct_label TEXT NOT NULL,
    citation_url TEXT NOT NULL,
    citation_section TEXT NOT NULL,
    citation_quote TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_questions_session ON questions(session_id);

CREATE TABLE IF NOT EXISTS question_options (
    question_id TEXT NOT NULL REFERENCES questions(id),
    label TEXT NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (question_id, label)
);

CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id TEXT NOT NULL REFERENCES questions(id),
    chosen_label TEXT NOT NULL,
    is_correct INTEGER NOT NULL,
    submitted_at TEXT NOT NULL
);
"""


def db_path() -> Path:
    override = os.environ.get("QUIZGEN_DB")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".quizgen" / "quizgen.db"


def connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection | None = None) -> None:
    own = conn is None
    conn = conn or connect()
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        if own:
            conn.close()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def insert_session(
    conn: sqlite3.Connection, session_id: UUID, provider: ProviderName, model: str
) -> None:
    conn.execute(
        "INSERT INTO sessions(id, provider, model, created_at) VALUES (?, ?, ?, ?)",
        (str(session_id), provider, model, _now_iso()),
    )


def insert_session_source(
    conn: sqlite3.Connection, session_id: UUID, url: str, title: str
) -> None:
    conn.execute(
        "INSERT INTO session_sources(session_id, url, title, fetched_at) VALUES (?, ?, ?, ?)",
        (str(session_id), url, title, _now_iso()),
    )


def insert_chunk(
    conn: sqlite3.Connection,
    session_id: UUID,
    url: str,
    section_path: str,
    position: int,
    text: str,
) -> int:
    cur = conn.execute(
        "INSERT INTO chunks(session_id, url, section_path, position, text) VALUES (?, ?, ?, ?, ?)",
        (str(session_id), url, section_path, position, text),
    )
    return int(cur.lastrowid)


def get_session(conn: sqlite3.Connection, session_id: UUID) -> SessionRow | None:
    row = conn.execute(
        "SELECT id, provider, model, created_at FROM sessions WHERE id = ?",
        (str(session_id),),
    ).fetchone()
    if not row:
        return None
    return SessionRow(
        id=UUID(row["id"]),
        provider=row["provider"],
        model=row["model"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def list_session_chunks(conn: sqlite3.Connection, session_id: UUID) -> list[Chunk]:
    rows = conn.execute(
        "SELECT id, url, section_path, position, text FROM chunks "
        "WHERE session_id = ? ORDER BY position",
        (str(session_id),),
    ).fetchall()
    return [
        Chunk(
            id=row["id"],
            session_id=session_id,
            url=row["url"],
            section_path=row["section_path"],
            position=row["position"],
            text=row["text"],
        )
        for row in rows
    ]


def list_session_sources(
    conn: sqlite3.Connection, session_id: UUID
) -> list[SessionSourceSummary]:
    rows = conn.execute(
        """
        SELECT s.url AS url, s.title AS title, COUNT(c.id) AS n_chunks
        FROM session_sources s
        LEFT JOIN chunks c ON c.session_id = s.session_id AND c.url = s.url
        WHERE s.session_id = ?
        GROUP BY s.url, s.title
        ORDER BY s.url
        """,
        (str(session_id),),
    ).fetchall()
    return [
        SessionSourceSummary(url=row["url"], title=row["title"], n_chunks=row["n_chunks"])
        for row in rows
    ]


def list_prior_question_stems(conn: sqlite3.Connection, session_id: UUID) -> list[str]:
    rows = conn.execute(
        "SELECT question_text FROM questions WHERE session_id = ? ORDER BY created_at",
        (str(session_id),),
    ).fetchall()
    return [row["question_text"] for row in rows]


def insert_question(
    conn: sqlite3.Connection,
    question_id: UUID,
    session_id: UUID,
    chunk_id: int,
    mcq: MCQ,
) -> None:
    conn.execute(
        """
        INSERT INTO questions(
            id, session_id, chunk_id, question_text, correct_label,
            citation_url, citation_section, citation_quote, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(question_id),
            str(session_id),
            chunk_id,
            mcq.question,
            mcq.correct_label,
            str(mcq.citation.url),
            mcq.citation.section,
            mcq.citation.quote,
            _now_iso(),
        ),
    )
    for option in mcq.options:
        conn.execute(
            "INSERT INTO question_options(question_id, label, text) VALUES (?, ?, ?)",
            (str(question_id), option.label, option.text),
        )


def get_question(
    conn: sqlite3.Connection, question_id: UUID
) -> QuestionRow | None:
    row = conn.execute(
        """
        SELECT id, session_id, chunk_id, question_text, correct_label,
               citation_url, citation_section, citation_quote, created_at
        FROM questions WHERE id = ?
        """,
        (str(question_id),),
    ).fetchone()
    if not row:
        return None
    return QuestionRow(
        id=UUID(row["id"]),
        session_id=UUID(row["session_id"]),
        chunk_id=row["chunk_id"],
        question_text=row["question_text"],
        correct_label=row["correct_label"],
        citation_url=row["citation_url"],
        citation_section=row["citation_section"],
        citation_quote=row["citation_quote"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def insert_attempt(
    conn: sqlite3.Connection, question_id: UUID, chosen: str, is_correct: bool
) -> None:
    conn.execute(
        "INSERT INTO attempts(question_id, chosen_label, is_correct, submitted_at) "
        "VALUES (?, ?, ?, ?)",
        (str(question_id), chosen, 1 if is_correct else 0, _now_iso()),
    )


def list_sessions(conn: sqlite3.Connection) -> list[SessionRow]:
    rows = conn.execute(
        "SELECT id, provider, model, created_at FROM sessions ORDER BY created_at DESC"
    ).fetchall()
    return [
        SessionRow(
            id=UUID(r["id"]),
            provider=r["provider"],
            model=r["model"],
            created_at=datetime.fromisoformat(r["created_at"]),
        )
        for r in rows
    ]
