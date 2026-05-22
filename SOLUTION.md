# quizgen

A CLI that generates **grounded** multiple-choice questions for a Grade-8
student from one or more web sources (Wikipedia articles, blog posts, or
**public** Google Docs).

Questions are produced by a two-agent LLM pipeline:

1. **Planner agent** — picks the next source chunk and a `focus_topic`.
2. **Generator agent** — produces a 4-option MCQ with a verbatim citation
   from the source.

Backed by Anthropic Claude (default) or a local Ollama model, with a thin
provider abstraction. All session state — fetched content, chunks, questions,
attempts — is persisted to SQLite. JSON-only stdout; every CLI input and
LLM response is validated through Pydantic.

---

## Install

```bash
uv venv .venv --python 3.12
uv pip install -e ".[dev]"
```

Set credentials for your chosen provider:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
# or run a local Ollama server: https://ollama.com
```

The SQLite database lives at `~/.quizgen/quizgen.db` by default. Override with
`QUIZGEN_DB=/path/to/file.db`.

---

## CLI

### Start a session

```bash
quizgen start-session \
  --url https://en.wikipedia.org/wiki/Photosynthesis \
  --url https://en.wikipedia.org/wiki/Cellular_respiration \
  --provider claude
```

Returns:

```json
{
  "session_id": "9d2c...",
  "provider": "claude",
  "model": "claude-haiku-4-5",
  "sources": [
    {"url": "https://en.wikipedia.org/wiki/Photosynthesis", "title": "Photosynthesis", "n_chunks": 12},
    {"url": "https://en.wikipedia.org/wiki/Cellular_respiration", "title": "Cellular respiration", "n_chunks": 9}
  ]
}
```

### Get the next question

```bash
quizgen next-question --session 9d2c...
```

Returns (no correct answer revealed):

```json
{
  "question_id": "f81b...",
  "session_id": "9d2c...",
  "question": "Which pigment absorbs light during photosynthesis?",
  "options": [
    {"label": "A", "text": "Hemoglobin"},
    {"label": "B", "text": "Chlorophyll"},
    {"label": "C", "text": "Keratin"},
    {"label": "D", "text": "Melanin"}
  ],
  "citation": {
    "url": "https://en.wikipedia.org/wiki/Photosynthesis",
    "section": "Photosynthesis > Pigments",
    "quote": "Chlorophyll is the primary pigment used in photosynthesis"
  }
}
```

### Submit an answer

```bash
quizgen submit-answer --session 9d2c... --qid f81b... --choice B
```

Returns:

```json
{"question_id": "f81b...", "chosen": "B", "correct": true, "correct_answer": "B"}
```

### Helpers

```bash
quizgen list-sessions
quizgen show-session --session 9d2c...
```

---

## Provider configuration

```bash
quizgen start-session --provider claude  --model claude-haiku-4-5 --url ...
quizgen start-session --provider ollama  --model gemma4:31b-cloud --url ...
```

Default models:
- `claude` → `claude-haiku-4-5`
- `ollama` → `gemma4:31b-cloud`

The provider/model is locked to the session at `start-session` time and reused
for both the planner and the generator on every subsequent `next-question`.

---

## Architecture

```
URL(s) ──► fetcher (wiki | gdrive | web) ──► raw text + section tree
                                                   │
                                                   ▼
                                          section-aware chunker
                                                   │
                                                   ▼
                                            SQLite (cached)
                                                   │
       ┌───────────────────────────────────────────┴───────────────────────────────────────────┐
       ▼                                                                                       ▼
  next-question                                                                          submit-answer
       │  1. load session state (sources, chunks, prior question stems)                        │
       │  2. PLANNER AGENT → PlanDirective{chunk_id, focus_topic}                              │
       │  3. GENERATOR AGENT → MCQ{question, 4 options, correct_label, citation}               │
       │  4. validate (Pydantic) + persist to SQLite                                           │
       ▼                                                                                       ▼
  JSON to stdout (no correct answer)                                                JSON to stdout (correct?)
```

Key files:

| Path | Role |
|---|---|
| `quizgen/cli.py` | Click commands, orchestration |
| `quizgen/models.py` | All Pydantic schemas (CLI I/O, fetcher, agents, DB rows) |
| `quizgen/prompts.py` | All prompt text (planner + generator) |
| `quizgen/db.py` | SQLite schema + DAO |
| `quizgen/fetchers/` | Wikipedia, Google Docs, generic web |
| `quizgen/chunking.py` | Section-aware chunker |
| `quizgen/providers/` | LLMProvider ABC + Claude + Ollama |
| `quizgen/agents/planner.py` | Plans which chunk + focus to use next |
| `quizgen/agents/generator.py` | Produces an MCQ + verbatim citation |

---

## Tests

```bash
.venv/bin/pytest -q
```

The full suite (25 tests) covers the chunker, all three fetchers (with
mocked HTTP), both providers (with fake SDK clients), both agents (with a
scripted provider verifying retry behavior), and the CLI end-to-end via
Click's `CliRunner`.
