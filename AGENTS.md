# AGENTS.md: Instructions for AI coding agents

This file is for tools that read `AGENTS.md` (Codex, Cursor, Gemini CLI and others). Claude Code reads `CLAUDE.md`. **`CLAUDE.md` is the source of truth.** If the two ever differ, follow `CLAUDE.md` and tell the human.

## Read first
`CLAUDE.md`, `docs/PRD.md`, `docs/ARCHITECTURE.md`, `docs/RESEARCH_PLAN.md`, `docs/ROADMAP.md`, `docs/SECURITY.md`, `docs/FEATURES.md`, `docs/TESTING.md`. Current checkpoint: top of `docs/WORKLOG.md`.

## Do
- Work only on the CURRENT checkpoint, in small commits.
- Plan first, then write tests, then code.
- Run `make lint typecheck test` before saying anything is done.
- Verify external facts (MCP spec, SDK APIs, benchmarks, model names, prices) against official sources and log them in `docs/WORKLOG.md`.
- Use synthetic data only; keep honeytokens obviously fake.
- Update `docs/WORKLOG.md` with decisions and an "I can now explain" note.
- Ask before adding dependencies or changing the schema.

## Don't
- Don't invent results, citations, versions, CVE IDs, benchmark numbers or API names.
- Don't start later checkpoints or anything on the PRD out-of-scope list.
- Don't make network calls in unit tests or outside the `llm/` wrapper.
- Don't send real tool output to third-party services.
- Don't add hack-back or any offensive behaviour. Defense is passive only.
- Don't swallow exceptions in fork/shadow paths: fail closed to BLOCK and alert.
- Don't hand-edit anything under `results/`.
- Don't print to stdout from the proxy process (STDIO frames only); log to stderr.

## Forbidden patterns
- Global mutable state in policy/detect code.
- `eval`/`exec`, shell string concatenation, `shell=True`.
- Inheriting the host environment when spawning child servers.
- Real secrets, tokens or personal data in code, tests, fixtures or logs.
- Silent forks (every fork must raise an alert and be logged).
- Unpinned or unreviewed dependencies.

## Conventions
Python 3.11+, type hints, `ruff`, `mypy --strict` on `simulafork/`, `pytest`, `asyncio`, pydantic settings, JSON logs, small pure functions.

## Workflow boundaries
Plan → human confirms (for non-trivial work) → tests → implementation → lint/type/test → WORKLOG → summary of what could not be verified.
