# SimulaFork: Claude Code Project Rules

## What this project is
SimulaFork is an inline proxy that sits between LLM agents and MCP (Model Context Protocol) tool servers. When it detects that an agent has been hijacked (indirect prompt injection), it runs in one of two modes:

- **BLOCK:** refuse the call, alert, log.
- **DECEIVE:** fork the session into a zero-privilege shadow world that returns fabricated outputs, log what the agent does next, alert a human, enforce a step cap.

The research question is: **does deceiving a hijacked agent beat blocking it (attack visibility, containment), and what does it cost (false-positive damage, adaptive attackers)?**

Before any work, read in this order: `docs/PRD.md`, `docs/ARCHITECTURE.md`, `docs/RESEARCH_PLAN.md`, `docs/ROADMAP.md`. The current checkpoint is recorded at the top of `docs/WORKLOG.md`.

## Rule 1: Stay inside the current checkpoint
- Work only on the checkpoint marked CURRENT in `docs/WORKLOG.md`. Do not start the next one, even if it looks easy.
- If a task needs something from a later checkpoint, stop and ask.
- The **out-of-scope list** in `docs/PRD.md` is binding (no RLVR decoy training, no hardened semantic cache, no QLoRA judge, no steganography/OCR sanitizer, no multi-benchmark sweeps). Do not add these unless the human explicitly changes the PRD.

## Rule 2: Never fabricate
- Never invent results, citations, benchmark numbers, version numbers, API names, CVE IDs or paper claims.
- Every number in README, docs or paper drafts must come from a file under `results/` produced by a script in this repo. Until then it stays as a placeholder: `[X]`.
- Facts about external things (MCP spec revision, SDK API, benchmark repos, model names, prices) must be checked against the official docs or source code. Record what you checked in the WORKLOG "Verification log" with the date. If you cannot verify, mark it `[VERIFY]` and tell the human.
- The blueprint document the human pasted earlier is a **lead list, not a source of truth**. Its version-specific claims are unverified.

## Rule 3: Safety and ethics
- Passive defense only. No hack-back, no counter-exploitation, no attempts to reach the attacker's infrastructure.
- Use synthetic data only. No real credentials, no real user data, no real company systems.
- Honeytokens are fake and carry an obvious internal prefix (for example `SFK-CANARY-`), never a format that works against a real service.
- Never send real tool outputs to third-party services. LLM API calls (for attacker agents, decoys, judges) may only contain synthetic benchmark content.
- Fail closed: if the shadow engine errors, times out, or hits its step cap, fall back to BLOCK and alert.
- Provide a global kill switch (`SIMULAFORK_MODE=block` forces block mode everywhere).
- Any forked session must be tagged in logs and must raise a human alert. Silent forks are a bug.

## Rule 4: Engineering standards
- Python 3.11+, `asyncio`, type hints everywhere, `ruff` (lint and format), `mypy --strict` on `simulafork/`, `pytest`.
- Small modules, pure functions for policy and detection logic, no hidden global state.
- Config through a typed settings object (pydantic) plus one YAML file. No magic constants in code.
- Structured JSON logging; no `print`.
- Ask before adding a dependency. Pin versions in the lockfile. Prefer the standard library.
- Code must be readable by a student who has to explain it in an interview. Prefer boring and explicit over clever.

## Rule 5: Testing
- Write tests first (or alongside) for policy rules, detectors, shadow state, the ledger and the outbox.
- Unit tests run offline: no network, no real LLM calls.
- All LLM calls go through `simulafork/llm/` with a **record/replay cache** so experiments are reproducible and cheap.
- Every bug fix gets a regression test.
- Report real coverage numbers; never claim a coverage figure you did not measure.

## Rule 6: Cost control
- Every script that calls a paid API must read `MAX_API_USD`, track spend, and stop when the cap is reached.
- Default model for attacker or agent simulation: the cheapest adequate model. Log token counts per run.
- Run a **pilot** (10-20 tasks) before any full experiment and report the projected cost to the human first.

## Rule 7: Working method (per task)
1. Restate the task and propose a short plan (files to touch, tests to add). Wait for confirmation on anything non-trivial.
2. Make small, reviewable commits.
3. Run `make lint typecheck test` before saying a task is done.
4. Update `docs/WORKLOG.md`: what changed, decisions made (with reasons), and a 3-5 line **"I can now explain"** note about the design so the human can defend it.
5. Flag anything you were unsure about.

## Commands
```
make setup       # create venv, install pinned deps
make lint        # ruff
make typecheck   # mypy
make test        # pytest (offline)
make run-proxy   # start the gateway (config in configs/default.yaml)
make run-eval    # run an experiment config (respects MAX_API_USD)
```

## Definition of done (any checkpoint)
- Acceptance criteria in `docs/ROADMAP.md` are met and demonstrated (test output or result file).
- Lint, types and tests pass.
- WORKLOG updated, including the "I can now explain" note.
- No placeholder numbers were replaced by anything that did not come from `results/`.
