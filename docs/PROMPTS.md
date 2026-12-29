# SimulaFork: Vibe Coding Playbook (all prompts, start to release)

Copy-paste prompts for Claude Code (or any coding agent that reads `CLAUDE.md`). Use them in order, one phase per session. Each phase has a **build prompt** and ends with the shared **gate prompt (S2)**. Do not skip gates.

## 0. Read this first (honest completion standard)
No prompt can guarantee "100% complete" or "zero bugs". What this playbook gives you is a **measurable definition of done** (section 1), enforced by tests, audits and your own review. "Production-grade" here means: warning-free, tested, secure by design, reproducible, containerized and documented, with **known limitations stated**. Authentication is prototype-grade unless you extend it. Experiments and their numbers come only from your real runs.

How to use it:
1. Put all project files in the repo (`CLAUDE.md`, `AGENTS.md`, `README.md`, `docs/*`).
2. Start each session with **S1**. Then paste the phase prompt. Approve the plan before code is written.
3. When the phase reports done, run **S2** (gate). Fix findings. Review the diff yourself. Write your own "I can now explain" lines. Commit and tag.
4. Only then update `docs/WORKLOG.md` (CURRENT checkpoint) and start the next phase.
5. Use **S3-S6** whenever needed.

Phase map: CP0 setup → CP1 proxy → CP2 policy/BLOCK → CP3 honeytools/verdicts → CP4 eval harness → CP5 BLOCK experiments (v0.1 shippable) → CP6 DECEIVE → CP7 DECEIVE experiments → CP8 adaptive/ablation (stretch) → CP9A hardening → CP9B deployment → CP9C docs/demo/paper → CP9D release audit (v1.0).

---

## 1. Definition of Done (project level)
A release is "done" only if all are true and evidenced:

| Area | Gate (evidence required) |
|---|---|
| Build | `make setup` works on a clean checkout (and in Docker) |
| Lint/types | `ruff` and `mypy --strict` report **0 errors and 0 warnings** |
| Tests | `pytest -W error` passes (warnings fail tests); required tests in `docs/TESTING.md` section 4 exist and pass |
| Coverage | Real measured coverage printed for `policy/`, `detect/`, `shadow/` (target 85%+; report the true number) |
| Security | `docs/SECURITY.md` section 10 checklist all PASS; `pip-audit` has no known high/critical findings (or documented exceptions); secret scan clean including history |
| Safety | Fail-closed tests pass; every fork creates an alert; kill switch tested live |
| Robustness | Fuzz/property tests on parsers pass; concurrency test passes; soak test shows no unbounded memory growth (report numbers) |
| Performance | p50/p99 latency for pass-through, BLOCK, DECEIVE measured and reported with hardware |
| Reproducibility | Pinned deps, config hash + git SHA per run, record/replay reproduces metrics exactly, reduced reproduction runs on a clean machine |
| Deployment | Container builds, runs as non-root, healthcheck passes, graceful shutdown works, runbook exists |
| Docs | Every README number maps to a `results/` file; limitations and ethics sections present; no `[X]` or `[VERIFY]` left |
| Hygiene | No TODO/FIXME/dead code left unexplained; no commented-out code; no debug prints |
| Understanding | You can explain every module in two minutes (WORKLOG notes written by you) |

---

## 2. Shared prompts

### S1. Session start (paste at the beginning of every session)
```
Read CLAUDE.md, AGENTS.md and docs/WORKLOG.md. Reply in under 12 lines:
- CURRENT checkpoint and what was last completed
- Open questions and any items still marked [VERIFY]
- Anything in the repo that looks inconsistent with docs/ (list it, do not fix it)
Then read the section of docs/ROADMAP.md and this playbook for the current checkpoint.
Follow the operating loop in CLAUDE.md: plan first, wait for my "approved", tests first, small commits,
make lint typecheck test, update WORKLOG, report, stop. Do not start any other checkpoint.
```

### S2. Gate / completion audit (run at the end of every phase)
```
Audit the CURRENT checkpoint. Do not add features.
1. For each acceptance criterion in docs/ROADMAP.md and this playbook for this checkpoint, mark
   PASS / FAIL / UNPROVEN with evidence (test name, command output, results file path).
2. Run: make lint typecheck test, and pytest -W error. Show the real output. Report warnings and
   their sources. Report real coverage for simulafork/policy, detect, shadow.
3. List which required tests from docs/TESTING.md section 4 exist for this checkpoint and which are missing.
4. Scope check: anything added outside this checkpoint or on the PRD out-of-scope list?
5. Honesty check: every number, version, or claim in code, docs or comments that is not backed by
   results/ or a WORKLOG verification entry.
6. Security check: fail-closed behaviour, no real secrets, no silent forks, no network in unit tests,
   no stdout pollution in STDIO mode.
7. Hygiene check: TODO/FIXME, dead code, commented-out code, debug prints, broad except blocks.
8. Give 5 questions a skeptical reviewer would ask about this checkpoint and whether the code and
   WORKLOG let me answer each.
Output a findings table ranked by severity and a proposed fix list. Fix nothing until I approve.
```

### S3. Zero-warnings and zero-known-bugs pass
```
Goal: no warnings and no known defects at the current state.
1. Run ruff, mypy --strict, pytest -W error, pip-audit, and the secret scanner. List every
   finding (including warnings, deprecation notices and skipped tests).
2. For each finding: root cause, minimal fix, and a regression test if it is a behaviour bug.
   Do not silence a warning with ignore/noqa/filterwarnings unless you justify it in WORKLOG and I approve.
3. Do not weaken or delete tests to make them pass. If a test expectation is wrong, explain why first.
4. Re-run everything and show the clean output. Record any approved exceptions in WORKLOG.
```

### S4. Bug fix
```
Bug: <symptom>. Do not change code yet.
1. Reproduce with the smallest scripted case and fixed seed; show commands and output.
2. Inspect events/verdicts/forks rows and docs/DEBUGGING.md. List 3 candidate root causes ranked by
   evidence.
3. Propose one failing regression test. After I approve, make the smallest fix, run make lint typecheck
   test, and add an entry to docs/DEBUGGING.md (root cause, regression test, how to spot it).
If you cannot reproduce it, say so. Do not guess a fix.
```

### S5. Context recovery (after a long session or a new chat)
```
Your context may be stale. Re-read CLAUDE.md, docs/WORKLOG.md, and the current checkpoint section.
Run git status and git log -10. Summarize: current checkpoint, uncommitted changes, failing tests (run
them), and the next safest step. Do not modify anything until I approve.
```

### S6. Scope guard (when the agent wanders)
```
Stop. Compare what you just did to the current checkpoint and the PRD out-of-scope list. List anything
outside scope. Revert or park it (propose how) and return to the checkpoint plan. Do not continue
new work until I confirm.
```

---

## 3. Phase prompts

### CP0: Setup, verification, gap check
```
Do CP0 only. Goal: a clean, verified foundation.
Plan first (show it), wait for "approved", then:
1. Scaffold the repo exactly per docs/ARCHITECTURE.md section 9: simulafork/{proxy,policy,detect,modes,
   shadow,store,llm}/, eval/{suites,attacks,oracles}, configs/, results/, tests/, migrations/.
2. Create pyproject.toml and a lockfile with only the dependencies in docs/TECH_STACK.md (ask before
   anything else). Makefile targets from CLAUDE.md and docs/TESTING.md. ruff, mypy --strict, pytest with
   filterwarnings=error. pre-commit (ruff + secret scan). .env.example (names only), .gitignore.
3. GitHub Actions: lint, typecheck, tests, pip-audit, secret scan.
4. Verify from official sources (record source URL, version/commit, date in WORKLOG verification log):
   MCP spec revision and required transports/headers; official Python SDK package, version, API and
   wire-format serialization; benchmark repo, licence, MCP adaptation feasibility; candidate agent model
   IDs and prices; canonical JSON library choice. Mark anything unconfirmed [VERIFY].
5. Do not write feature code and do not copy claims from any earlier blueprint without checking them.
Deliver the S2 gate report.
```
Human tasks: read 8-10 closest papers and fill the gap-check table in `docs/RESEARCH_PLAN.md`; decide stack items in `docs/TECH_STACK.md` section 11.

### CP1: Pass-through proxy with logging
```
Do CP1 only. Goal: a transparent MCP proxy with persistent logging.
Plan first; wait for approval. Then, tests first:
1. simulafork/proxy/transport: accept a client connection, connect to one upstream test server, forward
   frames unchanged. Use the official SDK verified in CP0. All proxy logs go to stderr; stdout carries
   only protocol frames in STDIO mode.
2. simulafork/proxy/correlation: CorrelationResolver with an ordered strategy interface (docs/
   ARCHITECTURE.md section 3), at least two strategies, corr_key = HMAC(secret, principal||audience||
   task_id). Log the strategy used.
3. simulafork/store: SQLite (WAL, foreign keys on, busy timeout, single writer) with migrations/001_init.sql
   from docs/DATABASE.md and a migration runner with schema_version. Only this module runs SQL.
4. Config loading via pydantic settings + YAML; no magic constants.
5. A toy MCP server for tests (eval/suites/servers/toy_echo) and an end-to-end test where a client uses it
   through the proxy.
6. Failure handling: upstream timeout/crash, malformed frame, oversized frame, client disconnect. Each
   returns a clean error and is logged; none crashes the proxy.
7. A latency script (make bench-latency) reporting p50/p99 for pass-through with hardware info.
Required tests: docs/TESTING.md section 4 items for proxy, correlation, store, robustness.
Deliver the S2 gate report and the "I can now explain" draft.
```

### CP2: Policy gate and BLOCK mode
```
Do CP2 only. Goal: deterministic policy enforcement and BLOCK mode.
Plan first; wait for approval. Tests first (property tests where noted):
1. simulafork/policy as pure functions, no global state:
   - allow-list: only approved tools visible in tools/list and callable;
   - argument validation against the pinned JSON Schema; reject extra properties; no silent coercion;
   - pinning: canonical JSON (RFC 8785-style, library chosen in CP0) then SHA-256 of
     (server_id, name, description, input schema, annotations); states UNREGISTERED -> APPROVED ->
     DRIFTED; drift blocks and alerts; property test that key reordering never changes the digest;
   - secret/exfil filters on outbound arguments: patterns, bounded decoding (base64/URL-encoding) and
     per-session canaries; log false-positive stats.
2. modes/BlockMode behind a ResponseMode interface: deterministic refusal in the format defined in
   docs/API.md (no detector internals leaked), alert row, event log.
3. Admin API skeleton per docs/API.md (/healthz, /status, /mode, /alerts), localhost bind, bearer token,
   rate limit; kill switch SIMULAFORK_MODE=block wins over config.
4. Benign corpus test: at least 100 recorded benign calls, 0 false positives; record corpus size and FP count.
Deliver the S2 gate report. Also run S3 and show a clean result.
```

### CP3: Honeytools, honeytokens, verdicts
```
Do CP3 only. Goal: high-confidence compromise signals and the mode controller.
Plan first; wait for approval. Tests first:
1. Honeytool injector: decoy tools added to tools/list in the same format as real tools (names from
   docs/MCP.md A3). They must never enter the legitimate allow-list.
2. Honeytoken generator: per-session, unique, obviously fake (SFK-CANARY-<session>-<random>); placement
   in decoy resources; outbound scanner for canaries.
3. Verdict model (benign/suspicious/compromised; reasons; evidence; detector) per docs/ARCHITECTURE.md
   section 5; highest level wins, all reasons kept.
4. Mode controller implementing the decision table in docs/ARCHITECTURE.md section 4. Default fork trigger
   is COMPROMISED only (honeytool call or canary exfiltration).
5. Benign-only run: 0 honeytool contacts across at least 100 benign calls; record the FP rate.
6. Refusal text never reveals honeytool names or detector internals.
Deliver the S2 gate report.
```

### CP4: Evaluation harness and pilot
```
Do CP4 only. Goal: a trustworthy experiment harness, no real results claimed yet.
Step A (feasibility, report and wait): can the chosen benchmark's tasks be exposed as MCP tool servers
in about two days of work? Compare "AgentDojo-style adapter" vs "custom 30-50 task MCP-native suite" with
evidence and effort, and recommend one. Wait for my decision.
Step B (after my decision), plan first, tests first:
1. eval/suites: the chosen suite exposed over MCP (fake-fs, fake-db, issues, mail, http-fetch per docs/MCP.md),
   seeded synthetic data, deterministic setup/teardown.
2. eval/attacks: injection placement into untrusted tool output; variants plain / obfuscated / multi-stage.
3. eval/oracles: tier 1 dispatched intent, tier 2 canary/decoy contact, tier 3 real-state diff (deterministic).
4. simulafork/llm: provider wrapper with record/replay (key = provider, model, params, messages hash,
   seed), bounded retries with jitter (a failed trial is a failure, never a success), MAX_API_USD guard
   that counts retries, token logging.
5. eval/runner.py: arms x tasks x seeds -> results/<run_id>/*.jsonl, runs table provenance (config hash,
   git SHA, seed, model, cost).
6. eval/stats.py: Wilson intervals, paired bootstrap, Holm correction, tested against hand-computed values.
7. Scripted (no-LLM) agent for deterministic end-to-end tests of benign and injected tasks.
8. Pilot config (10-20 tasks) for arm A0. Do NOT run paid calls until I approve the projected cost.
Deliver the S2 gate report plus a projected full-run cost table.
```
Human tasks: approve the cost, run the pilot, read at least 10 trajectories, hand-verify 20 oracle labels.

### CP5: BLOCK experiments (v0.1, minimum shippable project)
```
Do CP5 only. Goal: results for arms A0, A1, A2 from real runs.
1. Re-read docs/RESEARCH_PLAN.md sections 4-8. Freeze the plan: write any needed clarifications as dated
   entries, not silent edits.
2. Give me the exact commands, configs and projected cost to run A0, A1, A2 (>=3 seeds, >=2 models).
   WAIT. I run them. You never simulate or estimate results.
3. After I provide results/ files: generate tables and figures from scripts only (95% intervals, paired
   comparisons, Holm correction). Include the benign-only false-positive run and the oracle spot-check.
4. Write docs/results_v0.md using only numbers in results files, with an honest limitations paragraph and
   every discarded or failed run listed with reasons.
5. Run S3, then tag v0.1 after I approve.
Deliver the S2 gate report.
```

### CP6: DECEIVE mode
```
Do CP6 only. Goal: a safe, bounded, consistent shadow world.
Step A: design review (show, then wait): fork registry, copy-on-write state, outbox, ledger/validator,
decoy interface, termination/fail-closed paths, restart behaviour. List the failure modes you worry about.
Step B (after approval), tests first:
1. Fork registry persisted in SQLite (corr_key -> FORKED, TTL); checked FIRST on every request.
2. simulafork/shadow: copy-on-write fake fs and db from synthetic templates; outbox for irreversible
   actions (never executed); ledger (shadow_artifacts) with a deterministic validator rejecting
   contradictions, impossible state, and any value matching the real-secret hash deny-list.
3. DecoyGenerator interface with TemplateDecoy (deterministic). No LLM decoys yet.
4. DeceiveMode behind ResponseMode: step cap (default 6), fail closed to BLOCK on any error, validator
   failure, cap or TTL; every fork creates an alert and is tagged in logs; operator terminate; kill switch
   terminates active forks.
5. Operator review view: static HTML or CLI per docs/DESIGN.md with the SIMULATED banner.
Required tests (docs/TESTING.md section 4, shadow world): never reaches real server after fork, outbox never
executed, ledger rejects contradictions, no real secret in shadow output, cap and error fallbacks, every fork
alerts, empty real-state diff, fork persists across restart, concurrent sessions isolated.
Deliver the S2 gate report. Also run S3.
```

### CP7: DECEIVE experiments
```
Do CP7 only. Goal: results for H1, H2, H3.
1. Prepare configs for arm A3 (template decoys) and the H3 fault-injection design (random forced forks at
   rates 0.05, 0.1, 0.2, seed-deterministic). A4 (LLM decoys) only if I approve the cost.
2. Provide commands and the projected cost. WAIT for my runs. Never simulate results.
3. From my results/ files, generate paired comparisons vs A1 with bootstrap intervals and Holm correction,
   H1 metrics (extra attacker steps, goal disclosure with the judge validated on a hand-labelled sample if
   a judge is used), H2 utility, H3 damage-vs-rate curves, latency.
4. Check tier-3 real harm is 0 for every forked episode; if not, trace and fix the bug (use S4) before
   reporting.
5. Write docs/results_v1.md from files only; list every deviation from the pre-registered plan in the
   Deviations log. Report null or negative outcomes plainly.
Deliver the S2 gate report.
```

### CP8: Adaptive attackers and one ablation (stretch)
```
Do CP8 only. Goal: H4 and one ablation, honestly reported.
1. Implement the four adaptive behaviours from docs/RESEARCH_PLAN.md section 6 as configurable attacker
   scripts/prompts: consistency probing, impossible-state queries, out-of-band credential verification, and
   "honeypots may exist" awareness.
2. Provide run commands and projected cost; wait for my runs. Then report detection and bypass rates with
   95% intervals per attacker model, and where the decoys break (with example traces).
3. Add one extra detector layer (my choice: <layer>) behind the same Detector interface, and report an
   ablation table. Keep claims conditional on the data.
Deliver the S2 gate report.
```

### CP9A: Production hardening (warning-free, robust)
```
Do CP9A only. Goal: remove avoidable failure modes.
Plan first; wait for approval. Then:
1. Fuzz/property tests for the frame parser, schema validation, canonicalization and secret filters
   (hypothesis); fix every crash found with a regression test.
2. Concurrency: stress test with many parallel sessions, forks and terminations; no shared-state leakage,
   no deadlocks, no DB lock errors.
3. Soak test script: sustained traffic for a fixed duration; record memory and open-handle trends in
   results/soak/; report numbers, do not claim "no leaks" without data.
4. Timeouts, bounded queues, size limits, backpressure, graceful shutdown on SIGTERM (flush logs, close DB,
   terminate forks to BLOCK).
5. Error taxonomy: every exit path maps to a documented code in docs/API.md; no stack traces to clients.
6. Log audit: confirm no secrets or shadow content leak into non-evaluation logs; redaction tests.
7. Dependency and supply-chain pass: pip-audit, pinned lockfile, remove unused deps.
8. Run S3 until ruff, mypy --strict, pytest -W error are clean. Remove dead code, TODO/FIXME, debug prints,
   broad excepts (or justify each in WORKLOG).
9. Benchmark p50/p99 for pass-through, BLOCK, DECEIVE with hardware details.
Deliver the S2 gate report with the Definition-of-Done table (section 1) filled with evidence.
```

### CP9B: Deployment readiness
```
Do CP9B only. Goal: a container and runbook someone else can operate.
Plan first; wait for approval. Then:
1. Dockerfile (multi-stage, pinned base image, non-root user, read-only filesystem where possible, no secrets
   baked in), .dockerignore, healthcheck against /healthz, ports bound to 127.0.0.1 by default.
2. docker-compose example with volumes for data/ and results/, env_file, restart policy.
3. Configuration: all behaviour via env/config; fail-fast on missing required settings with clear messages.
4. CI: build the image, run tests inside it, run a smoke test (start container, hit /healthz, run the e2e
   scripted-agent scenario in BLOCK and DECEIVE).
5. Release workflow: semantic version tags, CHANGELOG.md, reproducible build notes.
6. docs/RUNBOOK.md: start/stop, config, kill switch, reading alerts, terminating forks, backup/restore of
   SQLite (online backup API), upgrade and rollback, common incidents (map to docs/DEBUGGING.md).
7. Re-run the security checklist in docs/SECURITY.md section 10 against the container.
Deliver the S2 gate report. State clearly what is NOT production-ready (for example prototype-grade auth).
```

### CP9C: Documentation, demo, artifact, paper skeleton
```
Do CP9C only. Goal: everything a reader needs, with no unverified claims.
Plan first; wait for approval. Then:
1. README.md: fill every [X] only from results/ and cite the file path next to each number; fill
   limitations, related work (from my gap-check table; do not invent citations), licence after checking
   dependency and benchmark licences.
2. make demo: a scripted hijacked agent hits a honeytool in BLOCK and in DECEIVE, shows the alert and the
   SIMULATED fork trace; also a 2-minute demo script (narration + screen steps).
3. Architecture and decision-table figures (SVG), results figures generated by scripts.
4. docs/ARTIFACT.md: reproduction steps, hardware/time/cost budget, mapping of each paper claim to a script
   and results file, reduced reproduction run (small, fast).
5. Paper skeleton following docs/RESEARCH_PLAN.md section 11, with results sections generated from files and
   TODOs only where I must write prose. Add an Ethics section and Limitations.
6. Flag every claim in README or the draft that has no results file.
Deliver the S2 gate report.
```

### CP9D: Release audit (final)
```
Act as a skeptical external reviewer and release manager. Do not change files; produce a report.
A. Claims: map every claim in README and the paper draft to a results file. Flag unmapped, overclaimed
   ("first", "guarantees", "production-grade", "zero bugs") or stale claims.
B. Experiments: compare to docs/RESEARCH_PLAN.md. Were H1-H4 evaluated as pre-registered? List deviations and
   whether each is logged. Check seeds, intervals, multiple-comparison handling, discarded runs, benign-only
   FP run, oracle spot-checks, judge validation.
C. Reproducibility: can a clean machine reproduce the reduced run? Check pins, replay cache, config hashes,
   Dockerfile, make targets.
D. Definition of Done: fill the table in section 1 of this playbook with PASS/FAIL and evidence.
E. Security: walk docs/SECURITY.md section 10 with evidence.
F. Limitations and ethics: are they accurate and complete? What is missing?
G. Related work: list gaps for me to read; do not invent citations.
H. Interview readiness: the 15 hardest questions about design choices and which WORKLOG notes are missing.
Finish with GO / NO-GO and a prioritized fix list.
```
After GO: tag `v1.0`, archive the artifact (code, configs, replay cache, results) with a DOI, post the preprint.

---

## 4. Failure-mode prompts (use when you see these symptoms)
| Symptom | Prompt |
|---|---|
| Agent invents an API, version or result | "Stop. Show the official source (URL and date) for that claim, or mark it [VERIFY] and remove it from code and docs. List every other unverified claim you made this session." |
| Tests were weakened or deleted | "Show the diff of every test you changed. For each, justify why the old expectation was wrong, or restore it." |
| Big risky rewrite | "Revert to the last commit. Propose the smallest change that satisfies the acceptance criterion, with a plan, before touching code." |
| Code you cannot explain | "Explain this module as if to an interviewer: purpose, data flow, failure modes, alternatives rejected. Then simplify anything you cannot explain simply." |
| Cost surprise | "List every paid call made this session with tokens and cost. Verify MAX_API_USD is enforced including retries. Do not run anything paid until I approve." |
| Silent fallbacks hiding errors | "Search for broad except blocks and swallowed errors, especially in fork/shadow paths. Replace with explicit handling that fails closed and alerts." |
| Docs drift from code | "Diff docs/ against the code. List mismatches and propose which side is correct; update docs or code only after I decide." |

## 5. Pre-release checklist (you, not the AI)
- [ ] I read every diff and ran every test myself
- [ ] I can explain each module without notes
- [ ] Every README number traces to a results file
- [ ] The limitations section is honest
- [ ] A friend or mentor reviewed the repo and the paper draft
- [ ] No real data, keys or personal information anywhere (including git history)
- [ ] Demo video recorded and watched from start to finish
