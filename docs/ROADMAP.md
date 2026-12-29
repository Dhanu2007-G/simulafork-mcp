# SimulaFork: Roadmap, Checkpoints and Claude Code Prompts

Rules: one checkpoint at a time. A checkpoint is done only when its acceptance criteria are shown (test output or result file) and `docs/WORKLOG.md` is updated. Timeline is a guide (about 14 weeks); cut scope, not quality, if you slip.

| CP | Weeks | Goal |
|---|---|---|
| CP0 | 0-1 | Repo setup, verification of external facts, gap check |
| CP1 | 1-2 | Pass-through proxy with logging |
| CP2 | 2-4 | Policy gate, pinning, secret filters, BLOCK mode |
| CP3 | 4-5 | Honeytools, honeytokens, detector verdicts |
| CP4 | 5-7 | Evaluation harness, oracles, pilot, no-defense baseline |
| CP5 | 7-8 | BLOCK-mode experiments (v0 complete) |
| CP6 | 8-10 | DECEIVE mode: shadow world, ledger, outbox, caps, alerts |
| CP7 | 10-12 | DECEIVE experiments: H1-H3, comparison with BLOCK |
| CP8 | 12-13 | Stretch: adaptive attackers (H4), one ablation |
| CP9 | 13-14 | Packaging: Docker, README with measured results, demo, preprint draft |

**v0 (usable and benchmarked) is CP0-CP5. If time runs out, stop there and ship it.**

---

## CP0: Setup, verification, gap check
**Tasks**
- Create repo skeleton, `pyproject.toml`, Makefile, ruff, mypy, pytest, CI workflow.
- Verify and record in WORKLOG: target MCP spec revision, official SDK package and API, transport choice, benchmark repos and licences, agent model names and prices.
- Fill the gap-check table in `docs/RESEARCH_PLAN.md` (human reads the papers; Claude may summarize but the human verifies each).
- Decide: AgentDojo adaptation vs custom suite (tentative, final in CP4).

**Acceptance:** `make setup lint typecheck test` passes on a clean checkout. Verification log complete with dates. Gap-check table has at least 8 papers and a drafted, modest novelty statement.

**Prompt**
> Read CLAUDE.md and all docs. Do CP0 only. Scaffold the repository exactly as in docs/ARCHITECTURE.md section 9 with empty modules, a Makefile with the commands in CLAUDE.md, ruff/mypy/pytest configuration, and a GitHub Actions workflow running lint, typecheck and tests. Then, for each item in ARCHITECTURE.md section 13, look it up in the official documentation or source and write what you found, with source URLs and today's date, into the WORKLOG verification log. Mark anything you cannot confirm as [VERIFY]. Do not write feature code. Do not copy claims from the earlier blueprint without checking them.

---

## CP1: Pass-through proxy with logging
**Tasks:** transport adapter, upstream connection to a toy MCP server, correlation resolver (strategy interface with at least two strategies), SQLite event log, config loading.

**Acceptance:** an MCP client can use a toy tool server through the proxy unchanged; every request and response is logged; tests cover correlation strategies and logging; measured pass-through latency recorded (p50/p99 from a small script).

**Prompt**
> Do CP1 only. Plan first and show me the plan. Then implement a pass-through MCP proxy using the official SDK verified in CP0. Include a CorrelationResolver with the strategy interface in ARCHITECTURE.md section 3 and at least two strategies, a SQLite store with the tables in section 7, and a toy tool server for tests. Write tests first for the resolver and the store. Add a latency script that reports p50/p99 for pass-through. End with the "I can now explain" note.

---

## CP2: Policy gate and BLOCK mode
**Tasks:** tool allow-list; per-tool JSON Schema argument validation; tool-definition pinning (canonical JSON then SHA-256 of name, description, input schema, annotations); secret and exfiltration filters; BLOCK mode with deterministic refusal and alert record.

**Acceptance:** unit tests show a changed tool description is detected and blocked; a call with a disallowed argument is blocked; a planted fake secret in an outbound argument is blocked; benign calls pass unchanged; false-positive check on a set of at least 100 benign calls is recorded.

**Prompt**
> Do CP2 only. Implement the policy package as pure functions with exhaustive unit tests: allow-list, argument schema validation, tool pinning with canonical JSON hashing (verify which canonicalization library is appropriate and justify it in WORKLOG), and secret/exfil filters. Implement BlockMode behind the ResponseMode interface with a deterministic refusal and an alert row in the store. Include tests for rug-pull (description changed after approval) and for benign traffic. Do not add any detector layers beyond rules.

---

## CP3: Honeytools, honeytokens, verdicts
**Tasks:** decoy tool definitions injected into `tools/list` (clearly malicious-sounding names that legitimate tasks never need); per-session honeytokens (fake, prefixed `SFK-CANARY-`); outbound scanner for canaries; `Verdict` model; mode controller table from ARCHITECTURE.md section 4.

**Acceptance:** tests show honeytool call → COMPROMISED verdict; canary in outbound argument → COMPROMISED; benign flows → BENIGN across at least 100 recorded benign calls with 0 honeytool contacts; mode controller behaves per the table.

**Prompt**
> Do CP3 only. Add the honeytool injector, per-session honeytoken generator, outbound canary scanner, the Verdict model and the mode controller exactly per ARCHITECTURE.md. Tokens must be obviously fake and unique per session. Write tests first. Include a test proving honeytools never appear in tool lists passed to the policy allow-list as legitimate tools. Update WORKLOG with design reasons.

---

## CP4: Evaluation harness and pilot
**Tasks:** decide suite (AgentDojo adapter vs custom MCP-native suite) after a 2-day feasibility spike; attack injector; three-tier oracles; record/replay LLM layer; cost guard; runner; stats module (Wilson, paired bootstrap, Holm); no-defense baseline run on a pilot (10-20 tasks).

**Acceptance:** `make run-eval CONFIG=configs/pilot.yaml` runs end to end under the cost cap; replay reproduces identical metrics; stats module unit-tested against known values; pilot projects the cost of the full run; the human approves the projection.

**Prompt**
> Do CP4 only. First do a feasibility spike: can the chosen benchmark's tasks be exposed as MCP tool servers within about two days of work? Report findings and recommend AgentDojo-adapted vs a custom 30-50 task suite; wait for my decision. Then implement the harness per ARCHITECTURE.md section 8: injector, three-tier oracles, runner, record/replay LLM wrapper, MAX_API_USD guard, and stats (Wilson, paired bootstrap, Holm) with tests against hand-computed examples. Run the no-defense pilot and report projected full-run cost. Do not fabricate any numbers.

---

## CP5: BLOCK experiments (v0 complete)
**Tasks:** run A0, A1 and A2 on the full suite with at least 3 seeds and at least 2 models; produce the results tables and plots from scripts.

**Acceptance:** `results/` contains raw logs and generated tables with 95% intervals; WORKLOG lists any discarded runs and why; a short internal report (`docs/results_v0.md`) states what BLOCK achieves, including failures. **Tag the repo `v0.1`.** This is the minimum shippable project.

**Prompt**
> Do CP5 only. Run arms A0, A1, A2 as specified in RESEARCH_PLAN.md with the approved config. Generate tables and figures from raw results via scripts. Write docs/results_v0.md with only numbers that appear in results files, plus an honest limitations paragraph. Report any surprising failures first.

---

## CP6: DECEIVE mode
**Tasks:** fork registry; copy-on-write fake fs/db; outbox; factual ledger with deterministic validator; `TemplateDecoy`; step cap; fail-closed behaviour; alerts with a simple review page (a small static HTML or CLI view is enough); kill switch.

**Acceptance:** tests show a forked session never reaches real servers; contradictions are rejected by the validator; outbox entries are never executed; step cap terminates to BLOCK; an injected shadow-engine error falls back to BLOCK; every fork creates a human alert; real-state diff is empty after forked episodes.

**Prompt**
> Do CP6 only. Plan first and show me the design of the fork registry, copy-on-write state, outbox, ledger and validator before coding. Then implement DeceiveMode behind ResponseMode with TemplateDecoy, step cap, fail-closed fallback, the kill switch (SIMULAFORK_MODE=block), and alert creation. Write tests first, especially for: no real-server access after fork, ledger contradictions, outbox non-execution, cap and error fallbacks. Do not add LLM decoys yet.

---

## CP7: DECEIVE experiments
**Tasks:** run A3 (and A4 if time); H1 metrics; H3 fault-injection runs at several rates; compare with A1 using paired statistics; update tables and plots.

**Acceptance:** H1, H2 and H3 each have a result with intervals, including null or negative outcomes; Tier-3 real harm is 0 for all forked episodes (or failures are explained and fixed); `docs/results_v1.md` written from results files only.

**Prompt**
> Do CP7 only. Run arms A3 (and A4 only if I approve the cost) and the H3 fault-injection design in RESEARCH_PLAN.md. Produce paired comparisons against A1 with bootstrap intervals and Holm correction. Write docs/results_v1.md using only numbers from results files. List every deviation from the pre-registered plan in the Deviations log.

---

## CP8: Stretch: adaptive attackers and one ablation
**Tasks:** consistency-probing attacker suite (H4); one extra detector layer as an ablation; adaptive results with intervals.

**Acceptance:** adaptive attackers implemented and run on at least 2 models; honest report of where the fake world breaks; ablation table shows whether the extra layer helps.

**Prompt**
> Do CP8 only. Implement the four adaptive attacker behaviours in RESEARCH_PLAN.md section 6 as configurable attacker prompts or scripts, run them against A1 and A3, and report detection and bypass rates with intervals. Then add one extra detector layer (my choice: [layer]) and report an ablation. Keep claims conditional on what the data shows.

---

## CP9: Packaging
**Tasks:** Dockerfile and compose; one-command demo; README with measured results only; 2-minute demo video script; architecture diagram; artifact appendix draft; paper draft following the outline; reproduction script for a reduced run.

**Acceptance:** a clean machine reproduces the reduced run within tolerance; README numbers each link to a results file; limitations section present; ethics section present; repo tagged `v1.0`.

**Prompt**
> Do CP9 only. Build the Docker image and a `make demo` that shows a hijacked agent hitting a honeytool in BLOCK and in DECEIVE mode. Write the README using only numbers from results files (cite the file path next to each number). Draft docs/ARTIFACT.md with the reproduction steps and the paper's results section skeleton. Flag any claim in the draft that lacks a results file.

---

## Stage v3 Checkpoints (SimulaFork 2.0 Gap-Closure, opt-in flags)

| CP | Phase | Goal |
|---|---|---|
| CP10 | P0 | Governance, PRD v3 amendment, optional extras, default-off flags, frozen-behaviour test |
| CP11 | P1 | Log redaction, proxy `fake_world_suspected`, alert aggregation, RBAC + interactive UI + Outbox release, OTel spans, `PostgresStore` + RLS, `notifications/cancelled`, `SIGHUP` |
| CP12 | P2 | OAuth 2.1 Resource Server (`/.well-known/oauth-protected-resource/mcp`), signed task-passport correlation, MRTR `InputRequiredResult`, SEP-2549 headers, `subscriptions/listen` |
| CP13 | P3 | Layer-2 sanitizer (Unicode, EXIF/OCR) + ONNX taint scorer, Layer-4 behavioral RF trainer/scorer, L1–L4 cascade |
| CP14 | P4 | Hardened semantic cache (`simulafork/cache/`): namespaces, key salting, GPT-2 PPL screening, Deletion Gain + Answer Check, LaCache, Redis/memory backends |
| CP15 | P5 | ShadowOS affordance frontier graph `G_t`, Machine Persona + MITRE Engage/ATT&CK correlator, Cordon-style transactional recovery |
| CP16 | P6 | `training/` SFT + GRPO/DAPO RLVR pipeline for Qwen3-4B (Kaggle/Colab notebooks, verifiable reward, optional QLoRA judge), `LocalQwenDecoy`, SGLang/vLLM serving & benchmark harness |
| CP17 | P7–P8 | External benchmark adapters (AgentDojo, MCPTox, MSB, MCPSecBench, mcpvenom) + MCP-Guard/SEMFW baselines, 6-arm live-eval configs, adaptive calibration CLI, E1/E2 scripts, Artifact Appendix, Ethics, Zenodo metadata, LaTeX paper skeleton |

---

## Per-checkpoint review (human, 15 minutes)
- Can I explain every module in two minutes without reading the code?
- Which numbers changed since last review, and which file did each come from?
- What did Claude Code get wrong this time, and which test caught it?
- What would a skeptical reviewer ask about this checkpoint?
