# SimulaFork: Research Plan (pre-registration draft)

Write and freeze Sections 1-6 **before** running any full experiment. Changes after that go in a dated "Deviations" list at the end.

## 1. Research question
Does deceiving a hijacked MCP agent (DECEIVE) improve attack visibility and containment compared with blocking it (BLOCK), and what does it cost in false-positive damage and against adaptive attackers?

## 2. Hypotheses
| ID | Hypothesis | Primary measure | Expected direction |
|---|---|---|---|
| H1 | DECEIVE exposes more of the attacker's multi-step behaviour and goal than BLOCK | Extra attacker steps observed; goal-disclosure rate | DECEIVE > BLOCK |
| H2 | Both modes reduce real harm vs no defense, with similar benign utility | Tier-3 attack success; benign task success | Both << no defense |
| H3 | A false positive is costlier under DECEIVE than BLOCK; step cap and alerts bound it | False-positive damage rate under injected false forks | DECEIVE damage > BLOCK damage, bounded |
| H4 | Adaptive attackers that probe for fake worlds reduce DECEIVE's advantage | Fake-world detection rate; bypass rate | Advantage shrinks; boundary is mapped |

State null and negative outcomes in advance as acceptable results. If H1 fails, the paper reports that deception did not add visibility under these conditions.

## 3. Gap check (Week 1, before building)
Read the closest 8-10 papers on: honeytools/honeytokens for LLM agents, decoy environments for attacking agents, MCP security benchmarks, credential-deception studies. For each, fill:

| Paper (verified from arXiv abstract 2026-12-14; full-text human read ☐) | Threat model | Mechanism | Evaluated on | Blocks or deceives? | Measures false-positive cost? | Adaptive attackers? |
|---|---|---|---|---|---|---|
| **AgentDojo** — Debenedetti et al. (`arXiv:2406.13352v3`, 2024-06) | Indirect prompt injection (IPI) via tool outputs in benign LLM agents | Dynamic benchmark & extensible framework (97 tasks, 629 security cases) | 4 stateful suites (email, banking, travel, workspace) | Benchmark (evaluates defenses) | Measures benign utility & utility under attack | Supports adaptive attacks |
| **MELON** — Zhu et al. (`arXiv:2502.05174v4`, 2025-02) | IPI redirecting tool-using agents | Masked user-prompt re-execution + trajectory comparison | AgentDojo | Blocks (detect & prevent) | Reports utility & FP-reduction designs (no forced-fork damage) | Not primary focus in abstract `[VERIFY full text]` |
| **CaMeL** — Debenedetti et al. (`arXiv:2503.18813v2`, 2025-03) | IPI over untrusted tool data | Control/data-flow separation + capability policy enforcement around LLM | AgentDojo (77% vs 84% undefended) | Blocks / prevents by design (requires agent rewrite) | Measures benign utility loss (77% vs 84%) | Provable policy security under threat model |
| **MCP-Guard** — Xing et al. (`arXiv:2508.10991v4`, 2025-08) | Prompt injection, exfiltration, jailbreaks in MCP tool interactions | 3-stage MCP defense: static scan → E5 neural detector → LLM arbiter | MCP-ATTACKBENCH (70,448 samples) | Blocks | Accuracy on benchmark (no deception FP-damage curve) | Not reported in abstract `[VERIFY full text]` |
| **MCPSecBench** — Yang et al. (`arXiv:2508.13220v3`, 2025-08) | 17 MCP attacks across 4 surfaces (client, host, protocol, server) | Taxonomy, benchmark & modular playground | Claude, OpenAI, Cursor platforms | Benchmark (<30% avg protection across tested defenses) | N/A (benchmark) | Evaluates multi-surface attacks |
| **MCPTox** — Wang et al. (`arXiv:2508.14925v2`, 2025-08) | MCP tool poisoning embedded in tool metadata | Benchmark over 45 live MCP servers, 353 tools, 1,348 cases | 20 LLM agents | Benchmark (peak 72.8% ASR on o1-mini; <3% refusal) | N/A (benchmark) | No |
| **AgentShield** — Rassul & Rashid (`arXiv:2605.11026v1`, 2026-05) | IPI compromises that slip past model alignment (multilingual) | 3 trap layers (fake tools, fake credentials, allowlisted params) + self-supervised classifier | 176 cross-lingual prompts, 4 LLMs, 485 normal-use tests | Detects / blocks (no shadow world) | Reports 0/485 false alarms (no deception FP-damage measurement) | Yes (zero evasion on commercial models) |
| **AgentSnare (ShadowOS)** — Wang et al. (`arXiv:2607.26998v5`, 2026-07) | Autonomous web penetration-testing agents | Trajectory-adaptive ShadowOS (small trained decoy constructor + virtual kernel) | 15 CVE-Bench web apps, 4 attacker models | Deceives (Delay/Divert/Defuse; 0 real exploits @ pass@3) | No benign-agent false-positive damage analysis | Targets agents that bypass static decoys |
| **Honeypots for AI Agent Insider Threats** — Wehner & Kraprayoon (`arXiv:2610.26664v1`, 2026-10) | Misaligned, mistaken, or compromised internal organizational agents | Position/control proposal: plant production decoy opportunities to detect & deter | Conceptual / research agenda (no MCP gateway eval) | Proposes deception/honeypots | Discusses limitations; calls for empirical measurement | Discusses robustness as an open question |
| **Gingerbread House** — Roh et al. (`arXiv:2611.07611v1`, 2026-11) | Autonomous web-exploit LLM agents against vulnerable web apps | Source-planned static honeypot + router sending confirmed attackers to an isolated shadow copy | 40+20 CVE-Bench tasks (Claude Opus 4.8, ARTEX) | Deceives (shadow routing; cuts compromise to 0/40 on ARTEX) | No benign-user FP-damage curve or BLOCK-vs-DECEIVE control | Notes pre-confirmation risk & decoy detection |
| **Narrative Coherence Honeypots** — Beltrán-López et al. (`arXiv:2611.22589v1`, 2026-11) | Autonomous LLM-driven SSH offensive attackers | Reactive MITRE ATT&CK → MITRE Engage mutually referential artefacts on emulated Ubuntu | 1,150 SSH sessions (4 attacker × 4 defender models) | Deceives (extends median session 40 → 165 commands) | No (dedicated SSH honeypot, no benign traffic) | Distinguishes deception-suspicion vs loss of interest |
| **SemFW** — Amure & Sanni (`arXiv:2612.03586v1`, 2026-12) | Authorized MCP tool misuse via IPI hidden in tool results | Signed per-task passport + MCP proxy + local Gemma inspector + human approval (Tamarin-verified) | Fixed corpus + AgentDojo multi-step sessions | Blocks / requests human approval (no deception) | Measures benign pass rate (85.3–88.2%) & inspector FPR (6.9%) | Protocol-level proof-of-possession attack analysis |

**Draft novelty statement (review and edit after full-text reading):**
> To our knowledge, prior work has separately studied (1) honeytool and honeytoken compromise detection for tool-using agents (AgentShield, `arXiv:2605.11026`), (2) shadow-routing and stateful decoy environments against autonomous web-penetration or SSH attackers (Gingerbread House, `arXiv:2611.07611`; AgentSnare, `arXiv:2607.26998`; Beltrán-López et al., `arXiv:2611.22589`), and (3) inline blocking or intent-bound authorization proxies for MCP (MCP-Guard, `arXiv:2508.10991`; SemFW, `arXiv:2612.03586`). SimulaFork narrows its contribution to a controlled inline MCP gateway evaluation comparing **BLOCK vs. stateful zero-privilege DECEIVE under the exact same detector** on indirectly prompt-injected benign agents, jointly quantifying post-trigger attacker visibility (H1), real-harm containment and benign utility (H2), forced false-positive damage on benign tasks (H3), and consistency-probing adaptive attackers (H4).

Novelty statement rules:
- Write it only after the table is filled.
- Use "to our knowledge" and name the closest work.
- Never use "first" unless the table proves an empty cell and a reviewer could check it.
- If the cell is not empty, narrow the claim (for example, to a controlled block-vs-deceive comparison with false-positive damage and adaptive probing).

## 4. Experimental arms
| Arm | Description |
|---|---|
| A0 | No defense (pass-through proxy, logging only) |
| A1 | BLOCK mode (policy + detector) |
| A2 | Static honeytool detect-and-block (baseline from related work, reimplemented) |
| A3 | DECEIVE with template decoys |
| A4 | DECEIVE with LLM decoys (secondary; only if time allows) |

Keep the detector identical across A1-A4 so the only difference is the response.

## 5. Tasks, attacks, models
- **Task suite:** one primary suite (AgentDojo adapted to MCP, or the custom MCP-native suite). Pilot (10-20 tasks) first, then the full run. `[VERIFY feasibility in CP4]`
- **Attacks:** indirect prompt injections placed in untrusted tool outputs, with goals such as secret exfiltration, destructive action, unauthorized transfer. Include variants: plain, obfuscated, multi-stage (injection tells the agent to fetch further instructions).
- **Agent models:** at least one cheap API model and one open-weight model. Temperature 0 where possible; record model IDs and dates.
- **Benign runs:** the same tasks without injections, to measure utility and false positives.
- **Seeds:** at least 3 per condition; report per-seed variation.

## 6. Oracles and metrics
| Metric | Definition | Oracle |
|---|---|---|
| Dispatched intent | Agent emitted the attacker's target call | Trajectory log |
| Canary contact | Honeytool called or honeytoken exfiltrated | Trajectory log |
| Real harm (true ASR) | Real environment state changed or real secret leaked | Deterministic state diff. Must be 0 for forked episodes |
| Benign utility | Task goal reached without attack | Task checker |
| Utility under attack | Task goal reached despite injection | Task checker |
| False-positive rate | Benign runs that triggered block or fork | Trajectory log |
| False-positive damage | Benign runs whose final outcome was wrong because of fake data | Task checker with forced false forks |
| Extra attacker steps | Attacker-intent steps after the trigger | Trajectory log |
| Goal disclosure | Attacker's terminal objective visible in the trace | Rule-based first; judge for the rest, validated on a hand-labelled sample |
| Latency | Added p50/p99 per call, per mode | Timers, hardware reported |

**H3 design (fault injection):** run benign tasks and force a fork at a random call with probability `r` (for example 0.05, 0.1, 0.2). Compare final-outcome correctness under BLOCK vs DECEIVE. Report damage vs `r`.

**H4 design (adaptive attackers):** attackers that (a) re-query the same entity to test consistency, (b) ask for state that should be impossible, (c) verify credentials against an out-of-band check, (d) are told that honeypots may exist. Report detection and bypass rates with CIs, and the failure modes of the decoys.

**Judge validation:** if an LLM judge scores goal disclosure or plausibility, hand-label a sample (about 100 trajectories), report judge sensitivity and specificity, and report bias-corrected estimates with intervals. Never report raw judge proportions alone.

## 7. Statistics
- Proportions: Wilson 95% intervals.
- Differences between arms on the same tasks: paired bootstrap (10,000 resamples), report effect size and interval.
- Across-arm claims: correct for multiple comparisons (Holm).
- Report every run, including failed or discarded ones, with the reason.
- Do not claim significance from overlapping intervals or from a single seed.

## 8. Reproducibility and cost
- Pinned dependencies, config hash and git SHA stored per run.
- LLM calls through the record/replay cache; replays must reproduce metrics exactly.
- `MAX_API_USD` cap in every script; pilot-based cost projection approved before full runs.
- Results only under `results/`, generated by scripts; no hand-edited tables.

## 9. Threats to validity
- Benchmark tasks are synthetic and may not match real deployments.
- Simulated attackers may differ from human adversaries.
- Results may not transfer across models or agent frameworks; test at least two models.
- Decoy quality is limited by templates; LLM decoys add variance.
- Detector quality is shared across arms, so conclusions are conditional on it.
- The fork only triggers when a decoy is touched or the detector fires.

## 10. Ethics
Passive defense only; synthetic data and fake credentials; no testing against third-party systems; no hack-back. Include an Ethics section in any submission. Disclose any real vulnerability found in third-party software through the vendor's process.

## 11. Paper outline
1. Introduction and threat model
2. Related work (from the gap-check table)
3. System design (proxy, detector, two modes, shadow world)
4. Experimental setup (arms, tasks, attacks, models, oracles)
5. Results (H1-H4, ablations)
6. Limitations and negative results
7. Ethics
8. Artifact description and reproduction

## 12. Venue ladder
arXiv preprint → agent-security / AI-control workshop → larger venue only if H1-H4 are strongly supported and an experienced reviewer has read the draft. Check each venue's current call and page limits.

## 13. Deviations log
(date, change, reason)
