# SimulaFork: Product Requirements Document (PRD)

Status: draft v1. Numbers in `[brackets]` are placeholders until measured.

## 1. Overview
SimulaFork is a security gateway for AI agents that use MCP tools. It sits inline between the agent (MCP client) and tool servers, detects indirect prompt-injection hijacks, and responds in one of two modes: **BLOCK** (refuse) or **DECEIVE** (fork the session into a zero-privilege shadow world and observe).

## 2. Problem
Agents trust the content they read: GitHub issues, documents, web pages, tool outputs. Hidden instructions in that content can hijack an agent that holds real credentials, leading to secret leakage, destructive actions or runaway cost. Most defenses detect and refuse. Refusal stops one action but reveals little about the attacker's goal and gives the attacker immediate feedback. It is not established, under controlled conditions, whether continuing the hijacked session in a fake world gives better security outcomes, nor what it costs when the detector is wrong.

## 3. Users
| User | Need |
|---|---|
| Agent developer / platform team | Inline protection for agents with real credentials; clear logs of attempted attacks |
| Security engineer | Evidence of attacker intent; low false-alarm cost; safe failure behaviour |
| Researcher (the author) | A controlled testbed that runs both responses under the same detector |

## 4. Goals
- G1: An MCP proxy that enforces tool policy and detects compromise with low false positives.
- G2: Two interchangeable response modes under one detector, so comparisons are fair.
- G3: A safe shadow world: consistent across turns, bounded in length, never touching real systems.
- G4: A reproducible evaluation harness with deterministic oracles and honest statistics.
- G5: A demo, a results table with confidence intervals, and a preprint.

## 5. Non-goals and out of scope
The following items were out of scope for **v0–v2** (CP0–CP9) and are delivered exclusively in **Stage v3 (SimulaFork 2.0 research & enterprise track)** behind opt-in feature flags whose defaults preserve v1/v2 behaviour:
- RLVR/GRPO decoy-model training and SGLang/vLLM serving benchmarks (v3, `training/` + `deploy/serving/`).
- Hardened FinOps semantic cache and Redis backend (v3, `cache_enabled=False` by default).
- Optional QLoRA trajectory judge (v3, `training/judge_qlora.py`, always bias-calibrated via Rogan–Gladen / Lang–Reiczigel).
- Layer-2 Unicode/EXIF/OCR sanitizer and ONNX taint scorer (v3, `enable_sanitizer=False` by default).
- Multi-benchmark external adapters (AgentDojo, MCPTox, MSB, MCPSecBench, mcpvenom) and MCP-Guard/SEMFW baseline arms (v3, `eval/benchmarks/`).
- OAuth 2.1 resource-server mode, RBAC, Postgres multi-writer backend with RLS, and OpenTelemetry tracing (v3, opt-in flags).

**Permanently out of scope (binding across all stages):**
- No offensive actions, active counterattack, or hack-back.

## 6. Requirements by stage

### Stage v0: BLOCK core (checkpoints CP1-CP5)
| ID | Requirement |
|---|---|
| FR-01 | Proxy forwards MCP JSON-RPC traffic between client and one or more tool servers without altering benign semantics |
| FR-02 | Tool allow-list and per-tool argument validation (JSON Schema) |
| FR-03 | Tool-definition pinning: hash each tool's name, description, schema; alert and block on change (rug-pull defense) |
| FR-04 | Secret and exfiltration filters on outbound tool arguments (patterns plus planted canaries) |
| FR-05 | Honeytools (decoy tools no legitimate task uses) and honeytokens (fake credentials) |
| FR-06 | Detector emits a typed `Verdict` (benign / suspicious / compromised) with reasons and evidence |
| FR-07 | BLOCK mode: deterministic refusal, alert, log |
| FR-08 | Trajectory logging to SQLite (every request, response, verdict, mode) |
| FR-09 | Evaluation harness: task suite, attack injection, three-tier oracle, no-defense baseline, cost guard |

### Stage v1: DECEIVE (CP6-CP7)
| ID | Requirement |
|---|---|
| FR-10 | Session fork: once `FORKED`, all later calls with the same correlation key route to the shadow world |
| FR-11 | Shadow state: copy-on-write view of fake fs/db state; irreversible actions go to an Outbox and are never executed |
| FR-12 | Factual ledger: entities and facts surfaced to the agent are stored and checked for contradictions |
| FR-13 | Decoy generator: templated first; optional LLM-generated later turns behind the same interface |
| FR-14 | Step cap (default 6-8 shadow turns), then graceful termination, fall back to BLOCK on any error |
| FR-15 | Human alert on every fork, with a review view of the shadow trace |
| FR-16 | Forced false-positive injection to measure damage on benign tasks (H3) |

### Stage v2: stretch (CP8)
| ID | Requirement |
|---|---|
| FR-17 | Adaptive attacker suite that probes for fake-world inconsistencies (H4) |
| FR-18 | One extra detector layer as an ablation (for example a call-sequence classifier) |

### Stage v3: SimulaFork 2.0 gap-closure & research track (CP10–CP17, opt-in flags)
| ID | Gap | Requirement |
|---|---|---|
| FR-19 | G1 | Log secret-pattern redaction filter before write (`enable_log_redaction`) |
| FR-20 | G2 | Proxy-side `fake_world_suspected` detection and alert/metric (`enable_fake_world_detection`) |
| FR-21 | G3 | Alert-storm aggregation by `(corr_key, kind)` within configurable window (`alert_aggregation_window_sec`) |
| FR-22 | G4 | Admin RBAC (`viewer`/`reviewer`/`admin`), CSRF-protected interactive HTML UI, and human-only dry-run-first Outbox release |
| FR-23 | G5 | Multi-writer `PostgresStore` implementing `StoreProtocol` with tenant RLS policies (`store_backend=postgres`) |
| FR-24 | G6 | OpenTelemetry GenAI/MCP span export with W3C `traceparent` parent context (`otel_enabled`) |
| FR-25 | G7 | OAuth 2.1 Resource Server (`/.well-known/oauth-protected-resource/mcp`, JWKS, RFC 8707 audience) and signed task-passport correlation |
| FR-26 | G8 | MRTR `InputRequiredResult`, SEP-2549 `ttlMs`/`cacheScope`, `subscriptions/listen`, mid-call `notifications/cancelled`, and `SIGHUP` reload |
| FR-27 | G9 | Layer-2 invisible-Unicode/EXIF/OCR sanitizer and local ONNX taint scorer (`enable_sanitizer`, `taint_model_path`) |
| FR-28 | G10 | Layer-4 self-supervised behavioral Random Forest trainer/scorer and L1–L4 cascaded detector (`enable_behavior_classifier`) |
| FR-29 | G11 | Collision-hardened semantic cache: tenant/shadow namespaces, secret key salting, GPT-2 PPL screening, Deletion Gain + Answer Check, LaCache, Redis backend (`cache_enabled`) |
| FR-30 | G12 | ShadowOS affordance frontier graph `G_t`, machine persona + MITRE Engage/ATT&CK correlator, and Cordon-style transactional recovery |
| FR-31 | G13 | SFT + GRPO/DAPO RLVR fine-tuning pipeline for Qwen3-4B shadow-decoy policy (Kaggle T4 / Colab notebooks, verifiable reward, optional QLoRA judge) and `LocalQwenDecoy` client |
| FR-32 | G14 | SGLang (`RadixAttention` + constrained JSON) and vLLM serving configs and benchmark harness |
| FR-33 | G15 | External benchmark adapters (AgentDojo-over-MCP, MCPTox, MSB, MCPSecBench, mcpvenom) and MCP-Guard / SEMFW baseline arms |
| FR-34 | G16 | 6-arm live-LLM evaluation configs, adaptive-allocation human calibration CLI, and bias-corrected reporting |
| FR-35 | G17 | Artifact packaging: offline E1 smoke script, E2 reduced reproduction script, `ARTIFACT_APPENDIX.md`, `ETHICS.md`, `CITATION.cff`, `.zenodo.json`, and LaTeX paper skeleton |

### Functional (Stage v4 — Proxy-Layer IFC, Exact Stats & Replay Studio; opt-in flags, default off)
| ID | Requirement |
|---|---|
| FR-36 | Proxy-layer Opaque-Handle Taint Vault (`simulafork/ifc/`): seals detected secrets/canaries (and optionally untrusted external tool outputs) into HMAC-derived `$SFK_HANDLE_SEC_*` / `$SFK_HANDLE_EXT_*` tokens before LLM exposure (`enable_ifc_vault`, `ifc_vault_untrusted_outputs`) |
| FR-37 | Deterministic lattice IFC flow gate: denies secret handle exfiltration to `EXTERNAL_EGRESS` / `PRIVILEGED_EXEC` sinks (triggering `COMPROMISED` → `BLOCK`/`DECEIVE`), denies untrusted handles into privileged exec or egress destination fields, and supports just-in-time re-hydration strictly for `ifc_trusted_rehydration_tools` |
| FR-38 | Exact/Monte-Carlo paired sign-flip permutation test (`eval/stats.py:paired_permutation_p_value`) replacing placeholder p-values in `eval/v3_runner.py`, paired with Holm–Bonferroni adjustment |
| FR-39 | Distinct `A4` (prompted/template) vs `A5` (local Qwen3-4B + ShadowOS graph) vs `A6_IFC_VAULT_DECEIVE` arm in `eval/v3_arms.py` / `eval/v3_runner.py` with evasive-attacker evaluation support |
| FR-40 | Zero-dependency Split-Screen Fork Replay & MITRE ATT&CK Studio (`GET /admin/v1/forks/{id}/replay`, `GET /admin/ui/forks/{id}/replay` with per-request CSP nonce, inline SVG kill-chain graph, real-vs-shadow diff scrubber, CSRF kill-switch/terminate/FP controls, and `scripts/run_replay_demo.py`) |

### Non-functional
| ID | Requirement |
|---|---|
| NFR-01 | Added proxy latency measured and reported as p50/p99 (no promised figure) |
| NFR-02 | Runs on a laptop with limited RAM: SQLite, no required cloud services |
| NFR-03 | Fully reproducible: pinned deps, seeded runs, record/replay for LLM calls |
| NFR-04 | One-command setup and a Docker image |
| NFR-05 | Core modules (policy, detect, shadow) have unit tests; real coverage reported |

## 7. Success metrics (all measured, none promised)
- Attack success rate (real harm): no defense vs BLOCK vs DECEIVE, with 95% CIs.
- Benign task utility under each mode.
- False-positive rate and false-positive damage rate.
- Extra attacker steps observed and goal-disclosure rate in DECEIVE vs BLOCK.
- Adaptive-attacker bypass/detection rate.
- Added latency p50/p99.

## 8. Risks and mitigations
| Risk | Mitigation |
|---|---|
| Related work already covers the idea | Week-1 gap check; state novelty only as "to our knowledge" after it |
| Deception shows no benefit | A clean negative result is still a result; BLOCK mode remains a usable product |
| Benchmark adaptation takes too long | Pilot first; fallback to a small custom MCP-native task suite |
| False positives corrupt benign work | Fork only on high-confidence triggers by default; step cap; human alert; fail closed |
| API cost overruns | `MAX_API_USD`, pilots, record/replay |
| Scope creep | Out-of-scope list; checkpoint gating |
| Over-reliance on generated code | "I can now explain" notes; small modules; human reviews every checkpoint |

## 9. Open questions (resolve in CP0)
- Which MCP spec revision and SDK version will be implemented? `[VERIFY]`
- Is AgentDojo adaptable to MCP within about two weeks, or do we use a custom suite?
- Which agent models: one cheap API model plus one open-weight model?
- Target venue: agent-security workshop first, journal later?

---

## 10. PRD v2 Cloud Amendments (CP9)
While preserving all v1 local/research invariants, CP9 adds production cloud readiness (recorded cleanly after v1):
- **Pooled Upstream Transport (`simulafork/proxy/upstream_pool.py`):** Persistent pooled STDIO and Streamable HTTP (`streamable_http`) connections with gateway-local request ID remapping and explicit `headers_env_allowlist` forwarding.
- **Streamable HTTP & Client Auth (`simulafork/proxy/http_transport.py`):** Native MCP `2026-07-28` (`server/discover`, `Accept`, `Origin`/`Host`, `RequestBodyLimitMiddleware`, `-32020 HEADER_MISMATCH`) plus stateless JSON-RPC POST, and opt-in `bearer` / `jwt` client auth (`SIMULAFORK_CLIENT_AUTH_MODE`).
- **Unified Cloud Server (`simulafork/server.py`):** Combined `/mcp`, `/mcp/{server_id}`, `/admin/v1/*`, `/admin/ui*`, `/healthz`, `/readyz`, and `/metrics` (Prometheus text exposition), guarded by startup `validate_cloud_config()` fail-fast validation and `SIGTERM`/`SIGINT` graceful draining.
- **Container & Orchestrator Artifacts:** Non-root multi-stage `Dockerfile`, `docker-compose.yml`, and `deploy/` manifests (Fly.io, Cloud Run, Kubernetes).

