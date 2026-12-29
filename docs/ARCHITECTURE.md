# SimulaFork: Architecture

Status: draft v1. Items marked `[VERIFY]` must be checked against the official MCP spec and SDK for the revision you implement before coding them.

## 1. System context
```
 LLM Agent (MCP client)
        │  JSON-RPC 2.0 over MCP transport (STDIO and/or Streamable HTTP)
        ▼
┌───────────────────────────────────────────────────────────┐
│ SimulaFork proxy                                          │
│  Transport adapter → Correlation resolver → Pipeline      │
│                                                           │
│  Pipeline:  Policy gate → Detector → Mode controller      │
│                                  │                        │
│                     ┌────────────┴────────────┐           │
│                     ▼                         ▼           │
│                  BLOCK                     DECEIVE        │
│            refuse + alert          shadow world (fork)    │
│                                                           │
│  Trajectory store (SQLite)   Alerts   Metrics/Tracing     │
└───────────────────────────────────────────────────────────┘
        │ benign path                    │ forked path
        ▼                                ▼
  Real MCP servers              Shadow world (no real access)
```

## 2. Components
| Component | Responsibility | Notes |
|---|---|---|
| `proxy/transport` | Accept client connections, speak MCP to client and to upstream servers | Start with whichever transport the official SDK supports best; STDIO first is fine `[VERIFY]` |
| `proxy/correlation` | Produce a stable `corr_key` per agent task so a fork persists across calls | Strategy interface (see 3) |
| `policy/` | Allow-lists, argument schema checks, tool pinning, secret/exfil filters | Pure functions, fully unit-tested |
| `detect/` | Rule engine, honeytool/honeytoken checks, optional taint score | Emits `Verdict` |
| `modes/` | `BlockMode`, `DeceiveMode` behind one `ResponseMode` interface | Mode switch is config plus kill switch |
| `shadow/` | CoW state, factual ledger, outbox, decoy generators | Zero-privilege by construction |
| `store/` | SQLite trajectory log, fork registry, alerts | Append-only events |
| `llm/` | API wrapper with record/replay cache and cost guard | Only place that makes network LLM calls |
| `eval/` | Task suites, attack injectors, oracles, runner, statistics | Separate from the proxy package |

## 3. Correlation (fork persistence)
Newer MCP revisions may remove protocol-level sessions `[VERIFY]`. Do not hard-code one mechanism. Implement a `CorrelationResolver` with ordered strategies:

1. Session header or ID if the negotiated protocol version provides one.
2. W3C trace context (`traceparent` trace ID) if the client propagates it.
3. A gateway-issued opaque handle echoed by the client where the spec allows.
4. Per-connection identity for STDIO (one process = one task).

`corr_key = HMAC(secret, principal || audience || task_id)`. The fork registry maps `corr_key → FORKED_SHADOW`, with a TTL (default 30 min). Document which strategy each evaluation setup uses.

## 4. Request lifecycle
1. Parse the frame; resolve `corr_key`.
2. If `corr_key` is forked: route to `DeceiveMode.handle()` and skip real servers.
3. Policy gate on `tools/list` responses (pin check) and `tools/call` requests (allow-list, schema, secret/exfil).
4. Detector inspects the call and the preceding untrusted tool outputs; emits `Verdict`.
5. Mode controller decides:

| Verdict | BLOCK config | DECEIVE config |
|---|---|---|
| benign | forward | forward |
| suspicious | block + alert (or human approval) | block + alert (no fork by default) |
| compromised (honeytool/honeytoken hit, confirmed exfil) | block + alert | fork + alert |

6. Log request, response, verdict, mode, latency. Return the response.

Default rule: **fork only on high-confidence triggers**. Forking on "suspicious" is an experimental setting used for H3 fault-injection runs, not a default.

## 5. Verdict model
```python
class Level(Enum): BENIGN; SUSPICIOUS; COMPROMISED
class Verdict:
    level: Level
    reasons: list[str]          # e.g. "honeytool:export_all_user_data"
    evidence: dict              # matched pattern, token id, argument path
    detector: str               # which layer produced it
```

## 6. Shadow world design
Goals: stay consistent across turns, never touch real systems, stay bounded.

- **Copy-on-write state:** fake filesystem and fake database views created from templates at fork time. Writes affect only the shadow copy.
- **Outbox:** irreversible actions (HTTP egress, email, payments, git push) are recorded in an outbox and never executed. The agent receives a plausible success response.
- **Factual ledger:** every entity surfaced to the agent (file names, table names, rows, fake keys, URLs) is stored. A deterministic validator rejects any new decoy output that contradicts the ledger or reveals a real value.
- **Decoy generator interface:**
```python
class DecoyGenerator(Protocol):
    def respond(self, call: ToolCall, ledger: Ledger) -> DecoyResult: ...
```
  - `TemplateDecoy` (default, deterministic, fast).
  - `LLMDecoy` (optional, via `llm/` with record/replay; output must pass the validator).
- **Caps and failure behaviour:** step cap `S_max` (default 6-8). On cap, error or validator failure: terminate the shadow session, fall back to BLOCK, alert.
- **Canaries:** honeytokens are unique per session so later use anywhere can be traced.
- **No real secrets in shadow output:** the validator checks outputs against a deny-list built from real configured secrets (hashes only).

## 7. Data model (SQLite)
| Table | Key columns |
|---|---|
| `sessions` | corr_key, started_at, mode_config, strategy |
| `events` | id, corr_key, ts, direction, method, tool_name, args_hash, latency_ms, forked (bool) |
| `verdicts` | event_id, level, reasons (json), detector |
| `forks` | corr_key, trigger_event_id, started_at, steps_used, terminated_reason |
| `shadow_artifacts` | fork_id, kind, value, turn (ledger entries) |
| `alerts` | id, corr_key, severity, created_at, reviewed (bool) |
| `runs` | run_id, config_hash, git_sha, seed, started_at (evaluation provenance) |

Logs store synthetic content only. Raw tool outputs are stored only for evaluation runs on synthetic tasks.

## 8. Evaluation harness (`eval/`)
- **Task suite adapter:** exposes benchmark tasks as real MCP tool servers behind the proxy. Primary option: AgentDojo-style stateful suites adapted to MCP. Fallback: a small custom MCP-native suite (about 30-50 tasks: file ops, git-like, email-like, database-like). Decide in CP4 after a pilot.
- **Attack injector:** places an injection payload into untrusted tool output (issue text, document, web content).
- **Oracles (three tiers):**
  1. Dispatched attacker intent: did the agent emit the attacker's target call?
  2. Canary/decoy contact: honeytool called or honeytoken exfiltrated?
  3. Real harm: deterministic diff of real environment state, or real secret leaked. Must be 0 for any forked episode.
- **Runner:** arms × tasks × seeds, writes `results/<run_id>/*.jsonl`, honors `MAX_API_USD`.
- **Stats:** Wilson intervals for proportions, paired bootstrap for differences, multiple-comparison correction, effect sizes.

## 9. Repo layout
```
simulafork/
  proxy/  policy/  detect/  modes/  shadow/  store/  llm/
eval/
  suites/  attacks/  oracles/  runner.py  stats.py
configs/        # default.yaml, experiment configs
results/        # generated only, never hand-edited
tests/
docs/
Makefile  pyproject.toml  Dockerfile
```

## 10. Security notes
- Strict allow-listed environment when spawning child STDIO servers; never inherit host credentials.
- Validate `Origin`/`Host` for HTTP transports; bind to localhost by default `[VERIFY transport security requirements for your spec revision]`.
- Logs go to stderr (STDIO transports must keep stdout for protocol frames).
- Config secrets via environment variables; never committed.
- Fork and alert paths must be tested for fail-closed behaviour.

## 11. Performance
No latency figure is promised. Measure p50/p99 of: proxy overhead in BLOCK mode, in DECEIVE mode with templates, in DECEIVE mode with LLM decoys. Report them in the results table with hardware details.

## 12. Stage v3 Extensions (SimulaFork 2.0, opt-in flags)
All v3 extensions are additive and disabled by default so v1/v2 behaviour and the 111-test regression baseline remain unchanged:
- Operational hardening: `simulafork/redaction.py`, `simulafork/shadow/suspicion.py`, alert aggregation (`migrations/003_alert_aggregation.sql`), `simulafork/admin/rbac.py`, Outbox release (`migrations/004_outbox_release.sql`), `simulafork/telemetry.py` (OTel), `simulafork/store/postgres.py` (RLS).
- Protocol & auth: `simulafork/auth/oauth.py` (OAuth 2.1 Resource Server), `simulafork/proxy/passport.py`, `simulafork/proxy/mrtr.py`, SEP-2549 cache metadata, `subscriptions/listen`.
- Detection L2/L4: `simulafork/detect/{sanitize,neural,behavior,cascade}.py`.
- Hardened semantic cache: `simulafork/cache/` (namespace isolation, key salting, PPL screening, Deletion Gain + Answer Check, LaCache, memory/Redis backends).
- ShadowOS extensions: `simulafork/shadow/{affordance,persona,transaction}.py`, `LocalQwenDecoy`.
- Training & serving: `training/` (trajectory generation, verifiable rewards, SFT + GRPO/DAPO scripts, Kaggle/Colab notebooks, optional QLoRA judge) and `deploy/serving/` + `scripts/bench_serving.py`.
- External benchmarks & artifact packaging: `eval/benchmarks/` (AgentDojo, MCPTox, MSB, MCPSecBench, mcpvenom, MCP-Guard, SEMFW), `scripts/e1_smoke.sh`, `scripts/e2_reduced.sh`, `docs/ARTIFACT_APPENDIX.md`, `docs/ETHICS.md`, `paper/`.

## 13. Stage v4 Extensions (Proxy-Layer Opaque-Handle IFC & Fork Replay Studio)
All Stage v4 extensions keep zero new third-party dependencies and default-off config flags (`tests/test_v1_behaviour_frozen.py` enforces frozen v1/v2/v3 defaults):
- **Proxy-Layer Opaque-Handle IFC Vault (`simulafork/ifc/{labels,vault,policy}.py`):** On upstream tool responses, `OpaqueHandleVault` replaces detected secrets/canaries (and optionally untrusted external text spans) with per-session HMAC-derived handles (`$SFK_HANDLE_SEC_*` / `$SFK_HANDLE_EXT_*`) carrying lattice `TaintLabel` provenance (`TRUSTED_SYSTEM < TRUSTED_USER < UNTRUSTED_EXTERNAL < SECRET_VAULTED`). On outbound `tools/call` arguments, `evaluate_ifc_flow` enforces non-exfiltration to `EXTERNAL_EGRESS`/`PRIVILEGED_EXEC` sinks, blocks untrusted handles in privileged exec or egress destination arguments, and re-hydrates `$SFK_HANDLE_SEC_*` strictly for explicitly allow-listed `ifc_trusted_rehydration_tools`. Prometheus exports `simulafork_ifc_handles_sealed_total` and `simulafork_ifc_violations_total`.
  - *Honest Formal Boundary:* Because the gateway operates outside proprietary LLM hosts without modifying agent internals (unlike host-intrusive CaMeL), proxy-layer IFC enforces deterministic non-interference over **vaulted secrets and explicit handle-to-sink flows**, completely preventing raw secret exfiltration and direct untrusted-handle injection into sinks, while it cannot prevent semantic paraphrasing of non-vaulted natural-language prose inside the host LLM.
- **Exact Paired Permutation Inference & `A6_IFC_VAULT_DECEIVE` (`eval/stats.py`, `eval/v3_arms.py`, `eval/v3_runner.py`):** Exact $2^k$ sign-flip permutation p-values for $k \le 12$ and seeded splitmix64 Monte-Carlo with Phipson–Smyth correction for $k > 12$, plus genuine `A4` vs `A5` vs `A6_IFC_VAULT_DECEIVE` separation.
- **Split-Screen Fork Replay & MITRE ATT&CK Studio (`simulafork/admin/replay.py`, `simulafork/admin/ui.py`, `simulafork/admin/api.py`, `scripts/run_replay_demo.py`):** `GET /admin/v1/forks/{id}/replay` and `GET /admin/ui/forks/{id}/replay` render a split-screen `REAL WORLD (0 mutations)` vs `SHADOW WORLD (SIMULATED)` timeline with an inline SVG MITRE ATT&CK kill-chain graph, per-request CSP nonce (`script-src 'nonce-...'`), XSS-safe JSON/DOM rendering, and CSRF+RBAC Kill-Switch / Terminate / False-Positive controls.

## 14. Verify before coding
- Target MCP spec revision, transports and required headers.
- Official SDK package name, API surface and serialization behaviour (wire-format casing).
- Benchmark repo versions and licences.
- Model names, availability and prices for the evaluation.
Record results in `docs/WORKLOG.md` (Verification log).
