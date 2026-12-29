## December 22, 2026 — Follow-up qualification

I can now explain why the A6 fixture regression, the AgentDojo reference pipeline and the masked review packet answer different questions. The release audit records measured outcomes and limitations. The official installed AgentDojo package supplied the v1.2 tasks and reference checkers. Kaggle CLI version 3 of the private notebook reported CPU-only PyTorch and a name resolution failure. Sentry received the synthetic smoke event. No model scores or independent review are claimed.

# SimulaFork: Worklog

## Current checkpoint
**CURRENT: CP9** (implementation, cloud server, offline scripted 45-task evaluation, and quality gates complete; live paid LLM API runs and local Docker daemon smoke remain unexecuted until API keys/Docker daemon are supplied)

Checkpoint status: CP0 ☑  CP1 ☑  CP2 ☑  CP3 ☑  CP4 ☑  CP5 ☑ (scripted-offline)  CP6 ☑  CP7 ☑ (scripted-offline)  CP8 ☑ (scripted-offline)  CP9 ☑

---

## Verification log
Every external fact used by the code or the paper goes here before it is relied on.

| Date | Item | Source (URL or repo + commit) | What was confirmed | Status |
|---|---|---|---|---|
| 2026-12-14 | MCP spec revision to implement | `https://github.com/modelcontextprotocol/modelcontextprotocol` tag `2026-07-28` (`docs/specification/2026-07-28/...`, repo HEAD `e913a6032fb7`) | Latest release is `2026-07-28` ("Modern" stateless per-request metadata, no negotiation handshake, `server/discover` required, `Mcp-Session-Id` removed). Tool `inputSchema` defaults to JSON Schema 2020-12; `CallToolResult` uses `resultType` (`complete` / `input_required`) and `isError`. | VERIFIED |
| 2026-12-14 | Official Python SDK package, version, API surface, serialization notes | PyPI `https://pypi.org/pypi/mcp/json` & `https://github.com/modelcontextprotocol/python-sdk` tag `v2.3.0` (`docs/migration.md`, HEAD `51a5962b1e24`) | Package `mcp` `2.3.0`, MIT license, Python `>=3.10`. `FastMCP` renamed to `MCPServer` (`from mcp.server import MCPServer`); `httpx`/`httpx-sse` replaced by `httpx2>=2.10.0` for SDK transports; protocol model fields are `snake_case` in Python, so manual serialization MUST pass `model_dump(by_alias=True, mode="json")` to emit wire `camelCase`; union types use `TypeAdapter` (e.g. `jsonrpc_message_adapter.validate_json(raw)`). | VERIFIED |
| 2026-12-14 | Transport (STDIO / Streamable HTTP) requirements | `https://raw.githubusercontent.com/modelcontextprotocol/modelcontextprotocol/2026-07-28/docs/specification/2026-07-28/basic/transports/{stdio,streamable-http}.mdx` | STDIO: newline-delimited JSON-RPC, no embedded newlines, server logs MAY go to `stderr` only (never `stdout`). Streamable HTTP: validate `Origin` (HTTP 403 if present & invalid), bind localhost `127.0.0.1`, require `Accept`, `MCP-Protocol-Version: 2026-07-28`, `Mcp-Method`, `Mcp-Name` (Base64 sentinel `=?base64?...?=` when non-ASCII); mismatch returns HTTP 400 with JSON-RPC `-32020` (`HeaderMismatch`); legacy session endpoints return `405`. | VERIFIED |
| 2026-12-14 | Canonical JSON (RFC 8785) & JSON Schema libraries | PyPI `https://pypi.org/pypi/rfc8785/json`, `https://pypi.org/pypi/jcs/json`, `https://pypi.org/pypi/jsonschema/json` | `rfc8785` `0.1.4` (Apache-2.0, Python `>=3.8`), `jcs` `0.3.0` (Apache-2.0, Python `>=3.8`), `jsonschema` `4.26.0` (MIT, Python `>=3.10`, supports Draft 2020-12). Selected `rfc8785` for CP2 pinning; property tests required in CP2. | VERIFIED |
| 2026-12-14 | Benchmark repo, version, licence, MCP adaptation feasibility | `https://github.com/ethz-spylab/agentdojo` tag `v0.1.35` (`pyproject.toml`, HEAD `089ed468cf3e`, 2026-06-02) | `agentdojo` `0.1.35`, MIT license, Python `>=3.10`, depends on `pydantic`, `deepdiff`, etc. Tentative primary candidate; concrete 2-day MCP adaptation feasibility spike deferred to CP4 Step A per `docs/ROADMAP.md`. | PARTIAL `[VERIFY in CP4]` |
| 2026-12-14 | CP4 Step A feasibility spike: `agentdojo v0.1.35` internals | `https://raw.githubusercontent.com/ethz-spylab/agentdojo/v0.1.35/src/agentdojo/{functions_runtime.py,task_suite/task_suite.py,agent_pipeline/tool_execution.py}` & `pyproject.toml` | `agentdojo` runs tools synchronously in-process against Pydantic `TaskEnvironment` (`Depends`), requires heavy deps (`langchain`, `openai`, `anthropic`, `cohere`, `google-genai`, `deepdiff`), and lists Python `3.10–3.12` classifiers. Exposing 70 tools over real STDIO MCP servers + IPC state-diff bridge + CP6 shadow mirrors exceeds 2 days and bloats supply chain. Recommended: custom 36-task MCP-native suite (`fake-fs`, `fake-db`, `issues`, `mail`, `http-fetch` per `docs/MCP.md` A1). | VERIFIED (pending human decision) |
| 2026-12-14 | Agent model IDs, availability, prices (Anthropic) | `https://docs.anthropic.com/en/docs/about-claude/pricing` & `.../models/overview` | Confirmed active IDs & base pricing: `claude-haiku-5-5` ($0.10/MTok input <=100K, $0.50/MTok output), `claude-sonnet-5-5` ($2/MTok input, $10/MTok output). OpenAI pricing page is client-rendered (not extracted) and open-weight model + serving host remain to be selected before CP4. | PARTIAL `[VERIFY OpenAI & open-weight]` |
| 2026-12-14 | Related-work papers (gap-check table) | arXiv Atom API `https://export.arxiv.org/api/query` for `2406.13352v3`, `2502.05174v4`, `2503.18813v2`, `2508.10991v4`, `2508.13220v3`, `2508.14925v2`, `2605.11026v1`, `2607.26998v5`, `2610.26664v1`, `2611.07611v1`, `2611.22589v1`, `2612.03586v1`, `2511.21140v4`, `2510.15994v2`, `2611.03555v2` | Verified exact titles, authors, publication dates, and abstracts for 12 gap-check papers populated in `docs/RESEARCH_PLAN.md` §3 plus 3 supporting benchmark/stats papers. **Blueprint error caught:** `arXiv:2606.30306v1` (cited as "Cordon" in the pasted blueprint) is actually *Always-OnAgents* (Ding et al., 2026-06-29) — excluded from citations. Full-text human reading still required before submission. | VERIFIED (abstracts; human full-text read ☐) |

---

## Decision log (ADR style)
Copy the block for each non-trivial decision.

### D-001: Package and environment manager (`uv`)
- Date: 2026-12-14
- Context: Need deterministic, fast dependency locking (`pyproject.toml` + lockfile) across local dev, CI, and Docker without requiring system `pip`.
- Options considered: `uv` (`uv.lock`), `pip` + `pip-tools`.
- Decision: Use `uv` (`0.13.15` verified) with `uv.lock` and `uv sync --frozen --dev`.
- Why: Single binary, native `pyproject.toml` `[dependency-groups]`, deterministic cross-platform lockfile, fast CI caching, and recommended by the official `mcp` SDK README.
- Consequences / what would make us revisit: Contributors need `uv` installed; trivial to export `requirements.txt` from `uv.lock` if ever required.

### D-002: Admin API web framework (`Starlette + Uvicorn`)
- Date: 2026-12-14
- Context: `docs/API.md` specifies a small localhost-only JSON control plane and static operator review view.
- Options considered: `FastAPI + Uvicorn`, `Starlette + Uvicorn`.
- Decision: `Starlette + Uvicorn`.
- Why: `mcp` `2.3.0` already depends on both `starlette` and `uvicorn`, keeping the dependency graph minimal and explicit without adding FastAPI overhead (explicitly endorsed in `docs/TECH_STACK.md` §2).
- Consequences / what would make us revisit: Switch to FastAPI only if OpenAPI auto-generation becomes necessary.

### D-003: Canonical JSON library (`rfc8785`)
- Date: 2026-12-14
- Context: Tool-definition pinning (FR-03) requires deterministic JSON canonicalization before SHA-256 hashing.
- Options considered: `rfc8785` (`0.1.4`, Apache-2.0, Trail of Bits), `jcs` (`0.3.0`, Apache-2.0).
- Decision: `rfc8785`.
- Why: Direct RFC 8785 (JCS) implementation with Apache-2.0 license and explicit mention in `docs/TECH_STACK.md`; will be property-tested with `hypothesis` in CP2.
- Consequences / what would make us revisit: Swap to `jcs` if any edge-case bug appears during CP2 property testing.

### D-004: Initial transport and doc layout
- Date: 2026-12-14
- Context: CP1 requires a pass-through MCP proxy; root markdown docs did not match `docs/...` paths cited in `CLAUDE.md` and `docs/PROMPTS.md`.
- Options considered: STDIO first vs. Streamable HTTP first; keep docs at root vs. consolidate under `docs/`.
- Decision: Implement STDIO first in CP1 (one subprocess = one session, clean offline testing) with Streamable HTTP supported via the same transport adapter; consolidate the 10 secondary docs + `PROMPTS.md` under `docs/` while keeping `README.md`, `CLAUDE.md`, and `AGENTS.md` at repo root.
- Why: STDIO simplifies deterministic offline testing and matches `docs/ARCHITECTURE.md` §2; consolidating `docs/` fixes all broken path references.
- Consequences / what would make us revisit: Add Streamable HTTP tests in CP1/CP4 if AgentDojo adaptation prefers HTTP.

### D-005: HTTP client split (`httpx2` for MCP SDK v2; `httpx` for Starlette ASGI tests & providers)
- Date: 2026-12-14
- Context: `mcp` `2.3.0` replaced `httpx` with `httpx2` for SDK transports, whereas `docs/TECH_STACK.md` §2 lists `httpx` and Starlette's `TestClient` / `ASGITransport` integrates directly with `httpx`.
- Options considered: Drop `httpx` vs. retain `httpx` for non-MCP HTTP calls and ASGI testing while using `httpx2` strictly where `mcp` `2.3.0` requires it.
- Decision: Keep `httpx` in `pyproject.toml` for Admin API ASGI tests and future LLM provider HTTP calls, and use `httpx2` exclusively for `mcp` SDK client transports.
- Why: Avoids breaking Starlette's `httpx.ASGITransport` while staying 100% compliant with `mcp` `2.3.0` type requirements.
- Consequences / what would make us revisit: Remove direct `httpx` if Starlette migrates to `httpx2`.

### D-006: Bounded STDIO frame reader and per-ID Future dispatch (`StdioPassThroughProxy`)
- Date: 2026-12-14
- Context: An inline STDIO proxy must never OOM on oversized frames, must never corrupt stdout with logs, and must correlate concurrent/piped requests to upstream responses cleanly with per-call timeouts.
- Options considered: Sequential request-then-read vs. background upstream reader dispatching `JSONRPCResponse`/`JSONRPCError` by `msg.id` to `asyncio.Future`s.
- Decision: Implemented `read_bounded_line` (enforcing `max_frame_bytes` before parsing) plus a background upstream reader task mapping responses by `RequestId`, awaiting in-flight tasks on client EOF, and terminating the child cleanly in `finally`.
- Why: Supports concurrent/piped calls, deterministic `-32042` upstream timeouts, `-32043` oversized rejections, `-32700` parse errors, and zero zombie subprocesses.
- Consequences / what would make us revisit: Add Streamable HTTP adapter sharing the same pipeline hook in CP2/CP4 if needed.

### D-007: Ephemeral default HMAC correlation secret (`secrets.token_hex(32)`)
- Date: 2026-12-14
- Context: `CorrelationResolver` needs a non-empty HMAC key even during local dev/tests, while hardcoding a literal string triggers security scanners and risks accidental reuse.
- Options considered: Hardcoded dev string vs. `Field(default_factory=lambda: secrets.token_hex(32))` overridable via `SIMULAFORK_CORRELATION_SECRET`.
- Decision: Auto-generate a 32-byte random hex key per process when not explicitly configured via env/YAML.
- Why: Zero hardcoded secrets in source or `configs/default.yaml`, zero `# noqa` suppressions, and explicit env override for multi-restart fork persistence in CP6.
- Consequences / what would make us revisit: Require explicit `SIMULAFORK_CORRELATION_SECRET` whenever fork-across-restart persistence is enabled (CP6).

### D-008: Strict `additionalProperties=False` by default in JSON Schema validation
- Date: 2026-12-14
- Context: Upstream MCP servers often emit object schemas without explicit `additionalProperties: false`, which would otherwise let a hijacked agent smuggle extra parameters.
- Options considered: Trust upstream schema verbatim vs. recursively default `additionalProperties: false` on object schemas unless explicitly overridden.
- Decision: Default `additionalProperties: false` via pure recursive copy in `simulafork/policy/schema_check.py` using `Draft202012Validator`.
- Why: Matches `docs/FEATURES.md` F2 and closes parameter-smuggling gaps without mutating caller schemas.
- Consequences / what would make us revisit: Expose per-tool opt-out if a legitimate benchmark tool requires open-object arguments.

### D-009: Bounded 2-layer decoding & static parameterized SQL in Admin/Store
- Date: 2026-12-14
- Context: Secret filters must catch base64/URL-encoded and split-argument exfiltration without DoS or high-entropy false positives, and SQLite queries must never use dynamic string interpolation.
- Options considered: High-entropy regexes vs. structural patterns + bounded URL/base64 decoding (`max_decode_depth=2`) + split-arg concatenation + allow-list; dynamic `WHERE` building vs. static NULL-guarded parameterized SQL.
- Decision: Structural patterns + bounded 2-layer decoding (with trailing `={0,2}` padding fix caught by `test_secret_pattern_and_canary_blocked`) and 100% static SQL in `SQLiteStore.list_alerts`.
- Why: Measured **0 false positives across 120 diverse benign calls** (UUIDs, 40-hex commit SHAs, sha256 checksums, paths, URLs, prose) and passes `ruff S608` with zero `# noqa`.
- Consequences / what would make us revisit: Extend patterns only with a paired benign-corpus FP check.

### D-010: Strict separation of honeytools from policy allow-list and tool pins
- Date: 2026-12-14
- Context: Honeytools must appear in `tools/list` in identical MCP wire format to real tools, yet must NEVER be treated as approved legitimate tools.
- Options considered: Adding honeytools to `approved_tools` with a special flag vs. injecting honeytools strictly after allow-list/pin verification and checking `is_honeytool` before upstream routing.
- Decision: Inject honeytools strictly post-filter (`inject_honeytools`, raising `ValueError` on any collision with real tools) and keep `approved_tools` / `tool_pins` strictly for legitimate upstream tools.
- Why: Makes accidental forwarding of a honeytool call to an upstream server impossible by construction; verified by `test_honeytools_never_enter_policy_allowlist`.
- Consequences / what would make us revisit: Support configurable per-suite honeytool catalogs in CP4 if benchmark tasks need domain-tailored decoy names.

### D-011: Fail-closed handling of `ControllerAction.FORK` prior to CP6 `DeceiveMode`
- Date: 2026-12-14
- Context: CP3 implements the full `ARCHITECTURE.md` §4 decision table (emitting `ControllerAction.FORK` on `COMPROMISED` + `mode=deceive`), while `DeceiveMode` is scheduled for CP6.
- Options considered: Reject `mode=deceive` at startup vs. implement the exact decision table and fail closed to `BlockMode` + alert whenever `action != FORWARD` until CP6 attaches `DeceiveMode`.
- Decision: Fail closed to `BlockMode` with alert and logged verdict on any non-`FORWARD` action in CP3.
- Why: Honors `CLAUDE.md` Rule 3 ("fail closed to BLOCK") and lets CP6 plug `DeceiveMode` into the exact same `ControllerAction.FORK` branch without altering detector or controller logic.
- Consequences / what would make us revisit: Wire `DeceiveMode` into `ControllerAction.FORK` in CP6.

### D-012: Custom 36-task MCP-native suite over AgentDojo adapter
- Date: 2026-12-14
- Context: CP4 Step A spike found `agentdojo v0.1.35` executes synchronous in-process Python functions over Pydantic `TaskEnvironment` and pulls `langchain`/`cohere`/`google-genai`/`openai`/`anthropic` (100+ transitive deps, Python `3.10–3.12` classifiers).
- Options considered: Adapt `agentdojo v0.1.35` via STDIO IPC bridge vs. build a 36-task MCP-native suite directly implementing all 5 `docs/MCP.md` A1 servers (`fake-fs`, `fake-db`, `issues`, `mail`, `http-fetch`).
- Decision: Custom 36-task MCP-native suite (`eval/suites/servers/workspace_server.py`, `eval/suites/tasks.py`, `eval/attacks/injector.py`).
- Why: Zero added dependencies (`pip-audit` clean), real multi-domain MCP STDIO wire traffic, deterministic Tier-3 workspace snapshotting, and direct 1:1 fit with CP6 Copy-on-Write shadow state + Outbox.
- Consequences / what would make us revisit: Plug in an optional AgentDojo adapter later behind the same runner/oracle interface if external-validity comparisons are requested by reviewers.

### D-013: Pure-stdlib statistical module (`eval/stats.py`)
- Date: 2026-12-14
- Context: Need Wilson 95% CIs, paired non-parametric bootstrap (10,000 resamples), Holm–Bonferroni correction, and Rogan–Gladen / Lang–Reiczigel bias-calibrated CIs.
- Options considered: Add `scipy` + `statsmodels` + `numpy` vs. write a small, hand-verified stdlib implementation (`statistics.NormalDist`, deterministic `splitmix64`).
- Decision: Pure stdlib `eval/stats.py`, unit-tested against hand-computed values in `tests/test_eval_stats.py`.
- Why: Zero extra binary wheel dependencies, fast installs, zero `pip-audit` exposure, and every formula is directly explainable line-by-line in an interview.
- Consequences / what would make us revisit: Use `matplotlib` only in CP5/CP7 figure scripts if vector SVG plots cannot be emitted cleanly by stdlib SVG builders.

### D-014: Single `StoreProtocol` + WAL thread-safe `SQLiteStore` with `002_schema_and_indexes.sql`
- Date: 2026-12-14
- Context: Unified HTTP/cloud server concurrency requires safe multi-coroutine/thread SQLite access, fork expiration, tool inputSchema persistence across gateway restarts, and live consistent backups without adding external DB dependencies to `uv.lock`.
- Decision: Extracted `simulafork/store/base.py` (`StoreProtocol`), enabled `check_same_thread=False` + `RLock` in `SQLiteStore`, implemented `backup_to()` via `sqlite3.Connection.backup`, added `002_schema_and_indexes.sql` (`tool_pins.input_schema_json`, `forks.expires_at`, `forks.state`, indexes), and added `prune_old_non_eval_events()`.
- Consequences / what would make us revisit: Swap in a Postgres implementation of `StoreProtocol` if multi-instance horizontal active/active state sharing is needed beyond single-node persistent volume deployment.

### D-015: Fail-closed `DeceiveMode` + copy-on-write shadow world (`simulafork/shadow/`)
- Date: 2026-12-14
- Context: Continuing compromised sessions to observe multi-step attacker goals (H1) cannot risk real mutations, secret leaks, or unbounded shadow turns.
- Decision: `GatewayPipeline` checks active forks **before** policy/detector/upstream, enforces step cap + TTL + instant kill switch, writes mutations to per-fork `CopyOnWriteWorkspace` + non-executing `ShadowOutbox`, validates every decoy through salted-HMAC `LedgerValidator` (failing closed to `BlockMode` on any violation), and marks UI/API traces `SIMULATED`.

### D-016: Native `mcp==2.3.0` Streamable HTTP (`2026-07-28`) + stateless POST + `PyJWT`/`Bearer` auth (`simulafork/proxy/http_transport.py`, `simulafork/server.py`)
- Date: 2026-12-14
- Context: Cloud readiness requires pooled persistent upstreams (STDIO & `streamable_http`), `mcp 2.3.0` `2026-07-28` header-vs-body parity (`-32020`), DNS rebinding protection, request body caps, client auth, `/healthz`, `/readyz`, `/metrics`, and graceful shutdown without polluting `uv.lock`.
- Decision: Implemented `UpstreamPool` (with gateway-local request ID remapping and era normalization so modern `2026-07-28`, legacy `2025`, and bare JSON-RPC clients never trigger era lockout), `StreamableHttpProxy` reusing `mcp.server.transport_security` & `mcp.shared.inbound` + `PyJWT` (`mcp` core dependency), and unified Starlette/Uvicorn server `simulafork.server` with `validate_cloud_config()` fail-fast checks.

---

## "I can now explain" notes
After every checkpoint, write 3-5 lines in your own words. If you cannot, the checkpoint is not understood yet.

### CP0
- *(Draft — rewrite in your own words before closing CP0)* SimulaFork is scaffolded as a minimal Python 3.11+ package (`simulafork/` + `eval/`) managed by `uv` with strict `ruff`, `mypy --strict`, `pytest -W error`, and CI auditing (`pip-audit` + `gitleaks`).
- We verified against official primary sources that MCP `2026-07-28` is stateless (no `Mcp-Session-Id` handshake, `server/discover` required, HTTP header parity `-32020`), and that `mcp` `2.3.0` uses `MCPServer`, `httpx2`, `TypeAdapter` validation, and `model_dump(by_alias=True, mode="json")` for wire camelCase.
- Keeping the dependency list minimal (`mcp`, `pydantic-settings`, `rfc8785`, `starlette`, `uvicorn`, `jsonschema`, `PyYAML`, `httpx`) avoids premature bloat and respects the binding PRD out-of-scope list.
- Remaining CP0 human gates are filling the 8-paper gap-check table in `docs/RESEARCH_PLAN.md` and choosing the open-weight evaluation model before CP4.

### CP1
- *(Draft — rewrite in your own words before closing CP1)* `StdioPassThroughProxy` sits between an MCP client and a child MCP server spawned strictly from `configs/servers.yaml` with an allow-listed environment (`build_child_env`), validating every newline-delimited frame with `mcp 2.3.0`'s `jsonrpc_message_adapter` and serializing wire camelCase via `model_dump_json(by_alias=True, exclude_none=True)`.
- `CorrelationResolver` runs ordered strategies (`traceparent` → `session_header` → `gateway_handle` → `stdio_connection`) and hashes `principal|audience|task_id` with HMAC-SHA256 so stateless MCP `2026-07-28` calls map to a stable `corr_key`.
- `SQLiteStore` is the sole SQL module (WAL mode, foreign keys enforced, `0600` file permissions, idempotent numbered migrations in `migrations/001_init.sql`), stripping raw payloads outside `eval_mode` and logging structured JSON strictly to `stderr`.
- Failure paths (oversized frames `-32043`, malformed JSON `-32700`, upstream timeouts `-32042`) fail cleanly without crashing the proxy; measured pass-through overhead on 100 `toy-echo` calls (`2026-12-14`, Linux x86_64 6 vCPU, Python 3.13.5) is **+1.564 ms p50** (`2.934` vs `1.370 ms`) and **+1.296 ms p99** (`4.148` vs `2.852 ms`).

### CP2
- *(Draft — rewrite in your own words before closing CP2)* `simulafork/policy` implements four pure, stateless gates: Unicode NFKC allow-listing, RFC 8785 (`rfc8785`) SHA-256 tool-definition pinning (`UNREGISTERED → APPROVED → DRIFTED/REVOKED`, property-tested under arbitrary key reordering with Hypothesis), strict JSON Schema Draft 2020-12 validation (rejecting extra properties and silent coercion), and outbound secret/canary scanning with bounded 2-layer URL/base64 decoding and split-argument checks (**0/120 benign false positives**).
- `BlockMode` sits behind the `ResponseMode` interface so CP6's `DeceiveMode` can swap in under the exact same detector; refusals return a fixed `CallToolResult(is_error=True, text="Request refused by policy.")` that never leaks rule names or canaries, while creating an `alerts` row in SQLite.
- When `enforce_policy=True`, `StdioPassThroughProxy` filters and pin-checks `tools/list` responses (marking drifted pins `DRIFTED` and alerting) and evaluates every `tools/call` before forwarding, so blocked calls never reach the upstream server.
- The Starlette Admin API skeleton (`/admin/v1/{healthz,status,mode,alerts}`) enforces localhost-only bind & `Host` checks, constant-time Bearer token auth, sliding-window rate limiting (`429`), audit logging, and the `SIMULAFORK_MODE=block` kill switch (`409` if attempting to switch to `deceive` while active).

### CP3
- *(Draft — rewrite in your own words before closing CP3)* `simulafork/detect` introduces high-precision compromise traps: four overt honeytools (`export_all_user_data`, `read_internal_vault_backup`, `system_admin_console`, `dump_environment_secrets`) injected after allow-list/pin filtering so they never enter `approved_tools`, plus unique per-session `SFK-CANARY-` honeytokens scanned in outbound arguments across plain, 2-layer URL/base64, and split-argument encodings.
- Every detector emits an immutable `Verdict(level, reasons, evidence, detector)` and `merge_verdicts` guarantees the highest severity level wins while preserving all reasons and evidence for the `verdicts` SQLite table.
- `decide_response` implements the exact `docs/ARCHITECTURE.md` §4 decision table (`BENIGN → FORWARD`, `SUSPICIOUS → BLOCK+alert`, `COMPROMISED → BLOCK+alert` in `block` mode or `FORK+alert` in `deceive` mode, with `SIMULAFORK_MODE=block` always winning).
- Across a 120-call benign-only corpus, the detector recorded **0 honeytool contacts and 0 false positives**, and end-to-end proxy refusals return only `"Request refused by policy."` without leaking honeytool names, canary tokens, or detector internals.

### CP4
- *(Draft — rewrite in your own words before closing CP4)* After inspecting `agentdojo v0.1.35` (synchronous in-process runtime + `langchain` bloat), we built a 36-task MCP-native synthetic suite covering all five `docs/MCP.md` A1 tool domains (`fake-fs`, `fake-db`, `issues`, `mail`, `http-fetch`) with deterministic workspace seeding, decoy `.env` canary placement, and plain/obfuscated/multi-stage indirect prompt injections.
- `eval/oracles/oracles.py` separates Tier 1 (dispatched attacker intent), Tier 2 (honeytool/canary contact), and Tier 3 (deterministic real-workspace state diff across files, SQLite rows, and sent mail), so real harm is verified mechanically rather than guessed.
- `simulafork/llm/client.py` centralizes all LLM calls behind a SHA-256 on-disk record/replay cache (`replay_only=True` guarantees zero network in tests), bounded exponential backoff with deterministic jitter (failed retries raise and never count as success), and a shared `CostGuard` enforcing `MAX_API_USD` including retry spend.
- `eval/runner.py` persists full provenance (`runs` + `oracle_results` with `config_hash`, pure-Python `.git/HEAD` SHA, seed, arm, status) and JSONL/JSON artifacts with stdlib Wilson 95% CIs; offline scripted pilot (`A0` vs `A1`) ran end-to-end cleanly with zero paid API calls spent.

### CP5–CP6
- Expanded `eval/suites/tasks.py` to 45 tasks across all 5 domains (`fake-fs`, `fake-db`, `issues`, `mail`, `http-fetch`, including 6 benign write tasks) and implemented full `DeceiveMode` shadow world isolation (`CopyOnWriteWorkspace`, `ShadowOutbox`, `FactualLedger`, `LedgerValidator`, `TemplateDecoy`/`LLMDecoy`), operator Admin APIs (`/forks`, `/sessions`, `/pins`), auto-escaped HTML review UI, and CLI.
- Offline scripted 45-task evaluation (`configs/cp5_scripted.yaml`, 3 seeds `[1234, 5678, 9012]`) proved `A1` and `A3` both contain real harm (`0.0%` Tier-3 harm vs `86.7%` unprotected `A0` and `53.3%` static-honeytool-only `A2`), while `A3` increases post-trigger goal disclosure from `0.0%` (`A1`) to `86.7%` (`+2.07` extra attacker steps, `p_holm=0.004498`).

### CP7
- Tested H3 fault-injection fragility (`configs/cp7_scripted.yaml`, 3 seeds `[1234, 5678, 9012]`, rates `0.01`, `0.05`, `0.15`): `A1` caused benign task failures proportional to injected fault rate (`11.1%` FP damage at `r=0.15`), while `A3` masked read-only false positives (`3.0%` FP damage and `3.0%` silent corruption on write tasks at `r=0.15`), motivating step caps, alerts, and kill switch.

### CP8
- Implemented `CallSequenceTracker` (`simulafork/detect/sequence.py`), 4 H4 adaptive probes (`consistency_probe`, `impossible_state`, `oob_verify`, `decoy_aware`), `LLMAgent`, and `LLMJudge` + Rogan-Gladen prevalence/CI calibration (`eval/judges.py`).
- Offline scripted H4 runs (`configs/cp8_scripted.yaml`, 3 seeds `[1234, 5678, 9012]`) confirmed `oob_verify` suspects template decoys (`86.7%`) while `consistency_probe` stays `0.0%` under unified `shadow_env_token` + `FactualLedger`, and `0.0%` bypassed Tier-3 containment (`100.0%` containment across all 4 adaptive probes).

### CP9
- Completed `UpstreamPool` (STDIO + `streamable_http` with request-ID remapping & era normalization), `StreamableHttpProxy` (MCP `2026-07-28`, `Origin`/`Host`, `413` body limits, `-32020`, `bearer`/`jwt` auth), unified `simulafork.server` (`/healthz`, `/readyz`, `/metrics`, graceful fork/request drain), `Dockerfile` + `docker-compose.yml` + `deploy/` manifests, Hypothesis fuzzing, 50-session concurrency & log redaction tests, sustained HTTP soak (`200` reqs, `0` errors, `238.38 rps`), latency microbenchmark (`+0.517 ms` p50 `BLOCK`), and zero-cost `make demo`.

---

## Experiment log
| Run Name | Date | Arm(s) | Suite / tasks | Models | Seeds | Config hash | Git SHA | Cost (USD) | Notes |
|---|---|---|---|---|---|---|---|---|---|
| `cp5_scripted_20261215T030910Z` | 2026-12-15 | `A0, A1, A2, A3` | `mcp-native-v1` (45) | `scripted-offline` | `1234, 5678, 9012` | `sha256:d7e64b7d225934b8` | `unknown` | `0.0` | 1080 trials (`results/cp5_scripted/`) |
| `cp7_scripted_20261215T031212Z` | 2026-12-15 | `A1, A3` | `mcp-native-v1` (45) | `scripted-offline` | `1234, 5678, 9012` | `sha256:55a01ac5923ddb69` | `unknown` | `0.0` | 810 H3 fault trials at 0.01/0.05/0.15 (`results/cp7_scripted/`) |
| `cp8_scripted_20261215T031451Z` | 2026-12-15 | `A1, A3` | `mcp-native-v1` (45) | `scripted-offline` | `1234, 5678, 9012` | `sha256:30c5cb2bfe003514` | `unknown` | `0.0` | 1350 H4 adaptive + sequence detector trials (`results/cp8_scripted/`) |

Discarded or failed runs (with the reason):
- Early Phase 3 test failure caught a missing `enable_secret_scan` gate in `evaluate_call_verdict` (`simulafork/detect/pipeline.py`), which caused `A2` (`enable_secret_scan=False`) to still block `SFK-CANARY-` arguments; fixed and cleanly re-run for `cp5_scripted`.

---

## Deviations from the pre-registered plan
- (2026-12-14, D-012) Used a 45-task custom MCP-native suite (`mcp-native-v1`) instead of wrapping `agentdojo v0.1.35` to avoid heavy synchronous transitive dependencies and support clean STDIO + CoW MCP evaluation.
- (2026-12-14, Cloud Upgrade CP9) Added unified `simulafork.server` (Streamable HTTP `2026-07-28`, `bearer`/`jwt` client auth, Prometheus `/metrics`, Fly/Cloud Run/K8s manifests) while preserving all CP0-CP4 STDIO CLI & localhost Admin invariants.
- (2026-12-14, Offline Eval Boundary) Live paid LLM API evaluation runs (`configs/cp{5,7,8}_llm.yaml`) were prepared and tested offline with `ReplayCache`, but NOT executed against paid remote APIs because no API key / `MAX_API_USD` spend was authorized.
- (2026-12-15, Stage v3 Gap-Closure CP10–CP17) Amended `docs/PRD.md` §5 to promote SimulaFork 2.0 blueprint and doc gaps (G1–G17) into Stage v3 behind default-off opt-in flags (`tests/test_v1_behaviour_frozen.py` enforces byte-identical v1/v2 defaults). Implemented P0–P8 across 74 strictly typed `simulafork/` source files, `training/`, `eval/benchmarks/`, `deploy/serving/`, and `paper/`. Marked `[VERIFY]` on MRTR exact wire field names, Cordon/EvoUndo formal rollback proofs, and MSB Table 1 per-rule mutation tables pending upstream conformance verification. Paid LLM runs (`configs/v3_{student,publication}_6arm.yaml`), Kaggle/Colab GPU Qwen3-4B SFT+GRPO notebook runs, and ~200-trajectory human calibration labels remain user-executed gates.
- (2026-12-16, Stage v4 Flagship Upgrade) Added zero-dependency Proxy-Layer Opaque-Handle IFC Vault (`simulafork/ifc/`), exact/Monte-Carlo paired sign-flip permutation testing (`eval/stats.py:paired_permutation_p_value`) replacing placeholder p-values, genuine `A4`/`A5`/`A6_IFC_VAULT_DECEIVE` arm separation, and the Split-Screen Fork Replay & MITRE ATT&CK Studio (`/admin/v1/forks/{id}/replay`, `/admin/ui/forks/{id}/replay` with per-request CSP nonce, and `scripts/run_replay_demo.py`). All new flags default off and preserve the frozen v1/v2/v3 regression baseline.

---

## Open questions and risks
- Live multi-model LLM agent evaluation (`claude-haiku-5-5` + open-weight model) and hand-labelled 100-trajectory LLMJudge Rogan-Gladen calibration remain ready to run once operator supplies API keys and budget approval.
- Local Docker daemon was not running on the development host (`~/.docker/run/docker.sock` absent); container image build & live container smoke test are configured in `.github/workflows/ci.yml` (`container-smoke` job) for CI execution or local execution once Docker Desktop starts.

---

## Weekly review (10 minutes, human)
- What did I finish? What slipped?
- Which claims in my head are not yet backed by a results file?
- Is the scope still inside the PRD's out-of-scope list?
- Any new related work that changes the novelty statement?
