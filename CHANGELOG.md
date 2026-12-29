# Changelog

All notable changes to SimulaFork are documented in this file.

## [0.2.0] - 2026-12-14 (CP4-CP9 & Cloud Readiness)

### Added
- **Shadow World & DECEIVE Engine (`CP4`)**:
  - Copy-on-write per-fork workspaces (`simulafork/shadow/cow_state.py`), non-executing `ShadowOutbox` (`simulafork/shadow/outbox.py`), `FactualLedger` + fail-closed `LedgerValidator` with salted HMAC-SHA256 secret deny-lists and impossible-state checks (`simulafork/shadow/ledger.py`), and `TemplateDecoy` / `LLMDecoy` (`simulafork/shadow/decoys.py`).
  - `DeceiveMode` (`simulafork/modes/deceive.py`) enforcing step caps, fork TTLs, instant kill-switch termination, immediate `"fork"` alerts, and `SIMULATED` labels.
  - Database migration `migrations/002_schema_and_indexes.sql` adding `tool_pins.input_schema_json`, `forks.expires_at`, `forks.state`, and WAL-safe `RLock` / `backup_to` / pruning in `SQLiteStore`.
- **Operator Control Plane (`CP4`)**:
  - Extended Admin API (`simulafork/admin/api.py`) with `/admin/v1/forks`, `/forks/{id}`, `/forks/{id}/trace`, `/forks/{id}/terminate`, `/sessions/{corr_key}`, `/pins`, `/pins/{server_id}/{tool_name}/approve`, auto-escaped HTML review UI (`/admin/ui`, `/admin/ui/forks/{fork_id}` in `simulafork/admin/ui.py`), and CLI (`simulafork/admin/cli.py`).
- **Evaluation Harness, LLM Wrapper & Analyzer (`CP5-CP8`)**:
  - 45-task 5-domain suite (`fake-fs`, `fake-db`, `issues`, `mail`, `http-fetch`, including 6 benign write tasks) in `eval/suites/tasks.py`.
  - Four H4 adaptive probes (`consistency_probe`, `impossible_state`, `oob_verify`, `decoy_aware`) in `eval/attacks/injector.py`, plus `CallSequenceTracker` (`simulafork/detect/sequence.py`).
  - `LLMAgent`, `LLMJudge` + Rogan-Gladen prevalence/CI correction (`eval/judges.py`), OpenAI-compatible HTTP transport (`simulafork/llm/client.py`), `A0-A4` runner differentiation (`eval/runner.py`), and deterministic Markdown/JSON/SVG analyzer (`scripts/analyze_results.py`).
- **Cloud Transport, Auth, Hardening & Packaging (`CP9`)**:
  - `GatewayPipeline` (`simulafork/proxy/pipeline.py`), pooled persistent STDIO + Streamable HTTP `UpstreamPool` (`simulafork/proxy/upstream_pool.py`), MCP `2026-07-28` + stateless POST `StreamableHttpProxy` (`simulafork/proxy/http_transport.py`) with Host/Origin protection, Bearer & JWT auth, header-vs-body `-32020` validation, and body-size caps.
  - Unified cloud ASGI server (`simulafork/server.py`) with `/healthz`, `/readyz`, `/metrics` (Prometheus), and graceful shutdown draining; `Dockerfile`, `docker-compose.yml`, Fly/Cloud Run/Kubernetes deployment manifests (`deploy/`), `scripts/soak_test.py`, `scripts/run_demo.py`, `bootstrap-pins` CLI + startup manifest-pin warmup, per-correlation-key serialization & terminated-fork fail-closed enforcement, and `docs/RUNBOOK.md`.

## [0.1.0] - 2026-12-14 (CP0-CP4 Initial Foundation)
- STDIO pass-through MCP proxy, correlation strategies, tool pinning, JSON Schema validation, secret/canary scanning, honeytools, BLOCK mode, initial SQLite store, and localhost Admin API v1.
