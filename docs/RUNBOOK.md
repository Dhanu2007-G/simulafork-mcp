# SimulaFork Production & Cloud Runbook

## 1. Deployment Architecture
SimulaFork runs as a single unified ASGI service (`python -m simulafork.server --config configs/cloud.yaml`) fronting one or more STDIO or Streamable HTTP upstream MCP servers (`configs/servers.yaml`).

- **MCP Data Plane:** `POST /mcp` (default or namespaced multi-server tools) and `POST /mcp/{server_id}` (MCP `2026-07-28` and stateless HTTP POST).
- **Control Plane:** `/admin/v1/*` and `/admin/ui` (Bearer-token authenticated, Host-header allow-listed, sliding-window rate-limited).
- **Observability:** `GET /healthz` (liveness), `GET /readyz` (SQLite + upstream health), `GET /metrics` (Prometheus text format).

## 2. Mandatory Production Environment Variables
Startup fails closed via `validate_cloud_config()` if any of the following are missing when binding HTTP or non-localhost (`0.0.0.0`):
- `SIMULAFORK_CORRELATION_SECRET` (>= 32 chars random secret; never reuse across environments)
- `SIMULAFORK_ADMIN_TOKEN` (>= 32 chars random bearer credential for `/admin/*` and `/metrics`)
- `SIMULAFORK_CLIENT_AUTH_MODE=bearer` with `SIMULAFORK_CLIENT_TOKENS=...`, OR `SIMULAFORK_CLIENT_AUTH_MODE=jwt` with `SIMULAFORK_JWT_PUBLIC_KEY_PEM` / `SIMULAFORK_JWT_SECRET`, `SIMULAFORK_JWT_ISSUER`, and `SIMULAFORK_JWT_AUDIENCE`
- `SIMULAFORK_ALLOWED_HOSTS` (e.g. `gateway.example.com`) and `SIMULAFORK_ALLOWED_ORIGINS` (for browser clients)
- `SIMULAFORK_ADMIN_ALLOWED_HOSTS` (defaults to `127.0.0.1,localhost,::1`; keep Admin restricted to localhost or an internal mesh/VPC host)

## 3. Incident Response & Emergency Kill Switch
1. **Immediate Deception Kill Switch:**
   - **API:** `curl -sf -X POST http://127.0.0.1:8080/admin/v1/mode -H "Authorization: Bearer $SIMULAFORK_ADMIN_TOKEN" -H "Content-Type: application/json" -d '{"mode":"block"}'`
   - **Environment Restart Override:** Set `SIMULAFORK_MODE=block` and restart the service. Even with kill switch engaged, active forks terminate immediately on the next request (`killswitch_terminated_fork`).
2. **Terminate a Specific Active Fork:**
   - `curl -sf -X POST http://127.0.0.1:8080/admin/v1/forks/<fork_id>/terminate -H "Authorization: Bearer $SIMULAFORK_ADMIN_TOKEN"`
3. **Inspect Captured Attacker Intent:**
   - API: `GET /admin/v1/forks/<fork_id>/trace` (always labelled `SIMULATED`; `outbox[].executed` is always `false`).
   - UI: `GET /admin/ui/forks/<fork_id>` (auto-escaped HTML, purple `#8B5CF6` `SIMULATED` banner).

## 4. Backup, Retention & Maintenance
- SQLite runs in `WAL` mode (`busy_timeout=5000ms`). Use `SQLiteStore.backup_to(dest_path)` (Python `sqlite3.Connection.backup` API) for live consistent backups without stopping the gateway.
- Non-eval sessions expire raw events older than `retention_days` (default 30) automatically on server startup via `prune_old_non_eval_events()`.
- Never enable `SIMULAFORK_EVAL_MODE=true` on a public bind (startup refuses `eval_mode=True` on non-localhost hosts to prevent storing unredacted payloads).
