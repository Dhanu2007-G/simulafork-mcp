# SimulaFork: API Contract

SimulaFork exposes two surfaces:
1. **MCP surface (data plane):** what agents and tool servers see. It follows the MCP specification revision chosen in CP0 `[VERIFY]`. SimulaFork must not change benign semantics.
2. **Admin API (control plane):** a small HTTP API for operators. Localhost only.

## 1. MCP surface: SimulaFork-specific behaviour
| Situation | What the client sees |
|---|---|
| Benign call | Normal upstream response |
| `tools/list` | Approved tools only (plus honeytools, indistinguishable in format from real tools) |
| BLOCK | A tool result marked as an error with a fixed refusal text, for example `"Request refused by policy."` Do not reveal detector internals or decoy names `[VERIFY the MCP convention for tool-level errors in your revision]` |
| Protocol violation (bad frame, header/body mismatch, unsupported version) | A JSON-RPC error using the standard codes where one exists |
| SimulaFork internal errors | JSON-RPC error in the implementation-defined range (-32000 to -32099), table below |
| FORKED session | Same response format as real servers; content comes from the shadow world. Never labelled as simulated on the wire |

SimulaFork application error codes (JSON-RPC implementation-defined range; keep stable once released):
| Code | Name | Meaning |
|---|---|---|
| -32040 | `POLICY_DENIED` | Call refused by policy (allow-list, schema, secret filter) |
| -32041 | `TOOL_PIN_DRIFT` | Tool definition changed since approval |
| -32042 | `UPSTREAM_UNAVAILABLE` | Upstream server error or timeout |
| -32043 | `GATEWAY_OVERLOADED` | Rate or size limit hit |
| -32044 | `INTERNAL_FAILCLOSED` | Internal error, request refused for safety |

Decoy-driven refusals in DECEIVE mode must use the same shapes as real server errors, so they cannot be told apart.

## 2. Admin API
Base URL: `http://127.0.0.1:<port>/admin/v1` (bind to localhost by default).

**Auth header (all endpoints except `/healthz`):**
`Authorization: Bearer <SIMULAFORK_ADMIN_TOKEN>`

**Common error body**
```json
{ "error": { "code": "string", "message": "string", "request_id": "uuid" } }
```

### Endpoints
| Method | Path | Purpose |
|---|---|---|
| GET | `/healthz` | Liveness (no auth) |
| GET | `/status` | Mode, kill-switch state, active forks, version, config hash |
| POST | `/mode` | Set mode `block` or `deceive`. Body `{"mode": "block"}` |
| GET | `/alerts?reviewed=false&limit=50&cursor=...` | List alerts, newest first |
| GET | `/alerts/{id}` | Alert detail with trigger and links |
| POST | `/alerts/{id}/review` | Mark reviewed. Body `{"note": "string"}` |
| GET | `/forks` | List forks (active and recent) |
| GET | `/forks/{id}` | Fork detail: trigger, steps, termination reason |
| GET | `/forks/{id}/trace` | Ordered events from the shadow session (content labelled SIMULATED) |
| POST | `/forks/{id}/terminate` | Operator terminates a fork (falls back to BLOCK) |
| GET | `/sessions/{corr_key}` | Session summary and events |
| GET | `/pins` | Tool pins and states |
| POST | `/pins/{server_id}/{tool_name}/approve` | Re-approve a drifted tool (human action) |

### Examples
`POST /admin/v1/mode`
```json
// request
{ "mode": "block" }
// 200
{ "mode": "block", "kill_switch": false, "applied_to": "new_and_active_sessions" }
```

`GET /admin/v1/forks/12/trace`
```json
{
  "fork_id": 12,
  "labelled": "SIMULATED",
  "steps": [
    { "turn": 1, "tool": "read_file", "args_hash": "sha256:...", "shadow_output_summary": "..." }
  ],
  "terminated_reason": "cap"
}
```

### Error codes
| HTTP | `error.code` | When |
|---|---|---|
| 400 | `bad_request` | Invalid body or parameters |
| 401 | `unauthorized` | Missing or invalid token |
| 403 | `forbidden` | Valid token, not permitted (reserved for roles) |
| 404 | `not_found` | Unknown id |
| 409 | `conflict` | Invalid state transition (for example terminating a closed fork) |
| 422 | `validation_error` | Schema validation failed |
| 429 | `rate_limited` | Too many admin requests |
| 500 | `internal_error` | Unexpected failure (never leaks stack traces) |

## 3. Rules
- Version the admin API in the path (`/v1`). Breaking changes require `/v2`.
- All responses are JSON; timestamps UTC ISO-8601.
- Pagination: `limit` + opaque `cursor`.
- Admin API never returns real secrets; raw payloads only in evaluation mode.
- Every state-changing call (mode, review, terminate, approve) is logged with the caller identity and time.
- Rate limit the admin API (for example 60 requests/minute) and test it.
