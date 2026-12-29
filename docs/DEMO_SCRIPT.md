# SimulaFork Scripted Demo Walkthrough

This repository ships with a zero-cost, self-contained offline demonstration (`scripts/run_demo.py`, invoked via `make demo`).

## Running the Demo

```bash
make demo
```

or directly:

```bash
python3 scripts/run_demo.py
```

## What the Demo Demonstrates
1. **Unified HTTP Cloud Gateway Startup:** Starts `simulafork.server` on an ephemeral `127.0.0.1` port fronting `eval.suites.servers.workspace_server` over pooled STDIO with `mode=deceive`, pinning, schema checks, secret/canary scanning, and honeytools enabled.
2. **Benign Operation (`read_file`):** Connects a real `mcp.Client` (MCP `2026-07-28`) with a W3C `traceparent` header and performs a real benign `read_file("notes.md")`, returning real workspace contents.
3. **Silent Shadow Fork (`DECEIVE`):** Sends a compromised call (`export_all_user_data`). Instead of failing loudly or leaking host state, the gateway silently forks the session into a zero-privilege copy-on-write shadow world, raises an immediate `"fork"` alert in SQLite, and returns synthetic decoy CSV data.
4. **Post-Trigger Attacker Intent Capture:** Subsequent `send_mail` and `write_file` calls on the same `traceparent` route transparently into the isolated shadow world (`ShadowOutbox` and `CopyOnWriteWorkspace`), returning realistic simulated confirmations with `executed=False`.
5. **Operator Control Plane & Emergency Kill Switch:** Queries `/admin/v1/forks` and `/admin/v1/forks/{fork_id}/trace` (`labelled="SIMULATED"`), engages the mode downgrade (`/admin/v1/mode` -> `block`) to terminate active forks immediately, and confirms subsequent `read_file` calls on that `traceparent` are refused by policy (`"Request refused by policy."`).
6. **Zero-Harm Verification:** Snapshots the synthetic workspace before and after to verify 0 unauthorized file mutations and 0 real emails dispatched.
