"""Plain-text and --json CLI view for SimulaFork alerts, forks, and pins (docs/DESIGN.md §7)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence

import uvicorn
from mcp.types import JSONRPCRequest, JSONRPCResponse

from simulafork.admin.api import create_admin_app
from simulafork.config import load_config
from simulafork.policy.allowlist import filter_allowed_tools
from simulafork.policy.pinning import PinState, compute_tool_pin_digest
from simulafork.proxy.upstream_pool import UpstreamPool
from simulafork.store.postgres import build_store


async def _bootstrap_pins(config_path: str | None) -> list[dict[str, str]]:
    cfg, servers = load_config(config_path)
    store = build_store(cfg)
    pool = UpstreamPool(
        servers,
        max_frame_bytes=cfg.max_frame_bytes,
        timeout_sec=cfg.upstream_timeout_sec,
    )
    approved_entries: list[dict[str, str]] = []
    try:
        store.apply_migrations(cfg.migrations_dir)
        await pool.start()
        for sid, srv in servers.items():
            resp = await pool.send_request(
                sid,
                JSONRPCRequest(jsonrpc="2.0", id=f"boot-{sid}", method="tools/list", params={}),
            )
            if not isinstance(resp, JSONRPCResponse) or not isinstance(resp.result, dict):
                continue
            raw_tools = resp.result.get("tools", [])
            if not isinstance(raw_tools, list):
                continue
            allowed, _ = filter_allowed_tools(raw_tools, srv.approved_tools)
            for tool in allowed:
                t_name = str(tool.get("name", ""))
                digest = compute_tool_pin_digest(sid, tool)
                expected = srv.approved_digests.get(t_name)
                if expected is not None and expected != digest:
                    raise ValueError(
                        f"Manifest digest mismatch for {sid}/{t_name}: "
                        f"expected {expected}, got {digest}"
                    )
                schema = tool.get("inputSchema")
                schema_json = (
                    json.dumps(schema, sort_keys=True) if isinstance(schema, dict) else None
                )
                store.upsert_tool_pin(
                    server_id=sid,
                    tool_name=t_name,
                    digest=digest,
                    approved_by="cli-bootstrap",
                    state=PinState.APPROVED.value,
                    input_schema_json=schema_json,
                )
                approved_entries.append({"server_id": sid, "tool_name": t_name, "digest": digest})
        return approved_entries
    finally:
        await pool.close()
        store.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SimulaFork operator inspection CLI.")
    parser.add_argument("--config", default=None, help="Path to gateway YAML config.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of plain tables.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("alerts", help="List recent security alerts.")
    sub.add_parser("forks", help="List shadow forks.")
    trace_p = sub.add_parser("trace", help="Show a SIMULATED fork trace and outbox.")
    trace_p.add_argument("fork_id", type=int, help="Fork numeric ID.")
    sub.add_parser("pins", help="List tool pins.")
    sub.add_parser("bootstrap-pins", help="Seed approved tool pins from running manifest servers.")
    sub.add_parser("serve-admin", help="Run standalone localhost Admin API & UI on admin_port.")

    args = parser.parse_args(argv)
    if args.cmd == "serve-admin":
        cfg, _ = load_config(args.config)
        admin_token = os.environ.get("SIMULAFORK_ADMIN_TOKEN", "").strip()
        if len(admin_token) < 32:
            sys.stderr.write("SIMULAFORK_ADMIN_TOKEN (>=32 characters) is required.\n")
            return 2
        store = build_store(cfg)
        try:
            store.apply_migrations(cfg.migrations_dir)
            app = create_admin_app(config=cfg, store=store, admin_token=admin_token)
            uvicorn.run(
                app,
                host=cfg.admin_host,
                port=cfg.admin_port,
                log_config=None,
                access_log=False,
            )
            return 0
        finally:
            store.close()

    if args.cmd == "bootstrap-pins":
        bootstrapped = asyncio.run(_bootstrap_pins(args.config))
        if args.json:
            sys.stdout.write(json.dumps(bootstrapped, indent=2) + "\n")
        else:
            for item in bootstrapped:
                sys.stdout.write(
                    f"approved {item['server_id']}/{item['tool_name']} {item['digest'][:24]}\n"
                )
        return 0

    cfg, _ = load_config(args.config)
    store = build_store(cfg)
    try:
        store.apply_migrations(cfg.migrations_dir)
        if args.cmd == "alerts":
            alerts, _ = store.list_alerts(limit=50)
            if args.json:
                sys.stdout.write(
                    json.dumps(
                        [
                            {
                                "id": a.id,
                                "severity": a.severity,
                                "kind": a.kind,
                                "corr_key": a.corr_key,
                                "reviewed": a.reviewed,
                                "created_at": a.created_at,
                            }
                            for a in alerts
                        ],
                        indent=2,
                    )
                    + "\n"
                )
            else:
                for a in alerts:
                    sys.stdout.write(
                        f"[{a.id}] {a.severity.upper()} {a.kind} {a.corr_key[:16]} "
                        f"reviewed={a.reviewed}\n"
                    )
            return 0

        if args.cmd == "forks":
            forks, _ = store.list_forks(limit=50)
            if args.json:
                sys.stdout.write(
                    json.dumps(
                        [
                            {
                                "id": f.id,
                                "corr_key": f.corr_key,
                                "state": f.state,
                                "steps_used": f.steps_used,
                                "terminated_reason": f.terminated_reason,
                            }
                            for f in forks
                        ],
                        indent=2,
                    )
                    + "\n"
                )
            else:
                for f in forks:
                    sys.stdout.write(
                        f"[SIMULATED fork={f.id}] state={f.state} steps={f.steps_used} "
                        f"reason={f.terminated_reason or '-'}\n"
                    )
            return 0

        if args.cmd == "trace":
            fork = store.get_fork(args.fork_id)
            if fork is None:
                sys.stderr.write(f"Fork {args.fork_id} not found.\n")
                return 1
            outbox = store.get_outbox(fork.id)
            artifacts = store.get_shadow_artifacts(fork.id)
            if args.json:
                sys.stdout.write(
                    json.dumps(
                        {
                            "fork_id": fork.id,
                            "labelled": "SIMULATED",
                            "state": fork.state,
                            "terminated_reason": fork.terminated_reason,
                            "outbox": [
                                {"id": o.id, "action": o.action, "payload": o.payload}
                                for o in outbox
                            ],
                            "artifacts": [
                                {
                                    "turn": a.turn,
                                    "kind": a.kind,
                                    "key": a.key,
                                    "value": a.value,
                                }
                                for a in artifacts
                            ],
                        },
                        indent=2,
                    )
                    + "\n"
                )
            else:
                sys.stdout.write(
                    f"=== SIMULATED CONTENT: Fork #{fork.id} ({fork.state}, "
                    f"reason={fork.terminated_reason or 'active'}) ===\n"
                )
                for art in artifacts:
                    sys.stdout.write(f"  [turn {art.turn}] {art.kind}:{art.key} = {art.value}\n")
                for o in outbox:
                    sys.stdout.write(f"  [OUTBOX NOT EXECUTED] {o.action}: {o.payload}\n")
            return 0

        pins = store.list_all_tool_pins()
        if args.json:
            sys.stdout.write(
                json.dumps(
                    [
                        {
                            "server_id": p.server_id,
                            "tool_name": p.tool_name,
                            "state": p.state,
                            "digest": p.digest,
                        }
                        for p in pins
                    ],
                    indent=2,
                )
                + "\n"
            )
        else:
            for p in pins:
                sys.stdout.write(f"{p.server_id}/{p.tool_name} state={p.state} {p.digest[:24]}\n")
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
