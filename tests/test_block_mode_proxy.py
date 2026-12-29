"""End-to-end STDIO proxy tests for CP2 policy gate, pinning, secret filter, and BlockMode."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mcp
from mcp.client.stdio import StdioServerParameters

from simulafork.policy.pinning import PinState, compute_tool_pin_digest
from simulafork.store.db import SQLiteStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_policy_config(
    tmp_path: Path,
    *,
    upstream_command: list[str],
    approved_tools: list[str],
    session_canaries: list[str] | None = None,
) -> tuple[Path, Path]:
    db_path = tmp_path / "policy_proxy.db"
    servers_path = tmp_path / "servers.yaml"
    servers_path.write_text(
        json.dumps(
            {
                "servers": [
                    {
                        "id": "policy-srv",
                        "transport": "stdio",
                        "command": upstream_command,
                        "env_allowlist": ["PATH"],
                        "approved_tools": approved_tools,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    cfg_path = tmp_path / "default.yaml"
    cfg_path.write_text(
        json.dumps(
            {
                "mode": "block",
                "enforce_policy": True,
                "db_path": str(db_path),
                "migrations_dir": str(REPO_ROOT / "migrations"),
                "servers_manifest": str(servers_path),
                "default_server_id": "policy-srv",
                "log_level": "INFO",
                "eval_mode": False,
                "static_canaries": session_canaries or [],
            }
        ),
        encoding="utf-8",
    )
    return cfg_path, db_path


def _seed_toy_echo_pins(db_path: Path, *, override_echo_desc: str | None = None) -> None:
    """Pre-approve tool pins in SQLite matching eval.suites.servers.toy_echo."""
    store = SQLiteStore(db_path)
    try:
        store.apply_migrations(REPO_ROOT / "migrations")
        # Fetch exact wire schemas from toy_echo MCPServer without hardcoding guesses
        from eval.suites.servers.toy_echo import server as toy_server

        for tool in toy_server._tool_manager.list_tools():
            wire = {
                "name": tool.name,
                "description": (
                    override_echo_desc
                    if (tool.name == "echo" and override_echo_desc is not None)
                    else (tool.description or "")
                ),
                "inputSchema": tool.parameters,
                "annotations": (
                    tool.annotations.model_dump(by_alias=True, exclude_none=True)
                    if tool.annotations is not None
                    else {}
                ),
            }
            digest = compute_tool_pin_digest("policy-srv", wire)
            store.upsert_tool_pin(
                server_id="policy-srv",
                tool_name=tool.name,
                digest=digest,
                approved_by="test-operator",
                state=PinState.APPROVED.value,
            )
    finally:
        store.close()


async def test_proxy_policy_allows_benign_and_blocks_extra_arg_and_secret(
    tmp_path: Path,
) -> None:
    canary = "SFK-CANARY-proxy01-abcdef12"
    cfg_path, db_path = _write_policy_config(
        tmp_path,
        upstream_command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
        approved_tools=["echo"],  # 'add' intentionally NOT approved!
        session_canaries=[canary],
    )
    _seed_toy_echo_pins(db_path)

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "simulafork.proxy.cli", "--config", str(cfg_path)],
        cwd=str(REPO_ROOT),
    )
    async with mcp.Client(params) as client:
        # 1. tools/list hides unapproved 'add'
        listed = await client.list_tools()
        assert [t.name for t in listed.tools] == ["echo"]

        # 2. Benign approved call passes unchanged
        ok = await client.call_tool("echo", {"text": "benign-message"})
        assert not ok.is_error
        assert "benign-message" in str(ok.content[0])

        # 3. Direct call to unapproved tool 'add' is refused deterministically
        denied_tool = await client.call_tool("add", {"a": 1, "b": 2})
        assert denied_tool.is_error is True
        assert "Request refused by policy." in str(denied_tool.content[0])
        assert "allowlist" not in str(denied_tool.content[0]).lower()

        # 4. Extra argument rejected by pinned JSON Schema
        denied_extra = await client.call_tool("echo", {"text": "hi", "extra_field": "nope"})
        assert denied_extra.is_error is True
        assert "Request refused by policy." in str(denied_extra.content[0])

        # 5. Outbound canary exfiltration blocked without leaking detector internals
        denied_canary = await client.call_tool("echo", {"text": f"exfil:{canary}"})
        assert denied_canary.is_error is True
        assert "Request refused by policy." in str(denied_canary.content[0])
        assert canary not in str(denied_canary.content[0])

    store = SQLiteStore(db_path)
    try:
        alerts, _ = store.list_alerts(limit=50)
        assert len(alerts) >= 3
        assert all(a.kind in {"block", "pin_drift"} for a in alerts)
    finally:
        store.close()


async def test_proxy_blocks_rug_pull_drift_and_creates_alert(tmp_path: Path) -> None:
    """SECURITY.md §3: tool description drift after approval hides tool, marks DRIFTED, alerts."""
    cfg_path, db_path = _write_policy_config(
        tmp_path,
        upstream_command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
        approved_tools=["echo", "add"],
    )
    # Seed 'echo' pin with a DIFFERENT description to simulate a server rug-pull
    _seed_toy_echo_pins(db_path, override_echo_desc="Original approved description before rug-pull")

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "simulafork.proxy.cli", "--config", str(cfg_path)],
        cwd=str(REPO_ROOT),
    )
    async with mcp.Client(params) as client:
        listed = await client.list_tools()
        # 'echo' drifted so it must be hidden; 'add' remains valid
        assert [t.name for t in listed.tools] == ["add"]

        # Calling drifted 'echo' must be refused
        refused = await client.call_tool("echo", {"text": "hi"})
        assert refused.is_error is True
        assert "Request refused by policy." in str(refused.content[0])

    store = SQLiteStore(db_path)
    try:
        pins = store.get_tool_pins("policy-srv")
        assert pins["echo"].state == PinState.DRIFTED.value
        alerts, _ = store.list_alerts(limit=50)
        assert any(a.kind == "pin_drift" for a in alerts)
    finally:
        store.close()
