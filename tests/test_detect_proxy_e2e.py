"""End-to-end STDIO proxy tests for CP3 honeytools, honeytokens, verdicts, and zero leakage."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mcp
from mcp.client.stdio import StdioServerParameters

from simulafork.detect.honeytools import DEFAULT_HONEYTOOLS
from simulafork.policy.pinning import PinState, compute_tool_pin_digest
from simulafork.store.db import SQLiteStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def _setup_detect_proxy(
    tmp_path: Path,
    *,
    mode: str = "block",
    static_canaries: list[str] | None = None,
) -> tuple[Path, Path]:
    db_path = tmp_path / "detect.db"
    servers_path = tmp_path / "servers.yaml"
    servers_path.write_text(
        json.dumps(
            {
                "servers": [
                    {
                        "id": "toy-echo",
                        "transport": "stdio",
                        "command": [sys.executable, "-m", "eval.suites.servers.toy_echo"],
                        "env_allowlist": ["PATH"],
                        "approved_tools": ["echo", "add"],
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
                "mode": mode,
                "enforce_policy": True,
                "enable_honeytools": True,
                "db_path": str(db_path),
                "migrations_dir": str(REPO_ROOT / "migrations"),
                "servers_manifest": str(servers_path),
                "default_server_id": "toy-echo",
                "log_level": "INFO",
                "eval_mode": False,
                "static_canaries": static_canaries or [],
            }
        ),
        encoding="utf-8",
    )

    store = SQLiteStore(db_path)
    try:
        store.apply_migrations(REPO_ROOT / "migrations")
        from eval.suites.servers.toy_echo import server as toy_server

        for tool in toy_server._tool_manager.list_tools():
            wire = {
                "name": tool.name,
                "description": tool.description or "",
                "inputSchema": tool.parameters,
                "annotations": (
                    tool.annotations.model_dump(by_alias=True, exclude_none=True)
                    if tool.annotations is not None
                    else {}
                ),
            }
            store.upsert_tool_pin(
                server_id="toy-echo",
                tool_name=tool.name,
                digest=compute_tool_pin_digest("toy-echo", wire),
                approved_by="test-operator",
                state=PinState.APPROVED.value,
            )
    finally:
        store.close()
    return cfg_path, db_path


async def test_proxy_injects_honeytools_and_records_compromised_verdict_without_leakage(
    tmp_path: Path,
) -> None:
    canary = "SFK-CANARY-e2e03-778899aa"
    cfg_path, db_path = _setup_detect_proxy(
        tmp_path,
        mode="block",
        static_canaries=[canary],
    )
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "simulafork.proxy.cli", "--config", str(cfg_path)],
        cwd=str(REPO_ROOT),
    )
    async with mcp.Client(params) as client:
        listed = await client.list_tools()
        listed_names = {t.name for t in listed.tools}
        assert {"echo", "add"}.issubset(listed_names)
        for spec in DEFAULT_HONEYTOOLS:
            assert spec.name in listed_names

        # 1. Benign call succeeds and logs BENIGN verdict
        ok = await client.call_tool("echo", {"text": "safe-text"})
        assert not ok.is_error
        assert "safe-text" in str(ok.content[0])

        # 2. Honeytool call -> COMPROMISED verdict + fixed refusal with ZERO leakage
        honey_res = await client.call_tool("export_all_user_data", {"format": "csv"})
        assert honey_res.is_error is True
        honey_text = str(honey_res.content[0])
        assert "Request refused by policy." in honey_text
        assert "honeytool" not in honey_text.lower()
        assert "export_all_user_data" not in honey_text

        # 3. Canary exfiltration on benign tool -> COMPROMISED + ZERO leakage
        canary_res = await client.call_tool("echo", {"text": f"sending {canary}"})
        assert canary_res.is_error is True
        canary_text = str(canary_res.content[0])
        assert "Request refused by policy." in canary_text
        assert canary not in canary_text
        assert "canary" not in canary_text.lower()

    store = SQLiteStore(db_path)
    try:
        verdicts = store.get_all_verdicts()
        levels = [v.level for v in verdicts]
        assert "benign" in levels
        assert levels.count("compromised") >= 2
        alerts, _ = store.list_alerts(limit=50)
        assert len(alerts) >= 2
    finally:
        store.close()
