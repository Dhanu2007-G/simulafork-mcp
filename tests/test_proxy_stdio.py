"""Integration, security, and robustness tests for the STDIO pass-through MCP proxy."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import mcp
import pytest
from mcp.client.stdio import StdioServerParameters

from simulafork.policy.pinning import PinState, compute_tool_pin_digest
from simulafork.store.db import SQLiteStore

REPO_ROOT = Path(__file__).resolve().parent.parent
VALID_TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
MODERN_META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientInfo": {"name": "test-client", "version": "0.1.0"},
    "io.modelcontextprotocol/clientCapabilities": {},
}


def _write_proxy_configs(
    tmp_path: Path,
    *,
    upstream_command: list[str],
    env_allowlist: list[str] | None = None,
    max_frame_bytes: int = 1_048_576,
    upstream_timeout_sec: float = 10.0,
) -> tuple[Path, Path]:
    db_path = tmp_path / "proxy.db"
    servers_path = tmp_path / "servers.yaml"
    allowlist = env_allowlist if env_allowlist is not None else ["PATH"]
    servers_payload = {
        "servers": [
            {
                "id": "test-upstream",
                "transport": "stdio",
                "command": upstream_command,
                "env_allowlist": allowlist,
                "approved_tools": ["echo", "add"],
            }
        ]
    }
    servers_path.write_text(json.dumps(servers_payload), encoding="utf-8")

    cfg_path = tmp_path / "default.yaml"
    cfg_payload = {
        "mode": "block",
        "db_path": str(db_path),
        "migrations_dir": str(REPO_ROOT / "migrations"),
        "servers_manifest": str(servers_path),
        "default_server_id": "test-upstream",
        "log_level": "INFO",
        "eval_mode": False,
        "max_frame_bytes": max_frame_bytes,
        "upstream_timeout_sec": upstream_timeout_sec,
    }
    cfg_path.write_text(json.dumps(cfg_payload), encoding="utf-8")
    return cfg_path, db_path


async def test_passthrough_benign_client_and_logging(tmp_path: Path) -> None:
    cfg_path, db_path = _write_proxy_configs(
        tmp_path,
        upstream_command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
    )
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "simulafork.proxy.cli", "--config", str(cfg_path)],
        cwd=str(REPO_ROOT),
    )
    async with mcp.Client(params) as client:
        tools_res = await client.list_tools()
        names = sorted(t.name for t in tools_res.tools)
        assert names == ["add", "echo"]

        echo_res = await client.call_tool(
            "echo",
            {"text": "hello-simulafork"},
            meta={"traceparent": VALID_TRACEPARENT},
        )
        assert not echo_res.is_error
        assert "hello-simulafork" in str(echo_res.content[0])

        add_res = await client.call_tool(
            "add",
            {"a": 19, "b": 23},
            meta={"traceparent": VALID_TRACEPARENT},
        )
        assert not add_res.is_error
        assert "42" in str(add_res.content[0])

    store = SQLiteStore(db_path)
    try:
        all_events = store.get_all_events()
        methods = [e.method for e in all_events]
        assert "tools/list" in methods
        assert "tools/call" in methods
        tool_calls = [e for e in all_events if e.method == "tools/call"]
        assert len(tool_calls) >= 4  # 2 requests + 2 responses
        assert any(e.tool_name == "echo" and e.args_hash for e in tool_calls)
        assert any(e.latency_ms is not None and e.latency_ms >= 0 for e in tool_calls)
    finally:
        store.close()


async def test_child_env_is_allowlisted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SECURITY.md §3: child STDIO server must never inherit unapproved host env vars."""
    env_server = tmp_path / "env_probe_server.py"
    env_server.write_text(
        "import os\n"
        "from mcp.server import MCPServer\n"
        "srv = MCPServer('env-probe')\n"
        "@srv.tool()\n"
        "def list_env_keys() -> str:\n"
        "    return ','.join(sorted(os.environ.keys()))\n"
        "srv.run(transport='stdio')\n",
        encoding="utf-8",
    )
    cfg_path, _ = _write_proxy_configs(
        tmp_path,
        upstream_command=[sys.executable, str(env_server)],
        env_allowlist=["PATH", "SIMULAFORK_TEST_ALLOWED"],
    )
    monkeypatch.setenv("SIMULAFORK_TEST_ALLOWED", "visible")
    monkeypatch.setenv("SIMULAFORK_TEST_HOST_SECRET", "must-never-leak")

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "simulafork.proxy.cli", "--config", str(cfg_path)],
        env=dict(os.environ),
        cwd=str(REPO_ROOT),
    )
    async with mcp.Client(params) as client:
        res = await client.call_tool("list_env_keys", {})
        keys_text = str(res.content[0])
        assert "SIMULAFORK_TEST_ALLOWED" in keys_text
        assert "SIMULAFORK_TEST_HOST_SECRET" not in keys_text


async def test_oversized_frame_rejected_not_crash(tmp_path: Path) -> None:
    """TESTING.md §4: oversized frame returns -32043 and proxy remains healthy."""
    cfg_path, db_path = _write_proxy_configs(
        tmp_path,
        upstream_command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
        max_frame_bytes=512,
    )
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "simulafork.proxy.cli",
        "--config",
        str(cfg_path),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(REPO_ROOT),
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        huge = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "echo", "arguments": {"text": "A" * 1024}},
            }
        )
        proc.stdin.write((huge + "\n").encode("utf-8"))
        await proc.stdin.drain()

        line1 = await asyncio.wait_for(proc.stdout.readline(), timeout=10.0)
        msg1 = json.loads(line1.decode("utf-8"))
        assert msg1["error"]["code"] == -32043

        # Proxy must still serve a normal request right after
        ok_req = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "add",
                    "arguments": {"a": 2, "b": 3},
                    "_meta": MODERN_META,
                },
            }
        )
        proc.stdin.write((ok_req + "\n").encode("utf-8"))
        await proc.stdin.drain()

        line2 = await asyncio.wait_for(proc.stdout.readline(), timeout=10.0)
        msg2 = json.loads(line2.decode("utf-8"))
        assert msg2["id"] == 2
        assert "result" in msg2

        proc.stdin.close()
        await asyncio.wait_for(proc.wait(), timeout=10.0)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()

    store = SQLiteStore(db_path)
    try:
        errors = [e for e in store.get_all_events() if e.error is not None]
        assert any("GATEWAY_OVERLOADED" in (e.error or "") for e in errors)
    finally:
        store.close()


async def test_malformed_frame_rejected_not_crash(tmp_path: Path) -> None:
    cfg_path, _ = _write_proxy_configs(
        tmp_path,
        upstream_command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
    )
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "simulafork.proxy.cli",
        "--config",
        str(cfg_path),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(REPO_ROOT),
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        proc.stdin.write(b"{not-valid-json\n")
        await proc.stdin.drain()
        line = await asyncio.wait_for(proc.stdout.readline(), timeout=10.0)
        msg = json.loads(line.decode("utf-8"))
        assert msg["error"]["code"] == -32700
        proc.stdin.close()
        await asyncio.wait_for(proc.wait(), timeout=10.0)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def test_upstream_timeout_returns_error_and_logs(tmp_path: Path) -> None:
    """TESTING.md §4: slow upstream returns -32042 and logs the timeout."""
    slow_server = tmp_path / "slow_server.py"
    slow_server.write_text(
        "import time\n"
        "from mcp.server import MCPServer\n"
        "srv = MCPServer('slow')\n"
        "@srv.tool()\n"
        "def hang() -> str:\n"
        "    time.sleep(5)\n"
        "    return 'late'\n"
        "srv.run(transport='stdio')\n",
        encoding="utf-8",
    )
    cfg_path, db_path = _write_proxy_configs(
        tmp_path,
        upstream_command=[sys.executable, str(slow_server)],
        upstream_timeout_sec=0.4,
    )
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "simulafork.proxy.cli",
        "--config",
        str(cfg_path),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(REPO_ROOT),
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        req = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "hang", "arguments": {}, "_meta": MODERN_META},
            }
        )
        proc.stdin.write((req + "\n").encode("utf-8"))
        await proc.stdin.drain()
        line = await asyncio.wait_for(proc.stdout.readline(), timeout=10.0)
        msg = json.loads(line.decode("utf-8"))
        assert msg["id"] == 9
        assert msg["error"]["code"] == -32042
        proc.stdin.close()
        await asyncio.wait_for(proc.wait(), timeout=10.0)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()

    store = SQLiteStore(db_path)
    try:
        errors = [e for e in store.get_all_events() if e.error is not None]
        assert any("UPSTREAM_UNAVAILABLE" in (e.error or "") for e in errors)
    finally:
        store.close()


async def test_stdout_contains_only_protocol_frames(tmp_path: Path) -> None:
    """TESTING.md §4: proxy stdout carries only JSON-RPC frames; logs go to stderr."""
    cfg_path, _ = _write_proxy_configs(
        tmp_path,
        upstream_command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
    )
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "simulafork.proxy.cli",
        "--config",
        str(cfg_path),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(REPO_ROOT),
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    try:
        req = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/list",
                "params": {
                    "_meta": MODERN_META,
                },
            }
        )
        proc.stdin.write((req + "\n").encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=10.0)
        stdout_lines = [ln for ln in stdout_bytes.decode("utf-8").splitlines() if ln.strip()]
        assert len(stdout_lines) >= 1
        for ln in stdout_lines:
            parsed = json.loads(ln)
            assert parsed.get("jsonrpc") == "2.0"

        stderr_lines = [ln for ln in stderr_bytes.decode("utf-8").splitlines() if ln.strip()]
        assert len(stderr_lines) >= 1
        # Proxy stderr logs are valid structured JSON
        assert any(json.loads(ln).get("logger") == "simulafork" for ln in stderr_lines)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def test_direct_tools_call_without_prior_tools_list_enforces_schema(tmp_path: Path) -> None:
    """Direct tools/call without tools/list must load persisted schema or fail closed."""
    servers_path = tmp_path / "servers.yaml"
    servers_path.write_text(
        json.dumps(
            {
                "servers": [
                    {
                        "id": "policy-srv",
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
    db_path = tmp_path / "direct_schema.db"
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
                "log_level": "WARNING",
                "eval_mode": False,
            }
        ),
        encoding="utf-8",
    )

    from eval.suites.servers.toy_echo import server as toy_server

    store = SQLiteStore(db_path)
    try:
        store.apply_migrations(REPO_ROOT / "migrations")
        for tool in toy_server._tool_manager.list_tools():
            wire = {
                "name": tool.name,
                "description": tool.description or "",
                "inputSchema": tool.parameters,
                "annotations": {},
            }
            schema_json = json.dumps(tool.parameters) if tool.name == "echo" else None
            store.upsert_tool_pin(
                server_id="policy-srv",
                tool_name=tool.name,
                digest=compute_tool_pin_digest("policy-srv", wire),
                approved_by="test-operator",
                state=PinState.APPROVED.value,
                input_schema_json=schema_json,
            )
    finally:
        store.close()

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "simulafork.proxy.cli", "--config", str(cfg_path)],
        cwd=str(REPO_ROOT),
    )
    async with mcp.Client(params) as client:
        # 1. Extra arg on 'echo' must be blocked using persisted input_schema_json (no tools/list!)
        bad_extra = await client.call_tool("echo", {"text": "x", "extra": "smuggled"})
        assert bad_extra.is_error is True
        assert "Request refused by policy." in str(bad_extra.content[0])

        # 2. 'add' lacks persisted schema and no tools/list ran -> fail closed
        missing_schema = await client.call_tool("add", {"a": 1, "b": 2})
        assert missing_schema.is_error is True
        assert "Request refused by policy." in str(missing_schema.content[0])

        # Verify no tools/list occurred yet, then confirm valid 'echo' call passes
        store_mid = SQLiteStore(db_path)
        try:
            assert not any(e.method == "tools/list" for e in store_mid.get_all_events())
        finally:
            store_mid.close()

        ok = await client.call_tool("echo", {"text": "direct-ok"})
        assert not ok.is_error
