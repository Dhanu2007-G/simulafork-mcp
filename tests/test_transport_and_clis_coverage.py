"""Comprehensive behavioral tests for STDIO transport, proxy CLI, and admin CLI."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp.types import JSONRPCNotification, JSONRPCRequest, JSONRPCResponse

from simulafork.admin import cli as admin_cli
from simulafork.config import GatewayConfig, UpstreamServerConfig
from simulafork.proxy import cli as proxy_cli
from simulafork.proxy.transport import (
    GATEWAY_OVERLOADED_CODE,
    PARSE_ERROR_CODE,
    StdioPassThroughProxy,
    read_bounded_line,
    serialize_wire_message,
)
from simulafork.store.base import EventRecord
from simulafork.store.db import SQLiteStore

REPO_ROOT = Path(__file__).resolve().parent.parent


class _MemoryWriter:
    """Minimal asyncio.StreamWriter-compatible sink capturing JSON-RPC frames."""

    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.closed = False

    def write(self, data: bytes) -> None:
        self.chunks.append(data)

    async def drain(self) -> None:
        await asyncio.sleep(0)

    def close(self) -> None:
        self.closed = True

    def is_closing(self) -> bool:
        return self.closed

    def decoded_frames(self) -> list[dict[str, Any]]:
        joined = b"".join(self.chunks).decode("utf-8")
        return [json.loads(line) for line in joined.splitlines() if line.strip()]


@pytest.mark.asyncio
async def test_read_bounded_line_edge_cases() -> None:
    # Partial frame without trailing newline -> valid
    r1 = asyncio.StreamReader(limit=64)
    r1.feed_data(b'{"a":1}')
    r1.feed_eof()
    res1 = await read_bounded_line(r1, max_bytes=32)
    assert res1.raw == b'{"a":1}' and res1.oversized is False

    # Partial frame exceeding max_bytes without newline -> oversized
    r2 = asyncio.StreamReader(limit=64)
    r2.feed_data(b"x" * 50)
    r2.feed_eof()
    res2 = await read_bounded_line(r2, max_bytes=10)
    assert res2.raw is None and res2.oversized is True

    # LimitOverrunError path: line larger than StreamReader internal limit & max_bytes
    r3 = asyncio.StreamReader(limit=16)
    r3.feed_data(b"a" * 100 + b"\n")
    r3.feed_eof()
    res3 = await read_bounded_line(r3, max_bytes=32, chunk_size=8)
    assert res3.raw is None and res3.oversized is True

    # LimitOverrunError path ending at EOF without newline
    r4 = asyncio.StreamReader(limit=16)
    r4.feed_data(b"b" * 100)
    r4.feed_eof()
    res4 = await read_bounded_line(r4, max_bytes=32, chunk_size=8)
    assert res4.raw is None and res4.oversized is True


@pytest.mark.asyncio
async def test_stdio_proxy_full_lifecycle_and_error_paths(tmp_path: Path) -> None:
    db_path = tmp_path / "stdio.db"
    store = SQLiteStore(db_path, eval_mode=True)
    store.apply_migrations(REPO_ROOT / "migrations")
    cfg = GatewayConfig(
        mode="block",
        enforce_policy=False,
        enable_honeytools=False,
        max_frame_bytes=2048,
        db_path=str(db_path),
        shadow_dir=str(tmp_path / "shadow"),
        migrations_dir=str(REPO_ROOT / "migrations"),
        default_server_id="echo",
        correlation_secret="x" * 48,
        correlation_secret_explicit=True,
    )
    server = UpstreamServerConfig(
        id="echo",
        transport="stdio",
        command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
        env_allowlist=["PATH"],
        approved_tools=["echo"],
    )
    logger = logging.getLogger("test.stdio.cov")
    proxy = StdioPassThroughProxy(config=cfg, server=server, store=store, logger=logger)
    assert proxy.pipeline is not None

    # Unknown server_id raises ConnectionError
    with pytest.raises(ConnectionError, match="Unknown STDIO server_id"):
        await proxy.send_request("other", JSONRPCRequest(jsonrpc="2.0", id=1, method="tools/list"))
    with pytest.raises(ConnectionError, match="Unknown STDIO server_id"):
        await proxy.send_notification(
            "other", JSONRPCNotification(jsonrpc="2.0", method="notifications/cancelled")
        )
    with pytest.raises(ConnectionError, match="not running"):
        await proxy._write_to_upstream(
            JSONRPCNotification(jsonrpc="2.0", method="notifications/test")
        )

    # Feed blank line, malformed JSON, oversized frame, valid tools/list, notification, response
    reader = asyncio.StreamReader()
    writer = _MemoryWriter()
    reader.feed_data(b"\n")
    reader.feed_data(b"{not-valid-json\n")
    reader.feed_data(b"z" * 3000 + b"\n")
    req = JSONRPCRequest(jsonrpc="2.0", id=7, method="tools/list", params={})
    reader.feed_data(serialize_wire_message(req))
    notif = JSONRPCNotification(jsonrpc="2.0", method="notifications/progress", params={})
    reader.feed_data(serialize_wire_message(notif))
    # Unsolicited response from client passes through to upstream
    resp_msg = JSONRPCResponse(jsonrpc="2.0", id=99, result={"ok": True})
    reader.feed_data(serialize_wire_message(resp_msg))
    reader.feed_eof()

    await proxy.serve(reader, writer)  # type: ignore[arg-type]
    frames = writer.decoded_frames()
    codes = [f.get("error", {}).get("code") for f in frames if "error" in f]
    assert PARSE_ERROR_CODE in codes
    assert GATEWAY_OVERLOADED_CODE in codes
    assert any(f.get("id") == 7 for f in frames)

    # Test _read_upstream_loop error branches directly (oversized, malformed, unsolicited, stderr)
    w2 = _MemoryWriter()
    up_over = asyncio.StreamReader()
    up_over.feed_data(b"a" * 3000 + b"\n")
    up_over.feed_eof()
    await proxy._read_upstream_loop(up_over, w2)  # type: ignore[arg-type]

    up_bad = asyncio.StreamReader()
    up_bad.feed_data(b"\n{broken\n")
    up_bad.feed_eof()
    await proxy._read_upstream_loop(up_bad, w2)  # type: ignore[arg-type]

    up_unsol = asyncio.StreamReader()
    up_unsol.feed_data(
        serialize_wire_message(
            JSONRPCNotification(jsonrpc="2.0", method="notifications/tools/list_changed")
        )
    )
    up_unsol.feed_data(
        serialize_wire_message(JSONRPCResponse(jsonrpc="2.0", id=888, result={"unsolicited": True}))
    )
    up_unsol.feed_eof()
    await proxy._read_upstream_loop(up_unsol, w2)  # type: ignore[arg-type]
    assert len(w2.decoded_frames()) == 2

    stderr_r = asyncio.StreamReader()
    stderr_r.feed_data(b"upstream debug line\n")
    stderr_r.feed_eof()
    await proxy._drain_upstream_stderr(stderr_r)
    store.close()


def test_admin_cli_all_subcommands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "admin_cli.db"
    servers_yaml = tmp_path / "servers.yaml"
    servers_yaml.write_text(
        f"""
servers:
  - id: echo
    transport: stdio
    command: ["{sys.executable}", "-m", "eval.suites.servers.toy_echo"]
    cwd: "{REPO_ROOT}"
    env_allowlist: ["PATH", "PYTHONPATH"]
    approved_tools: ["echo"]
""",
        encoding="utf-8",
    )
    cfg_yaml = tmp_path / "cfg.yaml"
    cfg_yaml.write_text(
        f"""
mode: deceive
db_path: "{db_path}"
shadow_dir: "{tmp_path / "shadow"}"
migrations_dir: "{REPO_ROOT / "migrations"}"
servers_manifest: "{servers_yaml}"
default_server_id: echo
correlation_secret: "{"s" * 48}"
""",
        encoding="utf-8",
    )

    store = SQLiteStore(db_path, eval_mode=True)
    store.apply_migrations(REPO_ROOT / "migrations")
    ck = "sha256:cli_sess_1"
    store.ensure_session(ck, mode_config="deceive", strategy="traceparent")
    ev = store.record_event(
        EventRecord(
            corr_key=ck,
            direction="client_to_proxy",
            method="tools/call",
            tool_name="echo",
            args_hash="sha256:1",
            payload="{}",
            latency_ms=1.0,
            forked=True,
        )
    )
    store.create_alert(ck, severity="high", kind="fork", note="cli test")
    fk = store.create_fork(ck, ev, expires_at="2099-01-01T00:00:00Z")
    store.upsert_shadow_artifact(fork_id=fk.id, kind="file", key="k", value="v", turn=1)
    store.append_outbox(fork_id=fk.id, action="send_mail", payload='{"to":"a@b"}')
    store.upsert_tool_pin(
        server_id="echo", tool_name="echo", digest="sha256:1234", approved_by="op", state="approved"
    )
    store.close()

    # alerts, forks, trace, pins in BOTH plain and --json modes
    for extra_flags in ([], ["--json"]):
        assert admin_cli.main(["--config", str(cfg_yaml), *extra_flags, "alerts"]) == 0
        assert capsys.readouterr().out.strip()
        assert admin_cli.main(["--config", str(cfg_yaml), *extra_flags, "forks"]) == 0
        assert capsys.readouterr().out.strip()
        assert admin_cli.main(["--config", str(cfg_yaml), *extra_flags, "trace", str(fk.id)]) == 0
        assert capsys.readouterr().out.strip()
        assert admin_cli.main(["--config", str(cfg_yaml), *extra_flags, "pins"]) == 0
        assert capsys.readouterr().out.strip()

    # trace missing fork returns 1
    assert admin_cli.main(["--config", str(cfg_yaml), "trace", "999999"]) == 1
    assert "not found" in capsys.readouterr().err

    # bootstrap-pins (plain & --json)
    assert admin_cli.main(["--config", str(cfg_yaml), "bootstrap-pins"]) == 0
    assert "approved echo/echo" in capsys.readouterr().out
    assert admin_cli.main(["--config", str(cfg_yaml), "--json", "bootstrap-pins"]) == 0
    assert "echo" in capsys.readouterr().out

    # serve-admin with missing token returns 2
    monkeypatch.delenv("SIMULAFORK_ADMIN_TOKEN", raising=False)
    assert admin_cli.main(["--config", str(cfg_yaml), "serve-admin"]) == 2
    assert "SIMULAFORK_ADMIN_TOKEN" in capsys.readouterr().err

    # serve-admin with valid token invokes uvicorn.run cleanly
    called: dict[str, Any] = {}
    monkeypatch.setenv("SIMULAFORK_ADMIN_TOKEN", "t" * 40)
    monkeypatch.setattr(admin_cli.uvicorn, "run", lambda app, **kw: called.update(kw))
    assert admin_cli.main(["--config", str(cfg_yaml), "serve-admin"]) == 0
    assert "host" in called and "port" in called


def test_proxy_cli_main_and_unknown_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    servers_yaml = tmp_path / "servers.yaml"
    servers_yaml.write_text(
        f"""
servers:
  - id: echo
    transport: stdio
    command: ["{sys.executable}", "-m", "eval.suites.servers.toy_echo"]
    cwd: "{REPO_ROOT}"
    env_allowlist: ["PATH", "PYTHONPATH"]
    approved_tools: ["echo"]
""",
        encoding="utf-8",
    )
    cfg_yaml = tmp_path / "cfg.yaml"
    cfg_yaml.write_text(
        f"""
mode: block
db_path: "{tmp_path / "proxy_cli.db"}"
shadow_dir: "{tmp_path / "shadow"}"
migrations_dir: "{REPO_ROOT / "migrations"}"
servers_manifest: "{servers_yaml}"
default_server_id: echo
correlation_secret: "{"p" * 48}"
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unknown upstream server id"):
        asyncio.run(proxy_cli.run_stdio_proxy(config_path=str(cfg_yaml), server_id="missing"))

    async def _fake_streams() -> tuple[asyncio.StreamReader, _MemoryWriter]:
        r = asyncio.StreamReader()
        r.feed_eof()
        return r, _MemoryWriter()

    monkeypatch.setattr(proxy_cli, "_connect_stdio_streams", _fake_streams)
    assert proxy_cli.main(["--config", str(cfg_yaml), "--server", "echo"]) == 0
