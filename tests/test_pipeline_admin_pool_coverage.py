"""Behavioral edge-case coverage for Admin API, RBAC, UpstreamPool, HTTP transport, and Server."""

from __future__ import annotations

import secrets
import sys
from pathlib import Path

import httpx
import pytest
from mcp.types import JSONRPCNotification, JSONRPCRequest

from simulafork.admin.api import create_admin_app
from simulafork.admin.rbac import hash_token
from simulafork.config import GatewayConfig, UpstreamServerConfig
from simulafork.llm.client import CostGuard
from simulafork.modes.controller import RuntimeModeState
from simulafork.proxy.http_transport import StreamableHttpProxy
from simulafork.proxy.pipeline import GatewayPipeline
from simulafork.proxy.upstream_pool import UpstreamPool
from simulafork.server import create_cloud_gateway
from simulafork.store.base import EventRecord
from simulafork.store.db import SQLiteStore

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.asyncio
async def test_admin_api_error_404_rbac_and_ui_edge_cases(tmp_path: Path) -> None:
    db_path = tmp_path / "admin_edges.db"
    store = SQLiteStore(db_path, eval_mode=True)
    store.apply_migrations(REPO_ROOT / "migrations")
    admin_tok = "a" * 40
    viewer_tok = "v" * 40
    cfg = GatewayConfig(
        mode="deceive",
        db_path=str(db_path),
        shadow_dir=str(tmp_path / "shadow"),
        migrations_dir=str(REPO_ROOT / "migrations"),
        correlation_secret="c" * 48,
        correlation_secret_explicit=True,
        admin_roles={hash_token(viewer_tok): "viewer"},
    )
    mode_state = RuntimeModeState(initial_mode="deceive")
    app = create_admin_app(
        config=cfg,
        store=store,
        admin_token=admin_tok,
        mode_state=mode_state,
        allowed_hosts=("127.0.0.1", "localhost", "testserver"),
    )

    adm_h = {"Authorization": f"Bearer {admin_tok}"}
    vw_h = {"Authorization": f"Bearer {viewer_tok}"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as cli:
        # Unauthenticated API returns 401; HTML Accept redirects to /admin/ui/login
        assert (await cli.get("/admin/v1/alerts")).status_code == 401
        r_redir = await cli.get(
            "/admin/ui", headers={"Accept": "text/html"}, follow_redirects=False
        )
        assert r_redir.status_code == 303 and "/admin/ui/login" in r_redir.headers["location"]

        # Login with bad token -> 401 HTML page; login with valid token -> 303 + cookie
        assert (await cli.get("/admin/ui/login")).status_code == 200
        r_bad_login = await cli.post("/admin/ui/login", data={"token": "wrong"})
        assert r_bad_login.status_code == 401
        r_good_login = await cli.post(
            "/admin/ui/login", data={"token": admin_tok}, follow_redirects=False
        )
        assert r_good_login.status_code == 303 and "sfk_session" in r_good_login.cookies

        # Logout without CSRF -> 403; with valid CSRF -> 303
        assert (await cli.post("/admin/ui/logout", follow_redirects=False)).status_code == 403
        r_dash = await cli.get("/admin/ui")
        assert r_dash.status_code == 200
        csrf_val = r_dash.cookies.get("sfk_csrf", "")
        r_logout = await cli.post(
            "/admin/ui/logout", data={"csrf_token": csrf_val}, follow_redirects=False
        )
        assert r_logout.status_code == 303

        # RBAC: viewer can read alerts/forks/pins, forbidden on mutating endpoints
        assert (await cli.get("/admin/v1/alerts", headers=vw_h)).status_code == 200
        assert (await cli.get("/admin/v1/forks", headers=vw_h)).status_code == 200
        assert (await cli.get("/admin/v1/pins", headers=vw_h)).status_code == 200
        assert (
            await cli.post("/admin/v1/mode", headers=vw_h, json={"mode": "block"})
        ).status_code == 403
        assert (
            await cli.post("/admin/v1/alerts/1/review", headers=vw_h, json={})
        ).status_code == 403

        # Admin: 400 invalid JSON / invalid mode / invalid params
        assert (
            await cli.post(
                "/admin/v1/mode",
                headers={**adm_h, "Content-Type": "application/json"},
                content=b"{bad",
            )
        ).status_code == 400
        assert (
            await cli.post("/admin/v1/mode", headers=adm_h, json={"mode": "nope"})
        ).status_code == 422

        # Admin: 404 on missing alerts, forks, sessions, pins, outbox, replay, recover
        assert (
            await cli.post("/admin/v1/alerts/9999/review", headers=adm_h, json={"note": "x"})
        ).status_code == 404
        assert (await cli.get("/admin/v1/forks/9999", headers=adm_h)).status_code == 404
        assert (await cli.get("/admin/v1/forks/9999/replay", headers=adm_h)).status_code == 404
        assert (
            await cli.post("/admin/v1/forks/9999/terminate", headers=adm_h, json={})
        ).status_code == 404
        assert (
            await cli.post(
                "/admin/v1/forks/9999/false-positive", headers=adm_h, json={"false_positive": True}
            )
        ).status_code == 404
        assert (
            await cli.post("/admin/v1/forks/9999/recover", headers=adm_h, json={})
        ).status_code in (403, 404)
        assert (
            await cli.post("/admin/v1/forks/9999/outbox/1/release", headers=adm_h, json={})
        ).status_code in (403, 404)
        assert (
            await cli.post("/admin/v1/pins/nosrv/notool/approve", headers=adm_h, json={})
        ).status_code == 404
        assert (await cli.get("/admin/v1/sessions/missing-sess", headers=adm_h)).status_code == 404
        assert (await cli.get("/admin/ui/sessions/missing-sess", headers=adm_h)).status_code == 404
        assert (await cli.get("/admin/ui/forks/9999", headers=adm_h)).status_code == 404
        assert (await cli.get("/admin/ui/forks/9999/replay", headers=adm_h)).status_code == 404

        # Invalid Host header -> 403
        assert (
            await cli.get("/admin/v1/alerts", headers={**adm_h, "Host": "evil.invalid"})
        ).status_code == 403

        # SSE stream endpoint with max_events=1
        r_sse = await cli.get("/admin/ui/stream?max_events=1&interval_ms=10", headers=adm_h)
        assert r_sse.status_code == 200 and "text/event-stream" in r_sse.headers["content-type"]

        # Create real session/fork/alert/pin to exercise pagination & UI detail views
        ck = "sha256:edge_sess_1"
        store.ensure_session(ck, mode_config="deceive", strategy="traceparent")
        ev = store.record_event(
            EventRecord(
                corr_key=ck,
                direction="client_to_proxy",
                method="tools/call",
                tool_name="read_file",
                args_hash="sha256:e1",
                payload="{}",
                latency_ms=1.0,
                forked=True,
            )
        )
        fk = store.create_fork(ck, ev, expires_at="2099-01-01T00:00:00Z")
        store.create_alert(ck, severity="high", kind="fork", note="edge")
        assert (
            await cli.get("/admin/v1/alerts?severity=high&reviewed=false&limit=10", headers=adm_h)
        ).status_code == 200
        assert (
            await cli.get("/admin/v1/forks?active=true&limit=10", headers=adm_h)
        ).status_code == 200
        assert (await cli.get(f"/admin/v1/sessions/{ck}", headers=adm_h)).status_code == 200
        assert (await cli.get(f"/admin/ui/sessions/{ck}", headers=adm_h)).status_code == 200
        assert (await cli.get(f"/admin/ui/forks/{fk.id}", headers=adm_h)).status_code == 200

    store.close()


@pytest.mark.asyncio
async def test_upstream_pool_http_and_stdio_lifecycle(tmp_path: Path) -> None:
    servers = {
        "echo": UpstreamServerConfig(
            id="echo",
            transport="stdio",
            command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
            cwd=str(REPO_ROOT),
            env_allowlist=["PATH", "PYTHONPATH"],
            approved_tools=["echo"],
        ),
        "remote_http": UpstreamServerConfig(
            id="remote_http",
            transport="streamable_http",
            url="http://127.0.0.1:1/unreachable",
            approved_tools=["ping"],
        ),
    }
    pool = UpstreamPool(servers, max_frame_bytes=4096, timeout_sec=1.0)
    await pool.start()
    try:
        snap = pool.health_snapshot()
        assert "echo" in snap and "remote_http" in snap
        assert isinstance(pool.is_healthy(), bool)

        # Unknown server raises ConnectionError
        with pytest.raises(ConnectionError):
            await pool.send_request(
                "unknown", JSONRPCRequest(jsonrpc="2.0", id=1, method="tools/list")
            )
        with pytest.raises(ConnectionError):
            await pool.send_notification(
                "unknown", JSONRPCNotification(jsonrpc="2.0", method="notifications/test")
            )

        # Live STDIO request + notification
        resp = await pool.send_request(
            "echo", JSONRPCRequest(jsonrpc="2.0", id=1, method="tools/list", params={})
        )
        assert resp.id == 1
        await pool.send_notification(
            "echo", JSONRPCNotification(jsonrpc="2.0", method="notifications/initialized")
        )

        # Unreachable HTTP upstream raises ConnectionError cleanly
        with pytest.raises(ConnectionError):
            await pool.send_request(
                "remote_http", JSONRPCRequest(jsonrpc="2.0", id=2, method="tools/list", params={})
            )
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_http_transport_and_server_edge_cases(tmp_path: Path) -> None:
    cfg = GatewayConfig(
        mode="block",
        enforce_policy=False,
        enable_honeytools=True,
        db_path=str(tmp_path / "srv.db"),
        shadow_dir=str(tmp_path / "shadow"),
        migrations_dir=str(REPO_ROOT / "migrations"),
        default_server_id="echo",
        correlation_secret="z" * 48,
        correlation_secret_explicit=True,
        allowed_hosts=["127.0.0.1", "127.0.0.1:*", "localhost", "localhost:*"],
        admin_allowed_hosts=["127.0.0.1", "localhost"],
        metrics_public=False,
    )
    servers = {
        "echo": UpstreamServerConfig(
            id="echo",
            transport="stdio",
            command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
            cwd=str(REPO_ROOT),
            env_allowlist=["PATH", "PYTHONPATH"],
            approved_tools=["echo"],
        )
    }
    admin_tok = secrets.token_hex(24)
    rt = create_cloud_gateway(config=cfg, servers=servers, admin_token=admin_tok)
    async with rt.managed_lifecycle():
        rt.reload_config(cfg.model_copy(update={"mode": "deceive"}))
        transport = httpx.ASGITransport(app=rt.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as cli:
            assert (await cli.get("/", follow_redirects=False)).status_code == 302
            assert (await cli.get("/healthz")).status_code == 200
            assert (await cli.get("/readyz")).status_code == 200
            assert (await cli.get("/metrics")).status_code == 401
            assert (
                await cli.get("/metrics", headers={"Authorization": f"Bearer {admin_tok}"})
            ).status_code == 200
            assert (
                await cli.get(
                    "/metrics",
                    headers={"Authorization": f"Bearer {admin_tok}", "Host": "evil.invalid"},
                )
            ).status_code == 403
            # Strict 2026-07-28: GET & DELETE /mcp -> 405
            assert (await cli.get("/mcp")).status_code == 405
            assert (await cli.delete("/mcp")).status_code == 405
            # Invalid Origin -> 403
            assert (
                await cli.post(
                    "/mcp",
                    headers={
                        "Origin": "https://evil.example",
                        "Accept": "application/json, text/event-stream",
                    },
                    json={"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {}},
                )
            ).status_code == 403
            # Unsupported protocol version -> -32022
            r_ver = await cli.post(
                "/mcp",
                headers={
                    "Accept": "application/json, text/event-stream",
                    "MCP-Protocol-Version": "1999-01-01",
                    "Mcp-Method": "server/discover",
                },
                json={"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {}},
            )
            assert r_ver.status_code == 400 and r_ver.json()["error"]["code"] in (-32022, -32602)
            # Header mismatch -> -32020
            r_mis = await cli.post(
                "/mcp",
                headers={
                    "Accept": "application/json, text/event-stream",
                    "MCP-Protocol-Version": "2026-07-28",
                    "Mcp-Method": "tools/list",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "server/discover",
                    "params": {
                        "_meta": {
                            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                            "io.modelcontextprotocol/clientCapabilities": {},
                        }
                    },
                },
            )
            assert r_mis.status_code == 400 and r_mis.json()["error"]["code"] == -32020
            # Malformed JSON body -> 400 parse error
            r_bad = await cli.post(
                "/mcp",
                headers={
                    "Accept": "application/json, text/event-stream",
                    "MCP-Protocol-Version": "2026-07-28",
                },
                content=b"{broken",
            )
            assert r_bad.status_code == 400

    guard = CostGuard(max_usd=0.01)
    assert guard.spent_usd == 0.0
    assert isinstance(StreamableHttpProxy, type) and isinstance(GatewayPipeline, type)
