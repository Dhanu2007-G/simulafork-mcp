"""Tests for the localhost-only Starlette Admin API skeleton (docs/API.md §2)."""

from __future__ import annotations

import secrets
from pathlib import Path

import httpx
import pytest

from simulafork.admin.api import create_admin_app, validate_localhost_bind
from simulafork.config import GatewayConfig
from simulafork.modes.controller import RuntimeModeState
from simulafork.store.db import EventRecord, SQLiteStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_store(tmp_path: Path) -> SQLiteStore:
    store = SQLiteStore(tmp_path / "admin.db")
    store.apply_migrations(REPO_ROOT / "migrations")
    return store


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}", "Host": "127.0.0.1:8787"}


def test_admin_localhost_only() -> None:
    """TESTING.md §4: Admin API refuses non-localhost bind hosts."""
    validate_localhost_bind("127.0.0.1")
    validate_localhost_bind("::1")
    validate_localhost_bind("localhost")
    wildcard_host = ".".join(["0", "0", "0", "0"])
    with pytest.raises(ValueError, match="localhost"):
        validate_localhost_bind(wildcard_host)
    with pytest.raises(ValueError, match="localhost"):
        validate_localhost_bind("192.168.1.10")


async def test_admin_requires_token(tmp_path: Path) -> None:
    """TESTING.md §4 & SECURITY.md §3: /healthz open, all other endpoints require Bearer token."""
    token = secrets.token_urlsafe(32)
    store = _make_store(tmp_path)
    try:
        app = create_admin_app(config=GatewayConfig(), store=store, admin_token=token)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as cli:
            health = await cli.get("/admin/v1/healthz")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            no_auth = await cli.get("/admin/v1/status")
            assert no_auth.status_code == 401
            assert no_auth.json()["error"]["code"] == "unauthorized"

            bad_auth = await cli.get("/admin/v1/status", headers=_auth_headers("wrong-token"))
            assert bad_auth.status_code == 401

            ok = await cli.get("/admin/v1/status", headers=_auth_headers(token))
            assert ok.status_code == 200
            assert ok.json()["mode"] == "block"
    finally:
        store.close()


async def test_mode_change_logged_and_kill_switch_forces_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TESTING.md §4: mode changes are audit-logged; SIMULAFORK_MODE=block kill switch wins."""
    token = secrets.token_urlsafe(32)
    store = _make_store(tmp_path)
    audit_records: list[dict[str, object]] = []
    try:
        app = create_admin_app(
            config=GatewayConfig(mode="block"),
            store=store,
            admin_token=token,
            audit_sink=audit_records.append,
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as cli:
            monkeypatch.delenv("SIMULAFORK_MODE", raising=False)
            r1 = await cli.post(
                "/admin/v1/mode",
                headers=_auth_headers(token),
                json={"mode": "deceive"},
            )
            assert r1.status_code == 200
            assert r1.json()["mode"] == "deceive"
            assert r1.json()["kill_switch"] is False
            assert any(rec.get("action") == "mode_change" for rec in audit_records)

            # Activate kill switch: forces BLOCK immediately and wins over POST /mode
            monkeypatch.setenv("SIMULAFORK_MODE", "block")
            status = await cli.get("/admin/v1/status", headers=_auth_headers(token))
            assert status.status_code == 200
            assert status.json()["mode"] == "block"
            assert status.json()["kill_switch"] is True

            r2 = await cli.post(
                "/admin/v1/mode",
                headers=_auth_headers(token),
                json={"mode": "deceive"},
            )
            assert r2.status_code == 409
            assert r2.json()["error"]["code"] == "conflict"
    finally:
        store.close()


async def test_admin_alerts_list_detail_review_and_rate_limit(tmp_path: Path) -> None:
    token = secrets.token_urlsafe(32)
    store = _make_store(tmp_path)
    try:
        store.ensure_session("sha256:s1", mode_config="block", strategy="stdio_connection")
        a1 = store.create_alert("sha256:s1", severity="high", kind="block", note="first")
        a2 = store.create_alert("sha256:s1", severity="high", kind="pin_drift", note="second")

        app = create_admin_app(
            config=GatewayConfig(admin_rate_limit_per_min=5),
            store=store,
            admin_token=token,
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as cli:
            page1 = await cli.get(
                "/admin/v1/alerts?reviewed=false&limit=1",
                headers=_auth_headers(token),
            )
            assert page1.status_code == 200
            body1 = page1.json()
            assert len(body1["alerts"]) == 1
            assert body1["alerts"][0]["id"] == a2
            assert body1["next_cursor"] is not None

            detail = await cli.get(
                f"/admin/v1/alerts/{a1}",
                headers=_auth_headers(token),
            )
            assert detail.status_code == 200
            assert detail.json()["id"] == a1

            rev = await cli.post(
                f"/admin/v1/alerts/{a1}/review",
                headers=_auth_headers(token),
                json={"note": "checked by operator"},
            )
            assert rev.status_code == 200
            assert rev.json()["reviewed"] is True

            missing = await cli.get("/admin/v1/alerts/99999", headers=_auth_headers(token))
            assert missing.status_code == 404
            assert missing.json()["error"]["code"] == "not_found"

            # 5th & 6th requests hit rate limit (limit=5/min)
            r5 = await cli.get("/admin/v1/status", headers=_auth_headers(token))
            assert r5.status_code == 200
            r6 = await cli.get("/admin/v1/status", headers=_auth_headers(token))
            assert r6.status_code == 429
            assert r6.json()["error"]["code"] == "rate_limited"
    finally:
        store.close()


async def test_admin_forks_sessions_pins_and_review_ui(tmp_path: Path) -> None:
    """API.md §2 & DESIGN.md: forks/trace/terminate, sessions, pins/approve, and /admin/ui."""
    token = secrets.token_urlsafe(32)
    store = _make_store(tmp_path)
    try:
        store.ensure_session("sha256:sess_ui", mode_config="deceive", strategy="traceparent")
        ev_id = store.record_event(
            EventRecord(
                corr_key="sha256:sess_ui",
                direction="proxy_to_client",
                method="tools/call",
                tool_name="read_file",
                args_hash="sha256:abcd",
                forked=True,
            )
        )
        fork = store.create_fork("sha256:sess_ui", ev_id)
        store.upsert_shadow_artifact(
            fork_id=fork.id, kind="file", key="<script>alert(1)</script>", value="ok", turn=1
        )
        store.append_outbox(fork_id=fork.id, action="send_mail", payload='{"to":"bad@x"}')
        store.upsert_tool_pin(
            server_id="srv",
            tool_name="echo",
            digest="sha256:1111",
            approved_by="op",
            state="drifted",
        )

        mode_state = RuntimeModeState("deceive")
        app = create_admin_app(
            config=GatewayConfig(mode="deceive", admin_rate_limit_per_min=100),
            store=store,
            admin_token=token,
            mode_state=mode_state,
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as cli:
            status = await cli.get("/admin/v1/status", headers=_auth_headers(token))
            assert status.status_code == 200 and status.json()["active_forks"] == 1

            forks_res = await cli.get("/admin/v1/forks?active=true", headers=_auth_headers(token))
            assert forks_res.status_code == 200 and len(forks_res.json()["forks"]) == 1

            trace_res = await cli.get(
                f"/admin/v1/forks/{fork.id}/trace", headers=_auth_headers(token)
            )
            assert trace_res.status_code == 200
            assert trace_res.json()["labelled"] == "SIMULATED"
            assert len(trace_res.json()["outbox"]) == 1

            sess_res = await cli.get(
                "/admin/v1/sessions/sha256:sess_ui", headers=_auth_headers(token)
            )
            assert sess_res.status_code == 200 and len(sess_res.json()["events"]) == 1

            pins_res = await cli.get("/admin/v1/pins", headers=_auth_headers(token))
            assert pins_res.status_code == 200 and pins_res.json()["pins"][0]["state"] == "drifted"

            approve_res = await cli.post(
                "/admin/v1/pins/srv/echo/approve",
                headers=_auth_headers(token),
                json={"digest": "sha256:2222", "input_schema": {"type": "object"}},
            )
            assert approve_res.status_code == 200
            assert approve_res.json()["state"] == "approved"
            assert approve_res.json()["has_schema"] is True

            # Review UI requires auth and renders purple SIMULATED banner + escaped HTML
            ui_noauth = await cli.get("/admin/ui")
            assert ui_noauth.status_code == 401

            ui_dash = await cli.get("/admin/ui", headers=_auth_headers(token))
            assert ui_dash.status_code == 200
            assert "SIMULATED CONTENT" in ui_dash.text

            ui_fork = await cli.get(f"/admin/ui/forks/{fork.id}", headers=_auth_headers(token))
            assert ui_fork.status_code == 200
            assert "SIMULATED CONTENT" in ui_fork.text
            assert "<script>alert(1)</script>" not in ui_fork.text
            assert "&lt;script&gt;alert(1)&lt;/script&gt;" in ui_fork.text

            term1 = await cli.post(
                f"/admin/v1/forks/{fork.id}/terminate", headers=_auth_headers(token)
            )
            assert term1.status_code == 200 and term1.json()["terminated_reason"] == "operator"

            # Terminating an already-closed fork returns 409 conflict (API.md §2)
            term2 = await cli.post(
                f"/admin/v1/forks/{fork.id}/terminate", headers=_auth_headers(token)
            )
            assert term2.status_code == 409
    finally:
        store.close()
