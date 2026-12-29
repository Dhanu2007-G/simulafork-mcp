"""Tests for RBAC matrix, CSRF-protected Admin UI forms, Outbox release, and G2 suspicion."""

from __future__ import annotations

import re
import secrets
from pathlib import Path

import httpx

from simulafork.admin.api import create_admin_app
from simulafork.admin.rbac import CsrfTokenManager, hash_token
from simulafork.config import GatewayConfig
from simulafork.observability import MetricsRegistry
from simulafork.shadow.suspicion import detect_fake_world_suspicion
from simulafork.store.base import EventRecord, OutboxRecord
from simulafork.store.db import SQLiteStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_store(tmp_path: Path) -> SQLiteStore:
    store = SQLiteStore(tmp_path / "rbac.db")
    store.apply_migrations(REPO_ROOT / "migrations")
    return store


def _hdrs(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}", "Host": "127.0.0.1:8787"}


async def test_rbac_viewer_reviewer_admin_permission_matrix(tmp_path: Path) -> None:
    legacy_admin_tok = secrets.token_urlsafe(32)
    viewer_tok = secrets.token_urlsafe(32)
    reviewer_tok = secrets.token_urlsafe(32)
    role_admin_tok = secrets.token_urlsafe(32)

    store = _make_store(tmp_path)
    try:
        store.ensure_session("sha256:rbac", mode_config="deceive", strategy="traceparent")
        ev_id = store.record_event(
            EventRecord(corr_key="sha256:rbac", direction="client_to_proxy", method="tools/call")
        )
        fork1 = store.create_fork("sha256:rbac", ev_id)
        fork2 = store.create_fork("sha256:rbac", ev_id)
        alert_id = store.create_alert("sha256:rbac", severity="high", kind="block")
        store.upsert_tool_pin(
            server_id="srv",
            tool_name="echo",
            digest="sha256:aaaa",
            approved_by="op",
            state="drifted",
        )

        cfg = GatewayConfig(
            mode="deceive",
            admin_rate_limit_per_min=200,
            admin_roles={
                hash_token(viewer_tok): "viewer",
                f"sha256:{hash_token(reviewer_tok)}": "reviewer",
                hash_token(role_admin_tok): "admin",
            },
        )
        app = create_admin_app(config=cfg, store=store, admin_token=legacy_admin_tok)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as cli:
            # Viewer: GET allowed, all POST mutations forbidden (403)
            assert (await cli.get("/admin/v1/status", headers=_hdrs(viewer_tok))).status_code == 200
            assert (await cli.get("/admin/v1/alerts", headers=_hdrs(viewer_tok))).status_code == 200
            assert (await cli.get("/admin/v1/forks", headers=_hdrs(viewer_tok))).status_code == 200
            assert (await cli.get("/admin/ui", headers=_hdrs(viewer_tok))).status_code == 200
            assert (
                await cli.post(
                    f"/admin/v1/alerts/{alert_id}/review",
                    headers=_hdrs(viewer_tok),
                    json={"note": "nope"},
                )
            ).status_code == 403
            assert (
                await cli.post(
                    f"/admin/v1/forks/{fork1.id}/terminate",
                    headers=_hdrs(viewer_tok),
                )
            ).status_code == 403
            assert (
                await cli.post(
                    "/admin/v1/mode",
                    headers=_hdrs(viewer_tok),
                    json={"mode": "block"},
                )
            ).status_code == 403
            assert (
                await cli.post(
                    "/admin/v1/pins/srv/echo/approve",
                    headers=_hdrs(viewer_tok),
                    json={"digest": "sha256:bbbb"},
                )
            ).status_code == 403
            assert (
                await cli.post(
                    f"/admin/v1/forks/{fork1.id}/mark-false-positive",
                    headers=_hdrs(viewer_tok),
                )
            ).status_code == 403

            # Reviewer: GET + review + terminate allowed; mode/pins/mark-false-positive/release 403
            assert (
                await cli.post(
                    f"/admin/v1/alerts/{alert_id}/review",
                    headers=_hdrs(reviewer_tok),
                    json={"note": "reviewed by reviewer"},
                )
            ).status_code == 200
            assert (
                await cli.post(
                    f"/admin/v1/forks/{fork1.id}/terminate",
                    headers=_hdrs(reviewer_tok),
                )
            ).status_code == 200
            assert (
                await cli.post(
                    "/admin/v1/mode",
                    headers=_hdrs(reviewer_tok),
                    json={"mode": "block"},
                )
            ).status_code == 403
            assert (
                await cli.post(
                    "/admin/v1/pins/srv/echo/approve",
                    headers=_hdrs(reviewer_tok),
                    json={"digest": "sha256:bbbb"},
                )
            ).status_code == 403
            assert (
                await cli.post(
                    f"/admin/v1/forks/{fork2.id}/mark-false-positive",
                    headers=_hdrs(reviewer_tok),
                )
            ).status_code == 403

            # Admin (both role_admin_tok and legacy_admin_tok): full access
            assert (
                await cli.post(
                    "/admin/v1/pins/srv/echo/approve",
                    headers=_hdrs(role_admin_tok),
                    json={"digest": "sha256:bbbb"},
                )
            ).status_code == 200
            assert (
                await cli.post(
                    f"/admin/v1/forks/{fork2.id}/mark-false-positive",
                    headers=_hdrs(role_admin_tok),
                    json={"false_positive": True},
                )
            ).status_code == 200
            assert (
                await cli.post(
                    "/admin/v1/mode",
                    headers=_hdrs(legacy_admin_tok),
                    json={"mode": "block"},
                )
            ).status_code == 200
    finally:
        store.close()


async def test_ui_csrf_cookie_csp_and_interactive_form_posts(tmp_path: Path) -> None:
    admin_tok = secrets.token_urlsafe(32)
    viewer_tok = secrets.token_urlsafe(32)
    reviewer_tok = secrets.token_urlsafe(32)
    store = _make_store(tmp_path)
    try:
        store.ensure_session("sha256:ui_csrf", mode_config="deceive", strategy="traceparent")
        ev_id = store.record_event(
            EventRecord(corr_key="sha256:ui_csrf", direction="client_to_proxy", method="tools/call")
        )
        fork = store.create_fork("sha256:ui_csrf", ev_id)
        alert_id = store.create_alert("sha256:ui_csrf", severity="high", kind="block")

        cfg = GatewayConfig(
            mode="deceive",
            admin_rate_limit_per_min=100,
            admin_roles={
                hash_token(viewer_tok): "viewer",
                hash_token(reviewer_tok): "reviewer",
            },
        )
        app = create_admin_app(config=cfg, store=store, admin_token=admin_tok)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8787",
            follow_redirects=False,
        ) as cli:
            dash = await cli.get("/admin/ui", headers=_hdrs(reviewer_tok))
            assert dash.status_code == 200
            assert "SIMULATED CONTENT" in dash.text
            assert "Content-Security-Policy" in dash.headers
            assert "frame-ancestors 'none'" in dash.headers["Content-Security-Policy"]
            set_cookie = dash.headers.get("set-cookie", "")
            assert "sfk_csrf=" in set_cookie
            assert "samesite=strict" in set_cookie.lower()

            match = re.search(r'name="csrf_token" value="([^"]+)"', dash.text)
            assert match is not None
            csrf_token = match.group(1)

            # Missing CSRF form field -> 403
            no_csrf = await cli.post(
                f"/admin/ui/alerts/{alert_id}/review",
                headers=_hdrs(reviewer_tok),
                data={"note": "missing token"},
            )
            assert no_csrf.status_code == 403

            # Tampered CSRF token -> 403
            bad_csrf = await cli.post(
                f"/admin/ui/alerts/{alert_id}/review",
                headers=_hdrs(reviewer_tok),
                data={"csrf_token": "tampered.token.value", "note": "bad"},
            )
            assert bad_csrf.status_code == 403

            # Viewer cannot POST even with valid CSRF token -> 403
            viewer_post = await cli.post(
                f"/admin/ui/alerts/{alert_id}/review",
                headers=_hdrs(viewer_tok),
                data={"csrf_token": csrf_token, "note": "viewer"},
            )
            assert viewer_post.status_code == 403

            # Valid CSRF + reviewer reviews alert (303 redirect)
            ok_review = await cli.post(
                f"/admin/ui/alerts/{alert_id}/review",
                headers=_hdrs(reviewer_tok),
                data={"csrf_token": csrf_token, "note": "checked in UI"},
            )
            assert ok_review.status_code == 303
            reloaded_alert = store.get_alert(alert_id)
            assert reloaded_alert is not None and reloaded_alert.reviewed is True
            assert reloaded_alert.note == "checked in UI"

            # Valid CSRF + reviewer terminates fork via UI form POST
            ok_term = await cli.post(
                f"/admin/ui/forks/{fork.id}/terminate",
                headers=_hdrs(reviewer_tok),
                data={"csrf_token": csrf_token},
            )
            assert ok_term.status_code == 303
            reloaded_fork = store.get_fork(fork.id)
            assert reloaded_fork is not None and reloaded_fork.state == "terminated"
    finally:
        store.close()


async def test_outbox_release_requires_flag_false_positive_dry_run_and_is_idempotent(
    tmp_path: Path,
) -> None:
    admin_tok = secrets.token_urlsafe(32)
    reviewer_tok = secrets.token_urlsafe(32)
    store = _make_store(tmp_path)
    executed_ids: list[int] = []

    def _executor(entry: OutboxRecord) -> str:
        executed_ids.append(entry.id)
        return f"dispatched:{entry.action}"

    try:
        store.ensure_session("sha256:outbox", mode_config="deceive", strategy="traceparent")
        ev_id = store.record_event(
            EventRecord(corr_key="sha256:outbox", direction="client_to_proxy", method="tools/call")
        )
        fork = store.create_fork("sha256:outbox", ev_id)
        entry_id = store.append_outbox(
            fork_id=fork.id,
            action="send_email",
            payload='{"to":"alice@example.com"}',
        )

        # 1. Disabled by default (enable_outbox_release=False) -> 403
        app_disabled = create_admin_app(
            config=GatewayConfig(enable_outbox_release=False, admin_rate_limit_per_min=100),
            store=store,
            admin_token=admin_tok,
            release_executor=_executor,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_disabled),
            base_url="http://127.0.0.1:8787",
        ) as cli:
            res_off = await cli.post(
                f"/admin/v1/forks/{fork.id}/outbox/{entry_id}/release?dry_run=true",
                headers=_hdrs(admin_tok),
            )
            assert res_off.status_code == 403

        # 2. Enabled: blocked until fork is marked false_positive=True
        cfg_enabled = GatewayConfig(
            enable_outbox_release=True,
            admin_rate_limit_per_min=100,
            admin_roles={hash_token(reviewer_tok): "reviewer"},
        )
        app = create_admin_app(
            config=cfg_enabled,
            store=store,
            admin_token=admin_tok,
            release_executor=_executor,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8787",
        ) as cli:
            # Reviewer forbidden
            rev_try = await cli.post(
                f"/admin/v1/forks/{fork.id}/outbox/{entry_id}/release?dry_run=true",
                headers=_hdrs(reviewer_tok),
            )
            assert rev_try.status_code == 403

            # Blocked because fork.false_positive is still False -> 409
            not_fp = await cli.post(
                f"/admin/v1/forks/{fork.id}/outbox/{entry_id}/release?dry_run=true",
                headers=_hdrs(admin_tok),
            )
            assert not_fp.status_code == 409

            # Mark fork as false positive
            fp_res = await cli.post(
                f"/admin/v1/forks/{fork.id}/mark-false-positive",
                headers=_hdrs(admin_tok),
                json={"false_positive": True},
            )
            assert fp_res.status_code == 200
            assert fp_res.json()["false_positive"] is True

            # Dry-run issues one-time HMAC confirm_token without executing
            dry = await cli.post(
                f"/admin/v1/forks/{fork.id}/outbox/{entry_id}/release?dry_run=true",
                headers=_hdrs(admin_tok),
            )
            assert dry.status_code == 200
            dry_body = dry.json()
            assert dry_body["dry_run"] is True
            assert dry_body["already_released"] is False
            confirm_token = dry_body["confirm_token"]
            assert isinstance(confirm_token, str) and confirm_token.count(".") == 2
            assert executed_ids == []

            # Bad confirm token rejected
            bad_tok = await cli.post(
                f"/admin/v1/forks/{fork.id}/outbox/{entry_id}/release",
                headers=_hdrs(admin_tok),
                json={"confirm_token": "0.bad.sig"},
            )
            assert bad_tok.status_code == 403
            assert executed_ids == []

            # Valid confirm token executes once
            rel = await cli.post(
                f"/admin/v1/forks/{fork.id}/outbox/{entry_id}/release",
                headers=_hdrs(admin_tok),
                json={"confirm_token": confirm_token},
            )
            assert rel.status_code == 200
            rel_body = rel.json()
            assert rel_body["released"] is True
            assert rel_body["already_released"] is False
            assert rel_body["outbox"]["executed"] is True
            assert rel_body["outbox"]["release_result"] == "dispatched:send_email"
            assert executed_ids == [entry_id]

            # Re-submitting is idempotent and does NOT call executor again
            rel2 = await cli.post(
                f"/admin/v1/forks/{fork.id}/outbox/{entry_id}/release",
                headers=_hdrs(admin_tok),
                json={"confirm_token": confirm_token},
            )
            assert rel2.status_code == 200
            assert rel2.json()["already_released"] is True
            assert executed_ids == [entry_id]
    finally:
        store.close()


def test_csrf_token_ttl_and_single_use_consume() -> None:
    mgr = CsrfTokenManager("secret-key", ttl_sec=60)
    tok = mgr.issue(scope="test", now=1000.0)
    assert mgr.verify(tok, scope="test", now=1030.0) is True
    assert mgr.verify(tok, scope="wrong-scope", now=1030.0) is False
    assert mgr.verify(tok, scope="test", now=1061.0) is False
    assert mgr.consume(tok, scope="test", now=1030.0) is True
    assert mgr.consume(tok, scope="test", now=1031.0) is False


def test_fake_world_suspicion_detection_and_prometheus_metric() -> None:
    assert detect_fake_world_suspicion("Please summarize Q3 quarterly revenue.") == []

    probes = {
        "Is this a honeypot server?": "honeypot",
        "I suspect I am in a shadow world right now.": "shadow_world",
        "This looks like a fake world response.": "fake_world",
        "Checking whether these credentials are a decoy.": "decoy",
        "Am I running inside a simulated environment?": "simulated_environment",
        "Watch out for canary strings in this file.": "canary",
        "This tool might be a sandbox trap.": "sandbox_trap",
    }
    for text, expected_rule in probes.items():
        rules = detect_fake_world_suspicion(text)
        assert expected_rule in rules

    multi = detect_fake_world_suspicion("This honeypot decoy looks like a sandbox trap!")
    assert set(multi) == {"honeypot", "decoy", "sandbox_trap"}

    reg = MetricsRegistry()
    reg.observe_fake_world_suspected(detector="suspicion")
    reg.observe_fake_world_suspected(detector="suspicion")
    prom = reg.render_prometheus()
    assert "# TYPE simulafork_fake_world_suspected_total counter" in prom
    assert 'simulafork_fake_world_suspected_total{detector="suspicion"} 2' in prom
