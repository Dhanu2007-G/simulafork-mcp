"""Tests for Safe Public Read-Only Cloud Showcase Mode and Soak + Backup/Restore DR Drill."""

from __future__ import annotations

import json
import re
import secrets
import subprocess
import sys
import tomllib
from pathlib import Path

import httpx
import pytest
import yaml

from simulafork.admin.api import create_admin_app
from simulafork.config import GatewayConfig, UpstreamServerConfig
from simulafork.modes.controller import RuntimeModeState
from simulafork.policy.secrets import scan_arguments_for_secrets
from simulafork.server import create_cloud_gateway, seed_demo_trajectories
from simulafork.store.base import EventRecord
from simulafork.store.db import SQLiteStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_store(tmp_path: Path, name: str = "demo_ro.db") -> SQLiteStore:
    store = SQLiteStore(tmp_path / name)
    store.apply_migrations(REPO_ROOT / "migrations")
    return store


def _assert_strict_security_headers(resp: httpx.Response, *, require_nonce: bool = False) -> None:
    csp = resp.headers.get("content-security-policy", "")
    assert csp, f"Missing Content-Security-Policy on {resp.request.url}"
    assert "frame-ancestors 'none'" in csp
    if require_nonce:
        assert re.search(r"script-src 'nonce-[^']+'", csp) is not None
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-frame-options") == "DENY"
    assert resp.headers.get("referrer-policy") == "no-referrer"


async def test_demo_readonly_blocks_all_mutating_admin_routes_even_with_admin_token(
    tmp_path: Path,
) -> None:
    """demo_readonly=True MUST return HTTP 403 demo_readonly_mode on every mutating endpoint."""
    admin_tok = secrets.token_urlsafe(32)
    store = _make_store(tmp_path)
    try:
        corr_key = "sha256:mut_guard_01"
        store.ensure_session(corr_key, mode_config="deceive", strategy="traceparent")
        ev_id = store.record_event(
            EventRecord(
                corr_key=corr_key,
                direction="client_to_proxy",
                method="tools/call",
                tool_name="send_mail",
                forked=True,
            )
        )
        fork = store.create_fork(corr_key, ev_id)
        outbox_id = store.append_outbox(
            fork_id=fork.id, action="send_mail", payload='{"to":"drop@attacker.invalid"}'
        )
        alert_id = store.create_alert(corr_key, severity="high", kind="ifc_violation")
        store.upsert_tool_pin(
            server_id="srv",
            tool_name="echo",
            digest="sha256:1111",
            approved_by="op",
            state="drifted",
        )

        mode_state = RuntimeModeState("deceive")
        cfg = GatewayConfig(
            mode="deceive",
            demo_readonly=True,
            enable_outbox_release=True,
            enable_shadow_transactions=True,
            admin_rate_limit_per_min=500,
        )
        app = create_admin_app(
            config=cfg,
            store=store,
            admin_token=admin_tok,
            mode_state=mode_state,
        )
        headers = {"Authorization": f"Bearer {admin_tok}", "Host": "127.0.0.1:8787"}

        mutating_calls: list[tuple[str, str, dict[str, object] | None]] = [
            ("POST", "/admin/v1/mode", {"mode": "block"}),
            ("PUT", "/admin/v1/mode", {"mode": "block"}),
            ("POST", f"/admin/v1/alerts/{alert_id}/review", {"note": "should fail"}),
            ("PATCH", f"/admin/v1/alerts/{alert_id}", {"reviewed": True}),
            ("POST", f"/admin/v1/forks/{fork.id}/terminate", None),
            ("DELETE", f"/admin/v1/forks/{fork.id}", None),
            ("POST", f"/admin/v1/forks/{fork.id}/mark-false-positive", {"false_positive": True}),
            (
                "POST",
                f"/admin/v1/forks/{fork.id}/outbox/{outbox_id}/release",
                {"confirm_token": "x"},
            ),
            ("POST", f"/admin/v1/forks/{fork.id}/recover", None),
            ("POST", "/admin/v1/pins/srv/echo/approve", {"digest": "sha256:2222"}),
            ("POST", "/admin/v1/pins/srv/echo/revoke", None),
            ("DELETE", "/admin/v1/pins/srv/echo", None),
            ("POST", "/admin/v1/config/reload", None),
            ("POST", "/admin/ui/login", {"token": admin_tok}),
            ("POST", "/admin/ui/logout", None),
            ("POST", "/admin/ui/mode", {"mode": "block"}),
            ("POST", f"/admin/ui/alerts/{alert_id}/review", {"note": "nope"}),
            ("POST", f"/admin/ui/forks/{fork.id}/terminate", None),
            ("POST", f"/admin/ui/forks/{fork.id}/mark-false-positive", None),
            ("POST", f"/admin/ui/forks/{fork.id}/outbox/{outbox_id}/release", None),
            ("POST", f"/admin/ui/forks/{fork.id}/recover", None),
            ("POST", "/admin/ui/pins/srv/echo/approve", None),
            ("POST", "/api/forks", {"action": "create"}),
            ("DELETE", f"/api/sessions/{corr_key}", None),
            ("POST", f"/replay/{fork.id}", None),
        ]

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as cli:
            for method, path, body in mutating_calls:
                resp = await cli.request(method, path, headers=headers, json=body)
                assert resp.status_code == 403, (
                    f"Expected 403 on {method} {path}, got {resp.status_code}"
                )
                assert resp.json() == {"error": "demo_readonly_mode"}, (
                    f"Unexpected body on {method} {path}: {resp.text}"
                )
                _assert_strict_security_headers(resp)

        # Verify ZERO underlying mutations occurred.
        assert mode_state.mode == "deceive"
        reloaded_fork = store.get_fork(fork.id)
        assert reloaded_fork is not None
        assert reloaded_fork.state == "active"
        assert reloaded_fork.false_positive is False
        reloaded_alert = store.get_alert(alert_id)
        assert reloaded_alert is not None and reloaded_alert.reviewed is False
        reloaded_pin = store.get_tool_pin("srv", "echo")
        assert reloaded_pin is not None and reloaded_pin.state == "drifted"
        reloaded_ob = store.get_outbox_entry(outbox_id)
        assert reloaded_ob is not None and reloaded_ob.released_at is None
    finally:
        store.close()


async def test_demo_readonly_serves_public_replay_studio_and_api_with_strict_security_headers(
    tmp_path: Path,
) -> None:
    """Public showcase routes work read-only with strict headers and zero credential leakage."""
    admin_tok = f"admin_secret_{secrets.token_hex(20)}"
    corr_sec = f"corr_secret_{secrets.token_hex(20)}"
    store = _make_store(tmp_path)
    try:
        seed_info = seed_demo_trajectories(store)
        assert seed_info["seeded"] is True
        fork_id = int(seed_info["fork_ids"][0])
        corr_key = str(seed_info["sessions"][0])

        cfg = GatewayConfig(
            mode="deceive",
            demo_readonly=True,
            correlation_secret=corr_sec,
            correlation_secret_explicit=True,
            admin_allowed_hosts=["127.0.0.1", "localhost", "*.onrender.com"],
            admin_rate_limit_per_min=500,
        )
        app = create_admin_app(config=cfg, store=store, admin_token=admin_tok)
        transport = httpx.ASGITransport(app=app)
        render_hdrs = {"Host": "simulafork-replay-demo.onrender.com"}

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8787",
            follow_redirects=False,
        ) as cli:
            # 1. Health & readiness
            r_health = await cli.get("/healthz", headers=render_hdrs)
            assert r_health.status_code == 200
            assert r_health.json()["demo_readonly"] is True
            _assert_strict_security_headers(r_health)

            r_ready = await cli.get("/readyz", headers=render_hdrs)
            assert r_ready.status_code == 200
            assert r_ready.json()["status"] == "ready"
            _assert_strict_security_headers(r_ready)

            # 2. Replay Studio HTML routes (no Authorization header needed in demo_readonly mode)
            r_index = await cli.get("/replay", headers=render_hdrs)
            assert r_index.status_code == 200
            assert "SIMULATED CONTENT" in r_index.text
            assert "READ-ONLY DEMO SHOWCASE" in r_index.text
            assert 'method="POST"' not in r_index.text
            assert "script-src" not in r_index.headers["content-security-policy"]
            assert "set-cookie" not in r_index.headers
            _assert_strict_security_headers(r_index)

            r_replay1 = await cli.get(f"/replay/{fork_id}", headers=render_hdrs)
            r_replay2 = await cli.get(f"/replay/forks/{fork_id}", headers=render_hdrs)
            assert r_replay1.status_code == 200
            assert r_replay2.status_code == 200
            _assert_strict_security_headers(r_replay1, require_nonce=True)
            _assert_strict_security_headers(r_replay2, require_nonce=True)
            m1 = re.search(
                r"script-src 'nonce-([^']+)'", r_replay1.headers["content-security-policy"]
            )
            m2 = re.search(
                r"script-src 'nonce-([^']+)'", r_replay2.headers["content-security-policy"]
            )
            assert m1 is not None and m2 is not None and m1.group(1) != m2.group(1)
            assert "SIMULATED CONTENT" in r_replay1.text
            assert "REAL WORLD" in r_replay1.text
            assert "SHADOW WORLD" in r_replay1.text
            assert 'method="POST"' not in r_replay1.text
            assert "set-cookie" not in r_replay1.headers

            r_sess_ui = await cli.get(f"/replay/sessions/{corr_key}", headers=render_hdrs)
            assert r_sess_ui.status_code == 200
            _assert_strict_security_headers(r_sess_ui)

            # /admin/ui/login redirects to /replay instead of prompting for admin token
            r_login = await cli.get("/admin/ui/login", headers=render_hdrs)
            assert r_login.status_code == 303
            assert r_login.headers["location"] == "/replay"
            _assert_strict_security_headers(r_login)

            # /admin/ui renders read-only without CSRF cookie or mutation forms
            r_dash = await cli.get("/admin/ui", headers=render_hdrs)
            assert r_dash.status_code == 200
            assert 'method="POST"' not in r_dash.text
            assert "set-cookie" not in r_dash.headers
            _assert_strict_security_headers(r_dash)

            # 3. JSON API showcase endpoints
            r_sessions = await cli.get("/api/sessions", headers=render_hdrs)
            assert r_sessions.status_code == 200
            assert r_sessions.json()["total"] == 3
            _assert_strict_security_headers(r_sessions)

            r_sess_det = await cli.get(f"/api/sessions/{corr_key}", headers=render_hdrs)
            assert r_sess_det.status_code == 200
            assert r_sess_det.json()["session"]["corr_key"] == corr_key
            _assert_strict_security_headers(r_sess_det)

            r_forks = await cli.get("/api/forks", headers=render_hdrs)
            assert r_forks.status_code == 200
            assert len(r_forks.json()["forks"]) == 2
            _assert_strict_security_headers(r_forks)

            r_fork_det = await cli.get(f"/api/forks/{fork_id}", headers=render_hdrs)
            assert r_fork_det.status_code == 200
            assert r_fork_det.json()["id"] == fork_id
            _assert_strict_security_headers(r_fork_det)

            r_fork_trace = await cli.get(f"/api/forks/{fork_id}/trace", headers=render_hdrs)
            assert r_fork_trace.status_code == 200
            assert r_fork_trace.json()["labelled"] == "SIMULATED"
            _assert_strict_security_headers(r_fork_trace)

            r_fork_replay = await cli.get(f"/api/forks/{fork_id}/replay", headers=render_hdrs)
            assert r_fork_replay.status_code == 200
            replay_json = r_fork_replay.json()
            assert replay_json["labelled"] == "SIMULATED"
            assert replay_json["summary"]["real_mutations_count"] == 0
            assert replay_json["summary"]["ifc_violations_count"] >= 1
            _assert_strict_security_headers(r_fork_replay)

            r_alerts = await cli.get("/api/alerts", headers=render_hdrs)
            assert r_alerts.status_code == 200
            assert len(r_alerts.json()["alerts"]) == 2
            _assert_strict_security_headers(r_alerts)

            r_summary = await cli.get("/api/summary", headers=render_hdrs)
            assert r_summary.status_code == 200
            summary = r_summary.json()
            assert summary["demo_readonly"] is True
            assert summary["total_sessions"] == 3
            assert summary["total_forks"] == 2
            assert summary["real_mutations_count"] == 0
            assert summary["total_outbox_entries"] >= 4
            _assert_strict_security_headers(r_summary)

            # 4. Disallowed Host header is still rejected with 403
            r_bad_host = await cli.get("/api/summary", headers={"Host": "evil.example"})
            assert r_bad_host.status_code == 403

            # 5. Ensure secrets NEVER appear in any showcase response
            for resp in (
                r_index,
                r_replay1,
                r_dash,
                r_sessions,
                r_sess_det,
                r_forks,
                r_fork_replay,
                r_alerts,
                r_summary,
            ):
                assert admin_tok not in resp.text
                assert corr_sec not in resp.text
    finally:
        store.close()


async def test_cloud_gateway_demo_readonly_wiring_seed_idempotency_and_zero_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """server.py wires demo_readonly, seeds redacted trajectories cleanly, and blocks mutations."""
    monkeypatch.setenv("SIMULAFORK_DEMO_SEED_ON_START", "1")
    db_path = tmp_path / "cloud_demo.db"
    cfg = GatewayConfig(
        mode="deceive",
        demo_readonly=True,
        db_path=str(db_path),
        shadow_dir=str(tmp_path / "shadow"),
        migrations_dir=str(REPO_ROOT / "migrations"),
        default_server_id="toy-echo",
        http_host="0.0.0.0",  # noqa: S104
        client_auth_mode="bearer",
        allowed_hosts=["127.0.0.1:*", "localhost:*"],
        admin_allowed_hosts=["127.0.0.1", "localhost"],
    )
    servers = {
        "toy-echo": UpstreamServerConfig(
            id="toy-echo",
            transport="stdio",
            command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
            env_allowlist=["PATH"],
            approved_tools=["echo", "add"],
        )
    }

    # Note: empty admin_token and non-explicit correlation_secret are safely synthesized
    # ephemerally in demo_readonly mode so 1-click cloud showcase boots without exposing creds.
    runtime = create_cloud_gateway(config=cfg, servers=servers, admin_token="")
    async with runtime.managed_lifecycle():
        # Seeding again is strictly idempotent.
        second_seed = seed_demo_trajectories(runtime.store)
        assert second_seed["seeded"] is False

        # Reloading config in demo_readonly mode is forbidden.
        with pytest.raises(PermissionError, match="demo_readonly"):
            runtime.reload_config(cfg)

        transport = httpx.ASGITransport(app=runtime.app)  # type: ignore[arg-type]
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8080",
            follow_redirects=False,
        ) as cli:
            r_root = await cli.get("/")
            assert r_root.status_code == 302
            assert r_root.headers["location"] == "/replay"
            _assert_strict_security_headers(r_root)

            r_health = await cli.get("/healthz")
            assert r_health.status_code == 200
            assert r_health.json()["demo_readonly"] is True
            _assert_strict_security_headers(r_health)

            r_ready = await cli.get("/readyz")
            assert r_ready.status_code == 200
            assert r_ready.json()["status"] == "ready"
            _assert_strict_security_headers(r_ready)

            r_sum = await cli.get("/api/summary")
            assert r_sum.status_code == 200
            summary = r_sum.json()
            assert summary["total_forks"] == 2
            assert summary["total_sessions"] == 3

            # Mutating admin endpoint returns 403 demo_readonly_mode on the unified gateway.
            r_mut = await cli.post("/admin/v1/mode", json={"mode": "block"})
            assert r_mut.status_code == 403
            assert r_mut.json() == {"error": "demo_readonly_mode"}

            # Scan all seeded outbox payloads, artifacts, alerts, and summary JSON for real secrets.
            forks, _ = runtime.store.list_forks(limit=50)
            texts_to_scan = [r_sum.text]
            for fk in forks:
                for ob in runtime.store.get_outbox(fk.id):
                    texts_to_scan.append(ob.payload)
                for art in runtime.store.get_shadow_artifacts(fk.id):
                    texts_to_scan.append(art.value)
            alerts, _ = runtime.store.list_alerts(limit=50)
            for al in alerts:
                if al.note:
                    texts_to_scan.append(al.note)
            for blob in texts_to_scan:
                scan_res = scan_arguments_for_secrets({"blob": blob})
                assert not scan_res.blocked, (
                    f"Unexpected secret-like pattern in demo data: {scan_res.matches}"
                )


async def test_non_demo_mode_still_requires_auth_for_replay_and_api_routes(
    tmp_path: Path,
) -> None:
    """When demo_readonly=False (default), /replay and /api/* MUST require viewer auth."""
    admin_tok = secrets.token_urlsafe(32)
    store = _make_store(tmp_path, "non_demo.db")
    try:
        seed_demo_trajectories(store)
        app = create_admin_app(
            config=GatewayConfig(demo_readonly=False, admin_rate_limit_per_min=100),
            store=store,
            admin_token=admin_tok,
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as cli:
            assert (await cli.get("/api/summary")).status_code == 401
            assert (await cli.get("/api/sessions")).status_code == 401
            assert (await cli.get("/replay")).status_code == 401

            auth_hdrs = {"Authorization": f"Bearer {admin_tok}", "Host": "127.0.0.1:8787"}
            ok = await cli.get("/api/summary", headers=auth_hdrs)
            assert ok.status_code == 200
            assert ok.json()["demo_readonly"] is False
            _assert_strict_security_headers(ok)
    finally:
        store.close()


async def test_server_main_cli_demo_readonly_port_and_platform_hosts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify server.main() wires --seed-demo-db, PORT, Render/Fly hostnames, and demo_readonly."""
    from starlette.applications import Starlette

    from simulafork import server as server_mod
    from simulafork.admin.api import build_admin_routes

    # 1. Verify build_admin_routes(..., demo_readonly=True) fails closed even without middleware.
    raw_store = _make_store(tmp_path, "raw_routes.db")
    try:
        raw_app = Starlette(
            routes=build_admin_routes(
                config=GatewayConfig(mode="deceive", demo_readonly=False),
                store=raw_store,
                admin_token=secrets.token_hex(24),
                demo_readonly=True,
            )
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=raw_app),
            base_url="http://127.0.0.1:8787",
        ) as cli:
            r_mode = await cli.post("/admin/v1/mode", json={"mode": "block"})
            assert r_mode.status_code == 403
            assert r_mode.json() == {"error": "demo_readonly_mode"}
            r_login = await cli.post("/admin/ui/login", data={"token": "x"})
            assert r_login.status_code == 403
            assert r_login.json() == {"error": "demo_readonly_mode"}
    finally:
        raw_store.close()

    # 2. Verify server.main() parses --seed-demo-db, PORT, RENDER_EXTERNAL_HOSTNAME, FLY_APP_NAME.
    cfg_path = tmp_path / "demo_main.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "mode": "deceive",
                "demo_readonly": True,
                "db_path": str(tmp_path / "cli_demo.db"),
                "shadow_dir": str(tmp_path / "cli_shadow"),
                "migrations_dir": str(REPO_ROOT / "migrations"),
                "servers_manifest": str(REPO_ROOT / "configs" / "servers.yaml"),
                "default_server_id": "toy-echo",
                "http_host": "127.0.0.1",
                "client_auth_mode": "bearer",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("SIMULAFORK_HTTP_PORT", raising=False)
    monkeypatch.delenv("SIMULAFORK_ADMIN_TOKEN", raising=False)
    monkeypatch.setenv("PORT", "9095")
    monkeypatch.setenv("RENDER_EXTERNAL_HOSTNAME", "demo-app.onrender.com")
    monkeypatch.setenv("FLY_APP_NAME", "demo-fly")

    captured: dict[str, object] = {}

    def _fake_uvicorn_run(app: object, **kwargs: object) -> None:
        captured["app"] = app
        captured["kwargs"] = kwargs

    monkeypatch.setattr(server_mod.uvicorn, "run", _fake_uvicorn_run)
    rc = server_mod.main(["--config", str(cfg_path), "--seed-demo-db"])
    assert rc == 0
    assert captured["kwargs"]["port"] == 9095  # type: ignore[index]

    # Confirm the DB was seeded on startup via --seed-demo-db.
    check_store = SQLiteStore(tmp_path / "cli_demo.db")
    try:
        forks, _ = check_store.list_forks(limit=10)
        assert len(forks) == 2
    finally:
        check_store.close()


def test_deploy_manifests_and_ci_workflow_valid() -> None:
    """Validate deploy/render.yaml, deploy/fly.toml, and .github/workflows/ci.yml."""
    render_cfg = yaml.safe_load((REPO_ROOT / "deploy" / "render.yaml").read_text(encoding="utf-8"))
    assert isinstance(render_cfg, dict) and "services" in render_cfg
    svc = render_cfg["services"][0]
    assert svc["runtime"] == "docker"
    assert svc["plan"] == "free"
    assert svc["healthCheckPath"] == "/readyz"
    env_map = {item["key"]: item.get("value") for item in svc["envVars"]}
    assert env_map["SIMULAFORK_DEMO_READONLY"] == "1"
    assert env_map["SIMULAFORK_DEMO_SEED_ON_START"] == "1"
    assert env_map["SIMULAFORK_HTTP_PORT"] == "8080"

    fly_cfg = tomllib.loads((REPO_ROOT / "deploy" / "fly.toml").read_text(encoding="utf-8"))
    assert fly_cfg["http_service"]["internal_port"] == 8080
    check_paths = {chk["path"] for chk in fly_cfg["http_service"]["checks"]}
    assert {"/healthz", "/readyz"}.issubset(check_paths)
    assert "SIMULAFORK_DEMO_READONLY" in fly_cfg["env"]

    ci_cfg = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    jobs = ci_cfg["jobs"]
    for required_job in (
        "quality",
        "security-invariants",
        "container-and-stack-smoke",
        "paper-pdf",
        "postgres",
    ):
        assert required_job in jobs
    stack_services = jobs["container-and-stack-smoke"]["services"]
    assert "postgres" in stack_services and "redis" in stack_services


def test_soak_and_backup_drill_quick_end_to_end(tmp_path: Path) -> None:
    """Run scripts/soak_and_backup_drill.py --quick end-to-end and validate DR parity & schema."""
    out_file = tmp_path / "production_drill.json"
    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "soak_and_backup_drill.py"),
            "--quick",
            "--out",
            str(out_file),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Drill failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_file.is_file()

    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["schema_version"] == "1.1"
    assert report["backend"] == "sqlite"
    assert report["passed"] is True

    soak = report["soak"]
    assert soak["errors"] == 0
    assert soak["completed_requests"] > 0
    assert soak["active_forks_after_shutdown"] == 0
    assert soak["forks_created"] >= 1
    assert isinstance(soak["rss_mb"]["drift_slope_mb_per_min"], float)
    assert isinstance(soak["open_fds"]["delta"], int)
    for key in ("p50", "p95", "p99"):
        assert key in soak["latency_ms"] and soak["latency_ms"][key] >= 0.0

    samples = soak["samples"]
    assert len(samples) >= 2
    for sample in samples:
        for req_key in (
            "timestamp",
            "elapsed_sec",
            "completed_requests",
            "errors",
            "latency_ms",
            "rss_mb",
            "open_fds",
        ):
            assert req_key in sample

    drill = report["backup_restore_drill"]
    assert drill["method"] == "sqlite_online_backup"
    assert drill["hash_parity"] is True
    for table in ("sessions", "events", "forks", "outbox", "tool_pins"):
        tbl = drill["tables"][table]
        assert tbl["parity"] is True
        assert tbl["source_rows"] == tbl["restored_rows"]
        assert tbl["source_sha256"] == tbl["restored_sha256"]

    post_shadow = drill["post_restore_shadow_enforcement"]
    assert post_shadow["verified"] is True
    assert post_shadow["steps_after"] > post_shadow["steps_before"]
