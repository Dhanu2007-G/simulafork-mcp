"""Tests for Stage v3 G3 alert deduplication/aggregation and /admin/v1/alerts?group=corr_key."""

from __future__ import annotations

import secrets
from pathlib import Path

import httpx

from simulafork.admin.api import create_admin_app
from simulafork.config import GatewayConfig
from simulafork.store.db import SQLiteStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_store(tmp_path: Path) -> SQLiteStore:
    store = SQLiteStore(tmp_path / "agg.db")
    store.apply_migrations(REPO_ROOT / "migrations")
    return store


def test_500_identical_alerts_collapse_to_single_row(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    try:
        store.ensure_session("sha256:flood", mode_config="block", strategy="traceparent")
        ids: set[int] = set()
        for i in range(500):
            aid = store.create_alert(
                "sha256:flood",
                severity="high",
                kind="secret_exfil",
                note=f"attempt {i}",
                aggregation_window_sec=300,
            )
            ids.add(aid)

        assert len(ids) == 1
        only_id = next(iter(ids))
        alerts, has_more = store.list_alerts(limit=50)
        assert has_more is False
        assert len(alerts) == 1
        alert = alerts[0]
        assert alert.id == only_id
        assert alert.count == 500
        assert alert.dedup_key == "sha256:flood|secret_exfil"
        assert alert.first_seen != ""
        assert alert.last_seen >= alert.first_seen
    finally:
        store.close()


def test_different_kinds_and_reviewed_alerts_remain_separate(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    try:
        store.ensure_session("sha256:s1", mode_config="deceive", strategy="stdio_connection")
        a1 = store.create_alert(
            "sha256:s1", severity="high", kind="block", aggregation_window_sec=300
        )
        a2 = store.create_alert(
            "sha256:s1", severity="medium", kind="pin_drift", aggregation_window_sec=300
        )
        a1_again = store.create_alert(
            "sha256:s1", severity="high", kind="block", aggregation_window_sec=300
        )
        assert a1 != a2
        assert a1_again == a1

        # Reviewing a1 closes it; a subsequent alert of the same kind opens a fresh row.
        store.review_alert(a1, reviewed_by="reviewer-1", note="triaged")
        a3 = store.create_alert(
            "sha256:s1", severity="high", kind="block", aggregation_window_sec=300
        )
        assert a3 != a1

        rec1 = store.get_alert(a1)
        rec2 = store.get_alert(a2)
        rec3 = store.get_alert(a3)
        assert rec1 is not None and rec1.count == 2 and rec1.reviewed is True
        assert rec2 is not None and rec2.count == 1 and rec2.reviewed is False
        assert rec3 is not None and rec3.count == 1 and rec3.reviewed is False
    finally:
        store.close()


def test_window_zero_preserves_v1_separate_rows(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    try:
        store.ensure_session("sha256:v1", mode_config="block", strategy="stdio_connection")
        ids = [
            store.create_alert(
                "sha256:v1",
                severity="high",
                kind="block",
                aggregation_window_sec=0,
            )
            for _ in range(5)
        ]
        assert len(set(ids)) == 5
        rows, _ = store.list_alerts(limit=50)
        assert len(rows) == 5
        assert all(r.count == 1 for r in rows)
    finally:
        store.close()


async def test_admin_alerts_group_by_corr_key(tmp_path: Path) -> None:
    token = secrets.token_urlsafe(32)
    store = _make_store(tmp_path)
    try:
        store.ensure_session("sha256:sessA", mode_config="block", strategy="traceparent")
        store.ensure_session("sha256:sessB", mode_config="deceive", strategy="traceparent")

        for _ in range(10):
            store.create_alert(
                "sha256:sessA", severity="high", kind="block", aggregation_window_sec=300
            )
        store.create_alert(
            "sha256:sessA", severity="medium", kind="pin_drift", aggregation_window_sec=300
        )
        b_id = store.create_alert(
            "sha256:sessB", severity="high", kind="honeytool", aggregation_window_sec=300
        )
        store.review_alert(b_id, reviewed_by="admin", note="done")

        app = create_admin_app(
            config=GatewayConfig(admin_rate_limit_per_min=100),
            store=store,
            admin_token=token,
        )
        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": f"Bearer {token}", "Host": "127.0.0.1:8787"}
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as cli:
            res = await cli.get("/admin/v1/alerts?group=corr_key", headers=headers)
            assert res.status_code == 200
            body = res.json()
            assert body["group"] == "corr_key"
            by_key = {g["corr_key"]: g for g in body["groups"]}
            assert by_key["sha256:sessA"]["alert_rows"] == 2
            assert by_key["sha256:sessA"]["total_count"] == 11
            assert by_key["sha256:sessA"]["unreviewed_count"] == 11
            assert by_key["sha256:sessA"]["kinds"] == ["block", "pin_drift"]
            assert by_key["sha256:sessA"]["severities"] == {"high": 10, "medium": 1}

            assert by_key["sha256:sessB"]["total_count"] == 1
            assert by_key["sha256:sessB"]["unreviewed_count"] == 0

            # Filter unreviewed only
            unrev = await cli.get("/admin/v1/alerts?group=corr_key&reviewed=false", headers=headers)
            assert unrev.status_code == 200
            assert len(unrev.json()["groups"]) == 1
            assert unrev.json()["groups"][0]["corr_key"] == "sha256:sessA"

            # Unsupported group param returns 400
            bad = await cli.get("/admin/v1/alerts?group=invalid", headers=headers)
            assert bad.status_code == 400
    finally:
        store.close()
