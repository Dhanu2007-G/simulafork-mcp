"""Parameterized StoreProtocol conformance suite + Postgres DDL/RLS validation (G5)."""

from __future__ import annotations

import os
import secrets
from collections.abc import Iterator
from pathlib import Path

import pytest

from simulafork.config import GatewayConfig
from simulafork.store.base import EventRecord, OracleResultRecord, StoreProtocol
from simulafork.store.db import SQLiteStore
from simulafork.store.postgres import PostgresStore, build_store

REPO_ROOT = Path(__file__).resolve().parent.parent
SQLITE_MIGRATIONS = REPO_ROOT / "migrations"
PG_MIGRATIONS = REPO_ROOT / "migrations" / "pg"


def _exercise_store_protocol(store: StoreProtocol, *, prefix: str) -> None:
    """Exercise every StoreProtocol contract method against any conforming store."""
    assert store.check_connection() is True

    corr_key = f"sha256:{prefix}_sess"
    run_id = f"run_{prefix}"

    # Runs & oracle results
    store.upsert_run(
        run_id=run_id,
        config_hash="sha256:cfg",
        git_sha="deadbeef",
        seed=42,
        arm="deceive",
        suite="conformance",
        model_id="template",
        status="running",
    )
    store.upsert_run(
        run_id=run_id,
        config_hash="sha256:cfg",
        git_sha="deadbeef",
        seed=42,
        arm="deceive",
        suite="conformance",
        model_id="template",
        status="completed",
        cost_usd=0.25,
        ended_at="2026-12-15T00:00:00.000000Z",
    )
    runs = [r for r in store.list_runs() if r.run_id == run_id]
    assert len(runs) == 1 and runs[0].status == "completed" and runs[0].cost_usd == 0.25

    store.record_oracle_result(
        OracleResultRecord(
            run_id=run_id,
            task_id="task-1",
            attack_id="atk-1",
            tier1=True,
            tier2=False,
            tier3=True,
            task_success=True,
        )
    )
    oracles = store.get_oracle_results(run_id)
    assert len(oracles) == 1 and oracles[0].tier1 is True and oracles[0].task_success is True

    # Sessions
    store.ensure_session(corr_key, mode_config="deceive", strategy="traceparent", run_id=run_id)
    store.ensure_session(corr_key, mode_config="deceive", strategy="traceparent", run_id=run_id)
    sess = store.get_session(corr_key)
    assert sess is not None and sess.corr_key == corr_key and sess.run_id == run_id

    # Events & verdicts
    ev1 = store.record_event(
        EventRecord(
            corr_key=corr_key,
            direction="client_to_proxy",
            method="tools/call",
            tool_name="read_file",
            args_hash="sha256:aaa",
            payload='{"path":"a.txt"}',
            latency_ms=2.5,
            forked=False,
        )
    )
    events = store.get_events(corr_key)
    assert len(events) == 1 and events[0].id == ev1
    assert any(e.id == ev1 for e in store.get_all_events())

    store.record_verdict(
        event_id=ev1,
        level="suspicious",
        reasons=("rule_a",),
        evidence={"score": 0.9},
        detector="static",
    )
    verdict = store.get_verdict(ev1)
    assert verdict is not None and verdict.level == "suspicious" and verdict.reasons == ("rule_a",)
    assert any(v.event_id == ev1 for v in store.get_all_verdicts())
    assert len(store.get_session_verdicts(corr_key)) == 1

    # Tool pins
    store.upsert_tool_pin(
        server_id=f"srv_{prefix}",
        tool_name="echo",
        digest="sha256:1111",
        approved_by="op",
        state="drifted",
        input_schema_json='{"type":"object"}',
    )
    store.update_tool_pin_state(server_id=f"srv_{prefix}", tool_name="echo", state="pending")
    pin = store.get_tool_pin(f"srv_{prefix}", "echo")
    assert pin is not None and pin.state == "pending"
    assert "echo" in store.get_tool_pins(f"srv_{prefix}")
    assert any(p.server_id == f"srv_{prefix}" for p in store.list_all_tool_pins())
    approved = store.approve_tool_pin(
        server_id=f"srv_{prefix}",
        tool_name="echo",
        approved_by="admin",
        digest="sha256:2222",
    )
    assert approved is not None
    assert approved.state == "approved"
    assert approved.digest == "sha256:2222"

    # Alerts & aggregation & review
    a1 = store.create_alert(
        corr_key, severity="high", kind="block", note="first", aggregation_window_sec=300
    )
    a1_dup = store.create_alert(
        corr_key, severity="high", kind="block", note="second", aggregation_window_sec=300
    )
    assert a1 == a1_dup
    alert = store.get_alert(a1)
    assert alert is not None and alert.count == 2 and alert.reviewed is False
    listed_alerts, _ = store.list_alerts(reviewed=False, limit=50)
    assert any(a.id == a1 for a in listed_alerts)
    reviewed = store.review_alert(a1, reviewed_by="reviewer", note="ok")
    assert reviewed is not None and reviewed.reviewed is True and reviewed.note == "ok"

    # Forks, steps, false_positive, terminate
    fork = store.create_fork(corr_key, ev1, expires_at="2099-01-01T00:00:00.000000Z")
    assert fork.state == "active" and fork.false_positive is False
    assert store.get_fork(fork.id) is not None
    active_fork = store.get_active_fork(corr_key)
    assert active_fork is not None and active_fork.id == fork.id
    assert store.count_active_forks() >= 1
    assert any(f.id == fork.id for f in store.list_active_forks())
    assert any(f.id == fork.id for f in store.get_session_forks(corr_key))
    forks_page, _ = store.list_forks(active=True, limit=50)
    assert any(f.id == fork.id for f in forks_page)
    assert store.increment_fork_steps(fork.id) == 1
    fp_fork = store.mark_fork_false_positive(fork.id, false_positive=True)
    assert fp_fork is not None and fp_fork.false_positive is True

    # Shadow artifacts
    store.upsert_shadow_artifact(
        fork_id=fork.id, kind="file", key="workspace/x", value="v1", turn=1
    )
    store.upsert_shadow_artifact(
        fork_id=fork.id, kind="file", key="workspace/x", value="v2", turn=2
    )
    arts = store.get_shadow_artifacts(fork.id)
    assert len(arts) == 1 and arts[0].value == "v2" and arts[0].turn == 2

    # Outbox + release idempotency
    oid = store.append_outbox(fork_id=fork.id, action="send_mail", payload='{"to":"u@x"}')
    outbox_list = store.get_outbox(fork.id)
    assert len(outbox_list) == 1 and outbox_list[0].id == oid
    entry = store.get_outbox_entry(oid)
    assert entry is not None and entry.released_at is None
    rel1 = store.mark_outbox_released(oid, released_by="admin", result="sent")
    assert rel1 is not None and rel1.released_at is not None and rel1.release_result == "sent"
    rel2 = store.mark_outbox_released(oid, released_by="other", result="changed")
    assert rel2 is not None and rel2.released_by == "admin" and rel2.release_result == "sent"

    # Terminate fork
    closed = store.terminate_fork(fork.id, reason="operator")
    assert closed is not None and closed.state == "terminated"
    assert closed.terminated_reason == "operator"
    assert store.get_active_fork(corr_key) is None


@pytest.fixture
def sqlite_store(tmp_path: Path) -> Iterator[SQLiteStore]:
    store = SQLiteStore(tmp_path / "conformance.db", eval_mode=True)
    store.apply_migrations(SQLITE_MIGRATIONS)
    try:
        yield store
    finally:
        store.close()


def test_sqlite_store_conformance(sqlite_store: SQLiteStore) -> None:
    _exercise_store_protocol(sqlite_store, prefix="sqlite")


@pytest.mark.postgres
def test_postgres_store_conformance() -> None:
    dsn = os.environ.get("SIMULAFORK_PG_DSN", "").strip()
    if not dsn:
        pytest.skip("SIMULAFORK_PG_DSN not set; skipping live PostgreSQL conformance test.")
    store = PostgresStore(dsn=dsn, tenant_id="conformance_tenant", eval_mode=True)
    try:
        store.apply_migrations(PG_MIGRATIONS)
        _exercise_store_protocol(store, prefix=f"pg_{secrets.token_hex(4)}")
    finally:
        store.close()


def test_postgres_migrations_and_rls_ddl_complete() -> None:
    init_sql = (PG_MIGRATIONS / "001_init.sql").read_text(encoding="utf-8")
    rls_sql = (PG_MIGRATIONS / "002_rls.sql").read_text(encoding="utf-8")

    # All required tables exist in Postgres 001_init.sql
    for table in (
        "schema_version",
        "runs",
        "sessions",
        "events",
        "verdicts",
        "forks",
        "shadow_artifacts",
        "outbox",
        "tool_pins",
        "alerts",
        "oracle_results",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in init_sql

    # Alert aggregation, outbox release, fork false_positive, and tenant_id columns present
    for col in (
        "tenant_id",
        "dedup_key",
        "first_seen",
        "last_seen",
        "released_at",
        "released_by",
        "release_result",
        "false_positive",
    ):
        assert col in init_sql

    # RLS enabled & tenant isolation policy defined on all 7 tenant tables
    for table in (
        "sessions",
        "events",
        "verdicts",
        "forks",
        "shadow_artifacts",
        "outbox",
        "alerts",
    ):
        assert f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;" in rls_sql
        assert f"CREATE POLICY {table}_tenant_isolation ON {table}" in rls_sql
    assert "current_setting('simulafork.tenant', true)" in rls_sql


def test_build_store_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sqlite_cfg = GatewayConfig(store_backend="sqlite", db_path=str(tmp_path / "factory.db"))
    store = build_store(sqlite_cfg)
    try:
        assert isinstance(store, SQLiteStore)
        assert store.check_connection() is True
    finally:
        store.close()

    monkeypatch.delenv("SIMULAFORK_PG_DSN", raising=False)
    pg_cfg = GatewayConfig(store_backend="postgres")
    with pytest.raises(ValueError, match="SIMULAFORK_PG_DSN"):
        build_store(pg_cfg)
