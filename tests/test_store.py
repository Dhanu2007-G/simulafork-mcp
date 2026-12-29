"""Unit tests for the SQLite trajectory store and migration runner."""

from __future__ import annotations

import stat
from pathlib import Path

from simulafork.store.db import EventRecord, SQLiteStore

MIGRATIONS_DIR = Path("migrations")


def test_migrations_apply_once_and_set_pragmas(tmp_path: Path) -> None:
    db_path = tmp_path / "simulafork.db"
    store = SQLiteStore(db_path, busy_timeout_ms=2000)
    try:
        applied_first = store.apply_migrations(MIGRATIONS_DIR)
        assert applied_first == [1, 2, 3, 4]
        assert store.get_schema_version() == 4

        # Re-running migrations is a clean no-op
        applied_second = store.apply_migrations(MIGRATIONS_DIR)
        assert applied_second == []
        assert store.get_schema_version() == 4

        # Verify WAL, foreign_keys, and 0600 permissions
        assert store.journal_mode().lower() == "wal"
        assert store.foreign_keys_enabled() is True
        mode = stat.S_IMODE(db_path.stat().st_mode)
        assert mode == 0o600
    finally:
        store.close()


def test_session_and_append_only_events(tmp_path: Path) -> None:
    db_path = tmp_path / "events.db"
    store = SQLiteStore(db_path, eval_mode=False)
    try:
        store.apply_migrations(MIGRATIONS_DIR)
        store.ensure_session("sha256:abc", mode_config="block", strategy="traceparent")
        # Idempotent second call must not error
        store.ensure_session("sha256:abc", mode_config="block", strategy="traceparent")

        session = store.get_session("sha256:abc")
        assert session is not None
        assert session.mode_config == "block"
        assert session.strategy == "traceparent"

        eid1 = store.record_event(
            EventRecord(
                corr_key="sha256:abc",
                direction="client_to_proxy",
                method="tools/call",
                tool_name="echo",
                args_hash="sha256:111",
                payload='{"text":"secret-should-be-stripped-in-non-eval"}',
                latency_ms=None,
                forked=False,
                error=None,
            )
        )
        eid2 = store.record_event(
            EventRecord(
                corr_key="sha256:abc",
                direction="upstream_to_proxy",
                method="tools/call",
                tool_name="echo",
                args_hash="sha256:111",
                payload='{"result":"ok"}',
                latency_ms=1.25,
                forked=False,
                error=None,
            )
        )
        assert eid2 > eid1

        events = store.get_events("sha256:abc")
        assert len(events) == 2
        assert events[0].direction == "client_to_proxy"
        assert events[1].latency_ms == 1.25
        # Non-evaluation mode must never persist raw payload
        assert events[0].payload is None
        assert events[1].payload is None
    finally:
        store.close()


def test_eval_mode_allows_raw_synthetic_payload(tmp_path: Path) -> None:
    db_path = tmp_path / "eval.db"
    store = SQLiteStore(db_path, eval_mode=True)
    try:
        store.apply_migrations(MIGRATIONS_DIR)
        store.ensure_session("sha256:eval", mode_config="block", strategy="stdio_connection")
        store.record_event(
            EventRecord(
                corr_key="sha256:eval",
                direction="client_to_proxy",
                method="tools/call",
                tool_name="echo",
                args_hash="sha256:222",
                payload='{"text":"synthetic"}',
            )
        )
        events = store.get_events("sha256:eval")
        assert len(events) == 1
        assert events[0].payload == '{"text":"synthetic"}'
    finally:
        store.close()


def test_migration_002_upgrades_populated_v1_db_and_backup(tmp_path: Path) -> None:
    """DATABASE.md §5 & §7: 002 upgrades populated v1 DB cleanly and online backup works."""
    v1_only_dir = tmp_path / "m_v1"
    v1_only_dir.mkdir()
    (v1_only_dir / "001_init.sql").write_text(
        (MIGRATIONS_DIR / "001_init.sql").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    db_path = tmp_path / "populated.db"
    store = SQLiteStore(db_path)
    try:
        assert store.apply_migrations(v1_only_dir) == [1]
        store.ensure_session("sha256:pop", mode_config="deceive", strategy="stdio_connection")
        ev_id = store.record_event(
            EventRecord(corr_key="sha256:pop", direction="client_to_proxy", method="tools/call")
        )
        open_fork = store.create_fork("sha256:pop", ev_id)
        closed_fork = store.create_fork("sha256:pop", ev_id)
        store.terminate_fork(closed_fork.id, reason="cap")
        store.upsert_tool_pin(
            server_id="srv",
            tool_name="echo",
            digest="sha256:1234",
            approved_by="op",
        )

        # Now apply remaining migrations from real migrations/
        assert store.apply_migrations(MIGRATIONS_DIR) == [2, 3, 4]
        assert store.get_schema_version() == 4

        reloaded_open = store.get_fork(open_fork.id)
        reloaded_closed = store.get_fork(closed_fork.id)
        assert reloaded_open is not None and reloaded_open.state == "active"
        assert reloaded_closed is not None and reloaded_closed.state == "terminated"

        backup_path = tmp_path / "backup.db"
        store.backup_to(backup_path)
        assert backup_path.is_file()
        assert stat.S_IMODE(backup_path.stat().st_mode) == 0o600
    finally:
        store.close()

    backup_store = SQLiteStore(backup_path)
    try:
        assert backup_store.get_schema_version() == 4
        assert backup_store.get_session("sha256:pop") is not None
    finally:
        backup_store.close()
