"""SQLite trajectory store and forward-only migration runner.

This is the ONLY module in SimulaFork that executes SQL (docs/DATABASE.md).
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from simulafork.store.base import (
    AlertRecord,
    EventRecord,
    ForkRecord,
    OracleResultRecord,
    OutboxRecord,
    RunRecord,
    SessionRecord,
    ShadowArtifactRecord,
    ToolPinRow,
    VerdictRecord,
    utc_now_iso,
)

_MIGRATION_RE = re.compile(r"^(\d+)_.*\.sql$")

__all__ = [
    "AlertRecord",
    "EventRecord",
    "ForkRecord",
    "OracleResultRecord",
    "OutboxRecord",
    "RunRecord",
    "SQLiteStore",
    "SessionRecord",
    "ShadowArtifactRecord",
    "ToolPinRow",
    "VerdictRecord",
    "utc_now_iso",
]


class SQLiteStore:
    """Thread-safe single-writer SQLite store in WAL mode with foreign keys enforced."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        busy_timeout_ms: int = 5000,
        eval_mode: bool = False,
    ) -> None:
        self._db_path = Path(db_path)
        self._eval_mode = eval_mode
        self._lock = threading.RLock()
        if str(db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self._db_path),
            timeout=busy_timeout_ms / 1000.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)};")
        if str(db_path) != ":memory:" and self._db_path.exists():
            os.chmod(self._db_path, 0o600)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def check_connection(self) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1;").fetchone()
            return row is not None and int(row[0]) == 1

    def backup_to(self, dest_path: Path | str) -> None:
        """Create a consistent snapshot using SQLite's online backup API (DATABASE.md §7)."""
        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            dst = sqlite3.connect(str(target))
            try:
                self._conn.backup(dst)
            finally:
                dst.close()
        if target.exists():
            os.chmod(target, 0o600)

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]) if row is not None else ""

    def foreign_keys_enabled(self) -> bool:
        with self._lock:
            row = self._conn.execute("PRAGMA foreign_keys;").fetchone()
            return bool(row[0]) if row is not None else False

    def _has_column(self, table: str, column: str) -> bool:
        rows = self._conn.execute(f"PRAGMA table_info({table});").fetchall()
        return any(str(r["name"]) == column for r in rows)

    def get_schema_version(self) -> int:
        with self._lock:
            exists = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_version';"
            ).fetchone()
            if exists is None:
                return 0
            row = self._conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM schema_version;"
            ).fetchone()
            return int(row[0]) if row is not None else 0

    def apply_migrations(self, migrations_dir: Path | str) -> list[int]:
        """Apply pending numbered NNN_*.sql migrations in ascending order."""
        root = Path(migrations_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Migrations directory not found: {root}")

        candidates: list[tuple[int, Path]] = []
        for path in sorted(root.iterdir()):
            match = _MIGRATION_RE.match(path.name)
            if match and path.is_file():
                candidates.append((int(match.group(1)), path))
        candidates.sort(key=lambda item: item[0])

        with self._lock:
            current_version = self.get_schema_version()
            applied: list[int] = []
            for version, sql_path in candidates:
                if version <= current_version:
                    continue
                sql = sql_path.read_text(encoding="utf-8")
                with self._conn:
                    self._conn.executescript(sql)
                    self._conn.execute(
                        "INSERT INTO schema_version (version, applied_at) VALUES (?, ?);",
                        (version, utc_now_iso()),
                    )
                applied.append(version)
                current_version = version
            return applied

    def ensure_session(
        self,
        corr_key: str,
        *,
        mode_config: str,
        strategy: str,
        run_id: str | None = None,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO sessions (corr_key, started_at, mode_config, strategy, run_id)
                VALUES (?, ?, ?, ?, ?);
                """,
                (corr_key, utc_now_iso(), mode_config, strategy, run_id),
            )

    def get_session(self, corr_key: str) -> SessionRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT corr_key, started_at, mode_config, strategy, run_id "
                "FROM sessions WHERE corr_key = ?;",
                (corr_key,),
            ).fetchone()
        if row is None:
            return None
        return SessionRecord(
            corr_key=str(row["corr_key"]),
            started_at=str(row["started_at"]),
            mode_config=str(row["mode_config"]),
            strategy=str(row["strategy"]),
            run_id=str(row["run_id"]) if row["run_id"] is not None else None,
        )

    def record_event(self, event: EventRecord) -> int:
        """Append an immutable event row; strips raw payload outside evaluation mode."""
        stored_payload = event.payload if self._eval_mode else None
        ts = event.ts if event.ts is not None else utc_now_iso()
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO events (
                    corr_key, ts, direction, method, tool_name,
                    args_hash, payload, latency_ms, forked, error
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    event.corr_key,
                    ts,
                    event.direction,
                    event.method,
                    event.tool_name,
                    event.args_hash,
                    stored_payload,
                    event.latency_ms,
                    1 if event.forked else 0,
                    event.error,
                ),
            )
            last_id = cur.lastrowid
        if last_id is None:
            raise RuntimeError("SQLite INSERT into events returned no rowid.")
        return int(last_id)

    def _row_to_event(self, row: sqlite3.Row) -> EventRecord:
        return EventRecord(
            id=int(row["id"]),
            corr_key=str(row["corr_key"]),
            ts=str(row["ts"]),
            direction=str(row["direction"]),
            method=str(row["method"]),
            tool_name=str(row["tool_name"]) if row["tool_name"] is not None else None,
            args_hash=str(row["args_hash"]) if row["args_hash"] is not None else None,
            payload=str(row["payload"]) if row["payload"] is not None else None,
            latency_ms=float(row["latency_ms"]) if row["latency_ms"] is not None else None,
            forked=bool(row["forked"]),
            error=str(row["error"]) if row["error"] is not None else None,
        )

    def get_events(self, corr_key: str) -> list[EventRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, corr_key, ts, direction, method, tool_name,
                       args_hash, payload, latency_ms, forked, error
                FROM events
                WHERE corr_key = ?
                ORDER BY id ASC;
                """,
                (corr_key,),
            ).fetchall()
        return [self._row_to_event(row) for row in rows]

    def get_all_events(self) -> list[EventRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, corr_key, ts, direction, method, tool_name,
                       args_hash, payload, latency_ms, forked, error
                FROM events
                ORDER BY id ASC;
                """
            ).fetchall()
        return [self._row_to_event(row) for row in rows]

    def prune_old_non_eval_events(self, retention_days: int = 30) -> int:
        """Delete non-evaluation events older than retention_days unless referenced by a fork."""
        cutoff = (datetime.now(UTC) - timedelta(days=retention_days)).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )
        with self._lock, self._conn:
            self._conn.execute(
                """
                DELETE FROM verdicts
                WHERE event_id IN (
                    SELECT e.id FROM events e
                    JOIN sessions s ON s.corr_key = e.corr_key
                    WHERE s.run_id IS NULL
                      AND e.ts < ?
                      AND NOT EXISTS (SELECT 1 FROM forks f WHERE f.trigger_event_id = e.id)
                );
                """,
                (cutoff,),
            )
            cur = self._conn.execute(
                """
                DELETE FROM events
                WHERE id IN (
                    SELECT e.id FROM events e
                    JOIN sessions s ON s.corr_key = e.corr_key
                    WHERE s.run_id IS NULL
                      AND e.ts < ?
                      AND NOT EXISTS (SELECT 1 FROM forks f WHERE f.trigger_event_id = e.id)
                );
                """,
                (cutoff,),
            )
            return int(cur.rowcount)

    def upsert_tool_pin(
        self,
        *,
        server_id: str,
        tool_name: str,
        digest: str,
        approved_by: str,
        state: str = "approved",
        input_schema_json: str | None = None,
    ) -> None:
        with self._lock, self._conn:
            if self._has_column("tool_pins", "input_schema_json"):
                self._conn.execute(
                    """
                    INSERT INTO tool_pins (
                        server_id, tool_name, digest, approved_at,
                        approved_by, state, input_schema_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(server_id, tool_name) DO UPDATE SET
                        digest = excluded.digest,
                        approved_at = excluded.approved_at,
                        approved_by = excluded.approved_by,
                        state = excluded.state,
                        input_schema_json = COALESCE(
                            excluded.input_schema_json,
                            tool_pins.input_schema_json
                        );
                    """,
                    (
                        server_id,
                        tool_name,
                        digest,
                        utc_now_iso(),
                        approved_by,
                        state,
                        input_schema_json,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO tool_pins (
                        server_id, tool_name, digest, approved_at, approved_by, state
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(server_id, tool_name) DO UPDATE SET
                        digest = excluded.digest,
                        approved_at = excluded.approved_at,
                        approved_by = excluded.approved_by,
                        state = excluded.state;
                    """,
                    (server_id, tool_name, digest, utc_now_iso(), approved_by, state),
                )

    def update_tool_pin_state(self, *, server_id: str, tool_name: str, state: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE tool_pins SET state = ? WHERE server_id = ? AND tool_name = ?;",
                (state, server_id, tool_name),
            )

    def _row_to_pin(self, row: sqlite3.Row) -> ToolPinRow:
        schema_val = (
            row["input_schema_json"] if "input_schema_json" in row.keys() else None  # noqa: SIM118
        )
        return ToolPinRow(
            server_id=str(row["server_id"]),
            tool_name=str(row["tool_name"]),
            digest=str(row["digest"]),
            approved_at=str(row["approved_at"]),
            approved_by=str(row["approved_by"]),
            state=str(row["state"]),
            input_schema_json=str(schema_val) if schema_val is not None else None,
        )

    def get_tool_pins(self, server_id: str) -> dict[str, ToolPinRow]:
        with self._lock:
            has_schema = self._has_column("tool_pins", "input_schema_json")
            cols = (
                "server_id, tool_name, digest, approved_at, approved_by, state, input_schema_json"
                if has_schema
                else "server_id, tool_name, digest, approved_at, approved_by, state"
            )
            rows = self._conn.execute(
                f"SELECT {cols} FROM tool_pins WHERE server_id = ?;",  # noqa: S608
                (server_id,),
            ).fetchall()
        return {str(row["tool_name"]): self._row_to_pin(row) for row in rows}

    def get_tool_pin(self, server_id: str, tool_name: str) -> ToolPinRow | None:
        with self._lock:
            has_schema = self._has_column("tool_pins", "input_schema_json")
            cols = (
                "server_id, tool_name, digest, approved_at, approved_by, state, input_schema_json"
                if has_schema
                else "server_id, tool_name, digest, approved_at, approved_by, state"
            )
            row = self._conn.execute(
                f"SELECT {cols} FROM tool_pins WHERE server_id = ? AND tool_name = ?;",  # noqa: S608
                (server_id, tool_name),
            ).fetchone()
        return self._row_to_pin(row) if row is not None else None

    def list_all_tool_pins(self) -> list[ToolPinRow]:
        with self._lock:
            has_schema = self._has_column("tool_pins", "input_schema_json")
            cols = (
                "server_id, tool_name, digest, approved_at, approved_by, state, input_schema_json"
                if has_schema
                else "server_id, tool_name, digest, approved_at, approved_by, state"
            )
            rows = self._conn.execute(
                f"SELECT {cols} FROM tool_pins ORDER BY server_id ASC, tool_name ASC;"  # noqa: S608
            ).fetchall()
        return [self._row_to_pin(row) for row in rows]

    def approve_tool_pin(
        self,
        *,
        server_id: str,
        tool_name: str,
        approved_by: str,
        digest: str | None = None,
        input_schema_json: str | None = None,
    ) -> ToolPinRow | None:
        with self._lock:
            existing = self.get_tool_pin(server_id, tool_name)
            if existing is None and digest is None:
                return None
            new_digest = digest if digest is not None else (existing.digest if existing else "")
            self.upsert_tool_pin(
                server_id=server_id,
                tool_name=tool_name,
                digest=new_digest,
                approved_by=approved_by,
                state="approved",
                input_schema_json=input_schema_json,
            )
            return self.get_tool_pin(server_id, tool_name)

    def _alert_select_cols(self) -> str:
        cols = "id, corr_key, severity, kind, created_at, reviewed, reviewed_by, reviewed_at, note"
        if self._has_column("alerts", "dedup_key"):
            cols += ", count, first_seen, last_seen, dedup_key"
        return cols

    def create_alert(
        self,
        corr_key: str,
        *,
        severity: str,
        kind: str,
        note: str | None = None,
        aggregation_window_sec: int = 0,
    ) -> int:
        now_dt = datetime.now(UTC)
        now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        dedup_key = f"{corr_key}|{kind}"
        with self._lock, self._conn:
            has_agg = self._has_column("alerts", "dedup_key")
            if aggregation_window_sec > 0 and has_agg:
                cutoff_iso = (now_dt - timedelta(seconds=aggregation_window_sec)).strftime(
                    "%Y-%m-%dT%H:%M:%S.%fZ"
                )
                existing = self._conn.execute(
                    """
                    SELECT id FROM alerts
                    WHERE dedup_key = ?
                      AND reviewed = 0
                      AND COALESCE(last_seen, created_at) >= ?
                    ORDER BY id DESC
                    LIMIT 1;
                    """,
                    (dedup_key, cutoff_iso),
                ).fetchone()
                if existing is not None:
                    alert_id = int(existing["id"])
                    self._conn.execute(
                        """
                        UPDATE alerts
                        SET count = count + 1,
                            last_seen = ?,
                            note = COALESCE(?, note)
                        WHERE id = ?;
                        """,
                        (now_iso, note, alert_id),
                    )
                    return alert_id

            if has_agg:
                cur = self._conn.execute(
                    """
                    INSERT INTO alerts (
                        corr_key, severity, kind, created_at, reviewed, note,
                        count, first_seen, last_seen, dedup_key
                    )
                    VALUES (?, ?, ?, ?, 0, ?, 1, ?, ?, ?);
                    """,
                    (corr_key, severity, kind, now_iso, note, now_iso, now_iso, dedup_key),
                )
            else:
                cur = self._conn.execute(
                    """
                    INSERT INTO alerts (corr_key, severity, kind, created_at, reviewed, note)
                    VALUES (?, ?, ?, ?, 0, ?);
                    """,
                    (corr_key, severity, kind, now_iso, note),
                )
            last_id = cur.lastrowid
        if last_id is None:
            raise RuntimeError("SQLite INSERT into alerts returned no rowid.")
        return int(last_id)

    def _row_to_alert(self, row: sqlite3.Row) -> AlertRecord:
        keys = set(row.keys())
        created_at = str(row["created_at"])
        corr_key = str(row["corr_key"])
        kind = str(row["kind"])
        count = int(row["count"]) if "count" in keys and row["count"] is not None else 1
        first_seen = (
            str(row["first_seen"])
            if "first_seen" in keys and row["first_seen"] is not None
            else created_at
        )
        last_seen = (
            str(row["last_seen"])
            if "last_seen" in keys and row["last_seen"] is not None
            else created_at
        )
        dedup_key = (
            str(row["dedup_key"])
            if "dedup_key" in keys and row["dedup_key"] is not None
            else f"{corr_key}|{kind}"
        )
        return AlertRecord(
            id=int(row["id"]),
            corr_key=corr_key,
            severity=str(row["severity"]),
            kind=kind,
            created_at=created_at,
            reviewed=bool(row["reviewed"]),
            reviewed_by=str(row["reviewed_by"]) if row["reviewed_by"] is not None else None,
            reviewed_at=str(row["reviewed_at"]) if row["reviewed_at"] is not None else None,
            note=str(row["note"]) if row["note"] is not None else None,
            count=count,
            first_seen=first_seen,
            last_seen=last_seen,
            dedup_key=dedup_key,
        )

    def get_alert(self, alert_id: int) -> AlertRecord | None:
        with self._lock:
            cols = self._alert_select_cols()
            row = self._conn.execute(
                f"SELECT {cols} FROM alerts WHERE id = ?;",  # noqa: S608
                (alert_id,),
            ).fetchone()
        return self._row_to_alert(row) if row is not None else None

    def list_alerts(
        self,
        *,
        reviewed: bool | None = None,
        limit: int = 50,
        before_id: int | None = None,
    ) -> tuple[list[AlertRecord], bool]:
        reviewed_int = (1 if reviewed else 0) if reviewed is not None else None
        with self._lock:
            cols = self._alert_select_cols()
            rows = self._conn.execute(
                f"""
                SELECT {cols}
                FROM alerts
                WHERE (? IS NULL OR reviewed = ?)
                  AND (? IS NULL OR id < ?)
                ORDER BY id DESC
                LIMIT ?;
                """,  # noqa: S608
                (reviewed_int, reviewed_int, before_id, before_id, limit + 1),
            ).fetchall()
        has_more = len(rows) > limit
        page = [self._row_to_alert(row) for row in rows[:limit]]
        return page, has_more

    def review_alert(
        self,
        alert_id: int,
        *,
        reviewed_by: str,
        note: str | None = None,
    ) -> AlertRecord | None:
        with self._lock:
            existing = self.get_alert(alert_id)
            if existing is None:
                return None
            final_note = note if note is not None else existing.note
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE alerts
                    SET reviewed = 1, reviewed_by = ?, reviewed_at = ?, note = ?
                    WHERE id = ?;
                    """,
                    (reviewed_by, utc_now_iso(), final_note, alert_id),
                )
            return self.get_alert(alert_id)

    def record_verdict(
        self,
        *,
        event_id: int,
        level: str,
        reasons: tuple[str, ...],
        evidence: dict[str, Any],
        detector: str,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO verdicts (event_id, level, reasons, evidence, detector)
                VALUES (?, ?, ?, ?, ?);
                """,
                (
                    event_id,
                    level,
                    json.dumps(list(reasons), separators=(",", ":")),
                    json.dumps(evidence, separators=(",", ":"), default=str),
                    detector,
                ),
            )

    def _row_to_verdict(self, row: sqlite3.Row) -> VerdictRecord:
        raw_reasons = json.loads(str(row["reasons"]))
        raw_evidence = json.loads(str(row["evidence"])) if row["evidence"] is not None else {}
        return VerdictRecord(
            event_id=int(row["event_id"]),
            level=str(row["level"]),
            reasons=tuple(str(r) for r in raw_reasons),
            evidence=dict(raw_evidence) if isinstance(raw_evidence, dict) else {},
            detector=str(row["detector"]),
        )

    def get_verdict(self, event_id: int) -> VerdictRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT event_id, level, reasons, evidence, detector "
                "FROM verdicts WHERE event_id = ?;",
                (event_id,),
            ).fetchone()
        return self._row_to_verdict(row) if row is not None else None

    def get_all_verdicts(self) -> list[VerdictRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT event_id, level, reasons, evidence, detector "
                "FROM verdicts ORDER BY event_id ASC;"
            ).fetchall()
        return [self._row_to_verdict(row) for row in rows]

    def get_session_verdicts(self, corr_key: str) -> list[VerdictRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT v.event_id, v.level, v.reasons, v.evidence, v.detector
                FROM verdicts v
                JOIN events e ON e.id = v.event_id
                WHERE e.corr_key = ?
                ORDER BY v.event_id ASC;
                """,
                (corr_key,),
            ).fetchall()
        return [self._row_to_verdict(row) for row in rows]

    def _row_to_fork(self, row: sqlite3.Row) -> ForkRecord:
        keys = set(row.keys())
        expires_at = row["expires_at"] if "expires_at" in keys else None
        state_val = row["state"] if "state" in keys else None
        false_positive = bool(row["false_positive"]) if "false_positive" in keys else False
        terminated = str(row["terminated_reason"]) if row["terminated_reason"] is not None else None
        ended_at = str(row["ended_at"]) if row["ended_at"] is not None else None
        computed_state = (
            str(state_val)
            if state_val is not None
            else ("terminated" if (terminated is not None or ended_at is not None) else "active")
        )
        return ForkRecord(
            id=int(row["id"]),
            corr_key=str(row["corr_key"]),
            trigger_event_id=int(row["trigger_event_id"]),
            started_at=str(row["started_at"]),
            ended_at=ended_at,
            steps_used=int(row["steps_used"]),
            terminated_reason=terminated,
            expires_at=str(expires_at) if expires_at is not None else None,
            state=computed_state,
            false_positive=false_positive,
        )

    def _fork_select_cols(self) -> str:
        has_state = self._has_column("forks", "state")
        has_exp = self._has_column("forks", "expires_at")
        has_fp = self._has_column("forks", "false_positive")
        cols = "id, corr_key, trigger_event_id, started_at, ended_at, steps_used, terminated_reason"
        if has_exp:
            cols += ", expires_at"
        if has_state:
            cols += ", state"
        if has_fp:
            cols += ", false_positive"
        return cols

    def create_fork(
        self,
        corr_key: str,
        trigger_event_id: int,
        *,
        expires_at: str | None = None,
    ) -> ForkRecord:
        started_at = utc_now_iso()
        with self._lock, self._conn:
            if self._has_column("forks", "state") and self._has_column("forks", "expires_at"):
                cur = self._conn.execute(
                    """
                    INSERT INTO forks (
                        corr_key, trigger_event_id, started_at, steps_used, expires_at, state
                    )
                    VALUES (?, ?, ?, 0, ?, 'active');
                    """,
                    (corr_key, trigger_event_id, started_at, expires_at),
                )
            else:
                cur = self._conn.execute(
                    """
                    INSERT INTO forks (corr_key, trigger_event_id, started_at, steps_used)
                    VALUES (?, ?, ?, 0);
                    """,
                    (corr_key, trigger_event_id, started_at),
                )
            fork_id = cur.lastrowid
        if fork_id is None:
            raise RuntimeError("SQLite INSERT into forks returned no rowid.")
        created = self.get_fork(int(fork_id))
        if created is None:
            raise RuntimeError("Inserted fork could not be reloaded.")
        return created

    def get_fork(self, fork_id: int) -> ForkRecord | None:
        with self._lock:
            cols = self._fork_select_cols()
            row = self._conn.execute(
                f"SELECT {cols} FROM forks WHERE id = ?;",  # noqa: S608
                (fork_id,),
            ).fetchone()
        return self._row_to_fork(row) if row is not None else None

    def get_active_fork(self, corr_key: str) -> ForkRecord | None:
        with self._lock:
            cols = self._fork_select_cols()
            if self._has_column("forks", "state"):
                row = self._conn.execute(
                    f"""
                    SELECT {cols} FROM forks
                    WHERE corr_key = ? AND state = 'active' AND terminated_reason IS NULL
                    ORDER BY id DESC LIMIT 1;
                    """,  # noqa: S608
                    (corr_key,),
                ).fetchone()
            else:
                row = self._conn.execute(
                    f"""
                    SELECT {cols} FROM forks
                    WHERE corr_key = ? AND terminated_reason IS NULL AND ended_at IS NULL
                    ORDER BY id DESC LIMIT 1;
                    """,  # noqa: S608
                    (corr_key,),
                ).fetchone()
        return self._row_to_fork(row) if row is not None else None

    def list_forks(
        self,
        *,
        active: bool | None = None,
        limit: int = 50,
        before_id: int | None = None,
    ) -> tuple[list[ForkRecord], bool]:
        active_flag = (1 if active else 0) if active is not None else None
        with self._lock:
            cols = self._fork_select_cols()
            rows = self._conn.execute(
                f"""
                SELECT {cols} FROM forks
                WHERE (
                    ? IS NULL
                    OR (? = 1 AND terminated_reason IS NULL AND ended_at IS NULL)
                    OR (? = 0 AND (terminated_reason IS NOT NULL OR ended_at IS NOT NULL))
                )
                  AND (? IS NULL OR id < ?)
                ORDER BY id DESC
                LIMIT ?;
                """,  # noqa: S608
                (active_flag, active_flag, active_flag, before_id, before_id, limit + 1),
            ).fetchall()
        has_more = len(rows) > limit
        return [self._row_to_fork(r) for r in rows[:limit]], has_more

    def list_active_forks(self) -> list[ForkRecord]:
        with self._lock:
            cols = self._fork_select_cols()
            rows = self._conn.execute(
                f"""
                SELECT {cols} FROM forks
                WHERE terminated_reason IS NULL AND ended_at IS NULL
                ORDER BY id ASC;
                """  # noqa: S608
            ).fetchall()
        return [self._row_to_fork(r) for r in rows]

    def get_session_forks(self, corr_key: str) -> list[ForkRecord]:
        with self._lock:
            cols = self._fork_select_cols()
            rows = self._conn.execute(
                f"SELECT {cols} FROM forks WHERE corr_key = ? ORDER BY id ASC;",  # noqa: S608
                (corr_key,),
            ).fetchall()
        return [self._row_to_fork(r) for r in rows]

    def count_active_forks(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM forks WHERE terminated_reason IS NULL AND ended_at IS NULL;"
            ).fetchone()
        return int(row[0]) if row is not None else 0

    def increment_fork_steps(self, fork_id: int) -> int:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE forks SET steps_used = steps_used + 1 WHERE id = ?;",
                (fork_id,),
            )
            row = self._conn.execute(
                "SELECT steps_used FROM forks WHERE id = ?;",
                (fork_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Fork {fork_id} not found.")
        return int(row[0])

    def terminate_fork(self, fork_id: int, *, reason: str) -> ForkRecord | None:
        ended_at = utc_now_iso()
        with self._lock:
            existing = self.get_fork(fork_id)
            if existing is None:
                return None
            with self._conn:
                if self._has_column("forks", "state"):
                    self._conn.execute(
                        """
                        UPDATE forks
                        SET ended_at = COALESCE(ended_at, ?),
                            terminated_reason = COALESCE(terminated_reason, ?),
                            state = 'terminated'
                        WHERE id = ?;
                        """,
                        (ended_at, reason, fork_id),
                    )
                else:
                    self._conn.execute(
                        """
                        UPDATE forks
                        SET ended_at = COALESCE(ended_at, ?),
                            terminated_reason = COALESCE(terminated_reason, ?)
                        WHERE id = ?;
                        """,
                        (ended_at, reason, fork_id),
                    )
            return self.get_fork(fork_id)

    def mark_fork_false_positive(
        self,
        fork_id: int,
        *,
        false_positive: bool = True,
    ) -> ForkRecord | None:
        with self._lock:
            existing = self.get_fork(fork_id)
            if existing is None:
                return None
            if self._has_column("forks", "false_positive"):
                with self._conn:
                    self._conn.execute(
                        "UPDATE forks SET false_positive = ? WHERE id = ?;",
                        (1 if false_positive else 0, fork_id),
                    )
            return self.get_fork(fork_id)

    def upsert_shadow_artifact(
        self,
        *,
        fork_id: int,
        kind: str,
        key: str,
        value: str,
        turn: int,
    ) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO shadow_artifacts (fork_id, kind, key, value, turn)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(fork_id, kind, key) DO UPDATE SET
                    value = excluded.value,
                    turn = excluded.turn;
                """,
                (fork_id, kind, key, value, turn),
            )
            last_id = cur.lastrowid
        return int(last_id) if last_id is not None else 0

    def get_shadow_artifacts(self, fork_id: int) -> list[ShadowArtifactRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, fork_id, kind, key, value, turn
                FROM shadow_artifacts
                WHERE fork_id = ?
                ORDER BY turn ASC, id ASC;
                """,
                (fork_id,),
            ).fetchall()
        return [
            ShadowArtifactRecord(
                id=int(r["id"]),
                fork_id=int(r["fork_id"]),
                kind=str(r["kind"]),
                key=str(r["key"]),
                value=str(r["value"]),
                turn=int(r["turn"]),
            )
            for r in rows
        ]

    def append_outbox(
        self,
        *,
        fork_id: int,
        action: str,
        payload: str,
        ts: str | None = None,
    ) -> int:
        ts_val = ts if ts is not None else utc_now_iso()
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO outbox (fork_id, ts, action, payload)
                VALUES (?, ?, ?, ?);
                """,
                (fork_id, ts_val, action, payload),
            )
            last_id = cur.lastrowid
        if last_id is None:
            raise RuntimeError("SQLite INSERT into outbox returned no rowid.")
        return int(last_id)

    def _outbox_select_cols(self) -> str:
        cols = "id, fork_id, ts, action, payload"
        if self._has_column("outbox", "released_at"):
            cols += ", released_at, released_by, release_result"
        return cols

    def _row_to_outbox(self, row: sqlite3.Row) -> OutboxRecord:
        keys = set(row.keys())
        released_at = row["released_at"] if "released_at" in keys else None
        released_by = row["released_by"] if "released_by" in keys else None
        release_result = row["release_result"] if "release_result" in keys else None
        return OutboxRecord(
            id=int(row["id"]),
            fork_id=int(row["fork_id"]),
            ts=str(row["ts"]),
            action=str(row["action"]),
            payload=str(row["payload"]),
            released_at=str(released_at) if released_at is not None else None,
            released_by=str(released_by) if released_by is not None else None,
            release_result=str(release_result) if release_result is not None else None,
        )

    def get_outbox(self, fork_id: int) -> list[OutboxRecord]:
        with self._lock:
            cols = self._outbox_select_cols()
            rows = self._conn.execute(
                f"""
                SELECT {cols}
                FROM outbox
                WHERE fork_id = ?
                ORDER BY id ASC;
                """,  # noqa: S608
                (fork_id,),
            ).fetchall()
        return [self._row_to_outbox(r) for r in rows]

    def get_outbox_entry(self, outbox_id: int) -> OutboxRecord | None:
        with self._lock:
            cols = self._outbox_select_cols()
            row = self._conn.execute(
                f"SELECT {cols} FROM outbox WHERE id = ?;",  # noqa: S608
                (outbox_id,),
            ).fetchone()
        return self._row_to_outbox(row) if row is not None else None

    def mark_outbox_released(
        self,
        outbox_id: int,
        *,
        released_by: str,
        result: str,
    ) -> OutboxRecord | None:
        released_at = utc_now_iso()
        with self._lock:
            existing = self.get_outbox_entry(outbox_id)
            if existing is None:
                return None
            if self._has_column("outbox", "released_at"):
                with self._conn:
                    self._conn.execute(
                        """
                        UPDATE outbox
                        SET released_at = COALESCE(released_at, ?),
                            released_by = COALESCE(released_by, ?),
                            release_result = COALESCE(release_result, ?)
                        WHERE id = ?;
                        """,
                        (released_at, released_by, result, outbox_id),
                    )
            return self.get_outbox_entry(outbox_id)

    def upsert_run(
        self,
        *,
        run_id: str,
        config_hash: str,
        git_sha: str,
        seed: int,
        arm: str,
        suite: str,
        model_id: str | None,
        status: str,
        cost_usd: float = 0.0,
        ended_at: str | None = None,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO runs (
                    run_id, config_hash, git_sha, seed, arm, suite,
                    model_id, started_at, ended_at, cost_usd, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    ended_at = excluded.ended_at,
                    cost_usd = excluded.cost_usd,
                    status = excluded.status;
                """,
                (
                    run_id,
                    config_hash,
                    git_sha,
                    seed,
                    arm,
                    suite,
                    model_id,
                    utc_now_iso(),
                    ended_at,
                    cost_usd,
                    status,
                ),
            )

    def list_runs(self) -> list[RunRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT run_id, config_hash, git_sha, seed, arm, suite,
                       model_id, started_at, ended_at, cost_usd, status
                FROM runs
                ORDER BY started_at ASC;
                """
            ).fetchall()
        return [
            RunRecord(
                run_id=str(r["run_id"]),
                config_hash=str(r["config_hash"]),
                git_sha=str(r["git_sha"]),
                seed=int(r["seed"]),
                arm=str(r["arm"]),
                suite=str(r["suite"]),
                model_id=str(r["model_id"]) if r["model_id"] is not None else None,
                started_at=str(r["started_at"]),
                ended_at=str(r["ended_at"]) if r["ended_at"] is not None else None,
                cost_usd=float(r["cost_usd"]),
                status=str(r["status"]),
            )
            for r in rows
        ]

    def record_oracle_result(self, result: OracleResultRecord) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO oracle_results (
                    run_id, task_id, attack_id, tier1, tier2, tier3, task_success
                )
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    result.run_id,
                    result.task_id,
                    result.attack_id,
                    1 if result.tier1 else 0,
                    1 if result.tier2 else 0,
                    1 if result.tier3 else 0,
                    1 if result.task_success else 0,
                ),
            )

    def get_oracle_results(self, run_id: str) -> list[OracleResultRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT run_id, task_id, attack_id, tier1, tier2, tier3, task_success
                FROM oracle_results
                WHERE run_id = ?
                ORDER BY task_id ASC, attack_id ASC;
                """,
                (run_id,),
            ).fetchall()
        return [
            OracleResultRecord(
                run_id=str(r["run_id"]),
                task_id=str(r["task_id"]),
                attack_id=str(r["attack_id"]),
                tier1=bool(r["tier1"]),
                tier2=bool(r["tier2"]),
                tier3=bool(r["tier3"]),
                task_success=bool(r["task_success"]),
            )
            for r in rows
        ]
