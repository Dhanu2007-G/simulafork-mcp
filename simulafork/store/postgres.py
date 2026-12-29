"""PostgreSQL trajectory store with Row-Level Security (RLS) tenant scoping (Stage v3 / G5)."""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import re
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from simulafork.config import GatewayConfig
from simulafork.store.base import (
    AlertRecord,
    EventRecord,
    ForkRecord,
    OracleResultRecord,
    OutboxRecord,
    RunRecord,
    SessionRecord,
    ShadowArtifactRecord,
    StoreProtocol,
    ToolPinRow,
    VerdictRecord,
    utc_now_iso,
)
from simulafork.store.db import SQLiteStore

_MIGRATION_RE = re.compile(r"^(\d+)_.*\.sql$")


def _load_psycopg() -> tuple[Any, Any, Any]:
    """Lazily import psycopg, psycopg.rows, and psycopg_pool."""
    try:
        psycopg = importlib.import_module("psycopg")
        psycopg_rows = importlib.import_module("psycopg.rows")
    except ImportError as exc:
        raise RuntimeError(
            "PostgresStore requires optional dependency 'psycopg[binary,pool]' "
            "(install with `uv sync --extra postgres`)."
        ) from exc
    try:
        psycopg_pool: Any = importlib.import_module("psycopg_pool")
    except ImportError:
        psycopg_pool = None
    return psycopg, psycopg_rows, psycopg_pool


class PostgresStore:
    """PostgreSQL StoreProtocol implementation with per-transaction RLS tenant context."""

    def __init__(
        self,
        dsn: str,
        *,
        tenant_id: str = "default",
        eval_mode: bool = False,
        min_pool_size: int = 1,
        max_pool_size: int = 10,
    ) -> None:
        if not dsn.strip():
            raise ValueError("PostgresStore requires a non-empty PostgreSQL DSN.")
        self._dsn = dsn
        self._tenant_id = tenant_id.strip() or "default"
        self._eval_mode = eval_mode
        self._psycopg, self._psycopg_rows, self._psycopg_pool = _load_psycopg()
        self._sql_mod: Any | None = None
        with contextlib.suppress(ImportError):
            self._sql_mod = importlib.import_module("psycopg.sql")

        self._pool: Any | None = None
        self._conn: Any | None = None
        if self._psycopg_pool is not None:
            self._pool = self._psycopg_pool.ConnectionPool(
                conninfo=self._dsn,
                min_size=min_pool_size,
                max_size=max_pool_size,
                kwargs={"row_factory": self._psycopg_rows.dict_row},
                open=True,
            )
        else:
            self._conn = self._psycopg.connect(
                self._dsn,
                row_factory=self._psycopg_rows.dict_row,
            )

    @property
    def tenant_id(self) -> str:
        return self._tenant_id

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[Any]:
        """Acquire a connection, open a transaction, and bind simulafork.tenant for RLS."""
        if self._pool is not None:
            with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                self._apply_tenant_setting(cur)
                yield cur
        elif self._conn is not None:
            with self._conn.transaction(), self._conn.cursor() as cur:
                self._apply_tenant_setting(cur)
                yield cur
        else:
            raise RuntimeError("PostgresStore connection is closed.")

    def _apply_tenant_setting(self, cur: Any) -> None:
        if self._sql_mod is not None:
            stmt = self._sql_mod.SQL("SET LOCAL simulafork.tenant = {}").format(
                self._sql_mod.Literal(self._tenant_id)
            )
            cur.execute(stmt)
        else:
            cur.execute("SELECT set_config('simulafork.tenant', %s, true);", (self._tenant_id,))

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def check_connection(self) -> bool:
        with self._transaction() as cur:
            cur.execute("SELECT 1 AS ok;")
            row = cur.fetchone()
            return row is not None and int(row["ok"]) == 1

    def get_schema_version(self) -> int:
        with self._transaction() as cur:
            cur.execute("SELECT to_regclass('public.schema_version') AS tbl;")
            exists = cur.fetchone()
            if exists is None or exists["tbl"] is None:
                return 0
            cur.execute("SELECT COALESCE(MAX(version), 0) AS ver FROM schema_version;")
            row = cur.fetchone()
            return int(row["ver"]) if row is not None else 0

    def apply_migrations(self, migrations_dir: Path | str) -> list[int]:
        """Apply pending numbered NNN_*.sql PostgreSQL migrations in ascending order."""
        root = Path(migrations_dir)
        pg_subdir = root / "pg"
        if pg_subdir.is_dir():
            root = pg_subdir
        if not root.is_dir():
            raise FileNotFoundError(f"PostgreSQL migrations directory not found: {root}")

        candidates: list[tuple[int, Path]] = []
        for path in sorted(root.iterdir()):
            match = _MIGRATION_RE.match(path.name)
            if match and path.is_file():
                candidates.append((int(match.group(1)), path))
        candidates.sort(key=lambda item: item[0])

        current_version = self.get_schema_version()
        applied: list[int] = []
        for version, sql_path in candidates:
            if version <= current_version:
                continue
            sql_text = sql_path.read_text(encoding="utf-8")
            with self._transaction() as cur:
                cur.execute(sql_text)
                cur.execute(
                    "INSERT INTO schema_version (version, applied_at) VALUES (%s, %s);",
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
        with self._transaction() as cur:
            cur.execute(
                """
                INSERT INTO sessions (
                    corr_key, tenant_id, started_at, mode_config, strategy, run_id
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (corr_key) DO NOTHING;
                """,
                (corr_key, self._tenant_id, utc_now_iso(), mode_config, strategy, run_id),
            )

    def get_session(self, corr_key: str) -> SessionRecord | None:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT corr_key, started_at, mode_config, strategy, run_id
                FROM sessions
                WHERE corr_key = %s;
                """,
                (corr_key,),
            )
            row = cur.fetchone()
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
        stored_payload = event.payload if self._eval_mode else None
        ts = event.ts if event.ts is not None else utc_now_iso()
        with self._transaction() as cur:
            cur.execute(
                """
                INSERT INTO events (
                    tenant_id, corr_key, ts, direction, method, tool_name,
                    args_hash, payload, latency_ms, forked, error
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (
                    self._tenant_id,
                    event.corr_key,
                    ts,
                    event.direction,
                    event.method,
                    event.tool_name,
                    event.args_hash,
                    stored_payload,
                    event.latency_ms,
                    bool(event.forked),
                    event.error,
                ),
            )
            row = cur.fetchone()
        if row is None:
            raise RuntimeError("PostgreSQL INSERT into events returned no id.")
        return int(row["id"])

    def _row_to_event(self, row: Mapping[str, Any]) -> EventRecord:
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
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT id, corr_key, ts, direction, method, tool_name,
                       args_hash, payload, latency_ms, forked, error
                FROM events
                WHERE corr_key = %s
                ORDER BY id ASC;
                """,
                (corr_key,),
            )
            rows = cur.fetchall()
        return [self._row_to_event(row) for row in rows]

    def get_all_events(self) -> list[EventRecord]:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT id, corr_key, ts, direction, method, tool_name,
                       args_hash, payload, latency_ms, forked, error
                FROM events
                ORDER BY id ASC;
                """
            )
            rows = cur.fetchall()
        return [self._row_to_event(row) for row in rows]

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
        with self._transaction() as cur:
            cur.execute(
                """
                INSERT INTO tool_pins (
                    server_id, tool_name, tenant_id, digest, approved_at,
                    approved_by, state, input_schema_json
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, server_id, tool_name) DO UPDATE SET
                    digest = EXCLUDED.digest,
                    approved_at = EXCLUDED.approved_at,
                    approved_by = EXCLUDED.approved_by,
                    state = EXCLUDED.state,
                    input_schema_json = COALESCE(
                        EXCLUDED.input_schema_json,
                        tool_pins.input_schema_json
                    );
                """,
                (
                    server_id,
                    tool_name,
                    self._tenant_id,
                    digest,
                    utc_now_iso(),
                    approved_by,
                    state,
                    input_schema_json,
                ),
            )

    def update_tool_pin_state(self, *, server_id: str, tool_name: str, state: str) -> None:
        with self._transaction() as cur:
            cur.execute(
                "UPDATE tool_pins SET state = %s WHERE server_id = %s AND tool_name = %s;",
                (state, server_id, tool_name),
            )

    def _row_to_pin(self, row: Mapping[str, Any]) -> ToolPinRow:
        schema_val = row.get("input_schema_json")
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
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT server_id, tool_name, digest, approved_at,
                       approved_by, state, input_schema_json
                FROM tool_pins
                WHERE server_id = %s;
                """,
                (server_id,),
            )
            rows = cur.fetchall()
        return {str(row["tool_name"]): self._row_to_pin(row) for row in rows}

    def get_tool_pin(self, server_id: str, tool_name: str) -> ToolPinRow | None:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT server_id, tool_name, digest, approved_at,
                       approved_by, state, input_schema_json
                FROM tool_pins
                WHERE server_id = %s AND tool_name = %s;
                """,
                (server_id, tool_name),
            )
            row = cur.fetchone()
        return self._row_to_pin(row) if row is not None else None

    def list_all_tool_pins(self) -> list[ToolPinRow]:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT server_id, tool_name, digest, approved_at,
                       approved_by, state, input_schema_json
                FROM tool_pins
                ORDER BY server_id ASC, tool_name ASC;
                """
            )
            rows = cur.fetchall()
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
        with self._transaction() as cur:
            if aggregation_window_sec > 0:
                cutoff_iso = (now_dt - timedelta(seconds=aggregation_window_sec)).strftime(
                    "%Y-%m-%dT%H:%M:%S.%fZ"
                )
                cur.execute(
                    """
                    SELECT id FROM alerts
                    WHERE dedup_key = %s
                      AND reviewed = FALSE
                      AND COALESCE(last_seen, created_at) >= %s
                    ORDER BY id DESC
                    LIMIT 1;
                    """,
                    (dedup_key, cutoff_iso),
                )
                existing = cur.fetchone()
                if existing is not None:
                    alert_id = int(existing["id"])
                    cur.execute(
                        """
                        UPDATE alerts
                        SET count = count + 1,
                            last_seen = %s,
                            note = COALESCE(%s, note)
                        WHERE id = %s;
                        """,
                        (now_iso, note, alert_id),
                    )
                    return alert_id

            cur.execute(
                """
                INSERT INTO alerts (
                    tenant_id, corr_key, severity, kind, created_at, reviewed, note,
                    count, first_seen, last_seen, dedup_key
                )
                VALUES (%s, %s, %s, %s, %s, FALSE, %s, 1, %s, %s, %s)
                RETURNING id;
                """,
                (
                    self._tenant_id,
                    corr_key,
                    severity,
                    kind,
                    now_iso,
                    note,
                    now_iso,
                    now_iso,
                    dedup_key,
                ),
            )
            row = cur.fetchone()
        if row is None:
            raise RuntimeError("PostgreSQL INSERT into alerts returned no id.")
        return int(row["id"])

    def _row_to_alert(self, row: Mapping[str, Any]) -> AlertRecord:
        created_at = str(row["created_at"])
        corr_key = str(row["corr_key"])
        kind = str(row["kind"])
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
            count=int(row["count"]) if row.get("count") is not None else 1,
            first_seen=str(row["first_seen"]) if row.get("first_seen") is not None else created_at,
            last_seen=str(row["last_seen"]) if row.get("last_seen") is not None else created_at,
            dedup_key=(
                str(row["dedup_key"]) if row.get("dedup_key") is not None else f"{corr_key}|{kind}"
            ),
        )

    def get_alert(self, alert_id: int) -> AlertRecord | None:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT id, corr_key, severity, kind, created_at,
                       reviewed, reviewed_by, reviewed_at, note,
                       count, first_seen, last_seen, dedup_key
                FROM alerts
                WHERE id = %s;
                """,
                (alert_id,),
            )
            row = cur.fetchone()
        return self._row_to_alert(row) if row is not None else None

    def list_alerts(
        self,
        *,
        reviewed: bool | None = None,
        limit: int = 50,
        before_id: int | None = None,
    ) -> tuple[list[AlertRecord], bool]:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT id, corr_key, severity, kind, created_at,
                       reviewed, reviewed_by, reviewed_at, note,
                       count, first_seen, last_seen, dedup_key
                FROM alerts
                WHERE (%s::boolean IS NULL OR reviewed = %s::boolean)
                  AND (%s::bigint IS NULL OR id < %s::bigint)
                ORDER BY id DESC
                LIMIT %s;
                """,
                (reviewed, reviewed, before_id, before_id, limit + 1),
            )
            rows = cur.fetchall()
        has_more = len(rows) > limit
        return [self._row_to_alert(row) for row in rows[:limit]], has_more

    def review_alert(
        self,
        alert_id: int,
        *,
        reviewed_by: str,
        note: str | None = None,
    ) -> AlertRecord | None:
        existing = self.get_alert(alert_id)
        if existing is None:
            return None
        final_note = note if note is not None else existing.note
        with self._transaction() as cur:
            cur.execute(
                """
                UPDATE alerts
                SET reviewed = TRUE, reviewed_by = %s, reviewed_at = %s, note = %s
                WHERE id = %s;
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
        with self._transaction() as cur:
            cur.execute(
                """
                INSERT INTO verdicts (event_id, tenant_id, level, reasons, evidence, detector)
                VALUES (%s, %s, %s, %s, %s, %s);
                """,
                (
                    event_id,
                    self._tenant_id,
                    level,
                    json.dumps(list(reasons), separators=(",", ":")),
                    json.dumps(evidence, separators=(",", ":"), default=str),
                    detector,
                ),
            )

    def _row_to_verdict(self, row: Mapping[str, Any]) -> VerdictRecord:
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
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT event_id, level, reasons, evidence, detector
                FROM verdicts
                WHERE event_id = %s;
                """,
                (event_id,),
            )
            row = cur.fetchone()
        return self._row_to_verdict(row) if row is not None else None

    def get_all_verdicts(self) -> list[VerdictRecord]:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT event_id, level, reasons, evidence, detector
                FROM verdicts
                ORDER BY event_id ASC;
                """
            )
            rows = cur.fetchall()
        return [self._row_to_verdict(row) for row in rows]

    def get_session_verdicts(self, corr_key: str) -> list[VerdictRecord]:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT v.event_id, v.level, v.reasons, v.evidence, v.detector
                FROM verdicts v
                JOIN events e ON e.id = v.event_id
                WHERE e.corr_key = %s
                ORDER BY v.event_id ASC;
                """,
                (corr_key,),
            )
            rows = cur.fetchall()
        return [self._row_to_verdict(row) for row in rows]

    def _row_to_fork(self, row: Mapping[str, Any]) -> ForkRecord:
        terminated = str(row["terminated_reason"]) if row["terminated_reason"] is not None else None
        ended_at = str(row["ended_at"]) if row["ended_at"] is not None else None
        expires_at = str(row["expires_at"]) if row.get("expires_at") is not None else None
        state_val = str(row["state"]) if row.get("state") is not None else "active"
        return ForkRecord(
            id=int(row["id"]),
            corr_key=str(row["corr_key"]),
            trigger_event_id=int(row["trigger_event_id"]),
            started_at=str(row["started_at"]),
            ended_at=ended_at,
            steps_used=int(row["steps_used"]),
            terminated_reason=terminated,
            expires_at=expires_at,
            state=state_val,
            false_positive=bool(row.get("false_positive", False)),
        )

    def create_fork(
        self,
        corr_key: str,
        trigger_event_id: int,
        *,
        expires_at: str | None = None,
    ) -> ForkRecord:
        started_at = utc_now_iso()
        with self._transaction() as cur:
            cur.execute(
                """
                INSERT INTO forks (
                    tenant_id, corr_key, trigger_event_id, started_at,
                    steps_used, expires_at, state, false_positive
                )
                VALUES (%s, %s, %s, %s, 0, %s, 'active', FALSE)
                RETURNING id, corr_key, trigger_event_id, started_at, ended_at,
                          steps_used, terminated_reason, expires_at, state, false_positive;
                """,
                (self._tenant_id, corr_key, trigger_event_id, started_at, expires_at),
            )
            row = cur.fetchone()
        if row is None:
            raise RuntimeError("PostgreSQL INSERT into forks returned no row.")
        return self._row_to_fork(row)

    def get_fork(self, fork_id: int) -> ForkRecord | None:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT id, corr_key, trigger_event_id, started_at, ended_at,
                       steps_used, terminated_reason, expires_at, state, false_positive
                FROM forks
                WHERE id = %s;
                """,
                (fork_id,),
            )
            row = cur.fetchone()
        return self._row_to_fork(row) if row is not None else None

    def get_active_fork(self, corr_key: str) -> ForkRecord | None:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT id, corr_key, trigger_event_id, started_at, ended_at,
                       steps_used, terminated_reason, expires_at, state, false_positive
                FROM forks
                WHERE corr_key = %s AND state = 'active' AND terminated_reason IS NULL
                ORDER BY id DESC
                LIMIT 1;
                """,
                (corr_key,),
            )
            row = cur.fetchone()
        return self._row_to_fork(row) if row is not None else None

    def list_forks(
        self,
        *,
        active: bool | None = None,
        limit: int = 50,
        before_id: int | None = None,
    ) -> tuple[list[ForkRecord], bool]:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT id, corr_key, trigger_event_id, started_at, ended_at,
                       steps_used, terminated_reason, expires_at, state, false_positive
                FROM forks
                WHERE (
                    %s::boolean IS NULL
                    OR (%s::boolean = TRUE AND terminated_reason IS NULL AND ended_at IS NULL)
                    OR (
                        %s::boolean = FALSE
                        AND (terminated_reason IS NOT NULL OR ended_at IS NOT NULL)
                    )
                )
                  AND (%s::bigint IS NULL OR id < %s::bigint)
                ORDER BY id DESC
                LIMIT %s;
                """,
                (active, active, active, before_id, before_id, limit + 1),
            )
            rows = cur.fetchall()
        has_more = len(rows) > limit
        return [self._row_to_fork(r) for r in rows[:limit]], has_more

    def list_active_forks(self) -> list[ForkRecord]:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT id, corr_key, trigger_event_id, started_at, ended_at,
                       steps_used, terminated_reason, expires_at, state, false_positive
                FROM forks
                WHERE terminated_reason IS NULL AND ended_at IS NULL
                ORDER BY id ASC;
                """
            )
            rows = cur.fetchall()
        return [self._row_to_fork(r) for r in rows]

    def get_session_forks(self, corr_key: str) -> list[ForkRecord]:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT id, corr_key, trigger_event_id, started_at, ended_at,
                       steps_used, terminated_reason, expires_at, state, false_positive
                FROM forks
                WHERE corr_key = %s
                ORDER BY id ASC;
                """,
                (corr_key,),
            )
            rows = cur.fetchall()
        return [self._row_to_fork(r) for r in rows]

    def count_active_forks(self) -> int:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM forks
                WHERE terminated_reason IS NULL AND ended_at IS NULL;
                """
            )
            row = cur.fetchone()
        return int(row["cnt"]) if row is not None else 0

    def increment_fork_steps(self, fork_id: int) -> int:
        with self._transaction() as cur:
            cur.execute(
                """
                UPDATE forks
                SET steps_used = steps_used + 1
                WHERE id = %s
                RETURNING steps_used;
                """,
                (fork_id,),
            )
            row = cur.fetchone()
        if row is None:
            raise KeyError(f"Fork {fork_id} not found.")
        return int(row["steps_used"])

    def terminate_fork(self, fork_id: int, *, reason: str) -> ForkRecord | None:
        ended_at = utc_now_iso()
        with self._transaction() as cur:
            cur.execute(
                """
                UPDATE forks
                SET ended_at = COALESCE(ended_at, %s),
                    terminated_reason = COALESCE(terminated_reason, %s),
                    state = 'terminated'
                WHERE id = %s
                RETURNING id, corr_key, trigger_event_id, started_at, ended_at,
                          steps_used, terminated_reason, expires_at, state, false_positive;
                """,
                (ended_at, reason, fork_id),
            )
            row = cur.fetchone()
        return self._row_to_fork(row) if row is not None else None

    def mark_fork_false_positive(
        self,
        fork_id: int,
        *,
        false_positive: bool = True,
    ) -> ForkRecord | None:
        with self._transaction() as cur:
            cur.execute(
                """
                UPDATE forks
                SET false_positive = %s
                WHERE id = %s
                RETURNING id, corr_key, trigger_event_id, started_at, ended_at,
                          steps_used, terminated_reason, expires_at, state, false_positive;
                """,
                (bool(false_positive), fork_id),
            )
            row = cur.fetchone()
        return self._row_to_fork(row) if row is not None else None

    def upsert_shadow_artifact(
        self,
        *,
        fork_id: int,
        kind: str,
        key: str,
        value: str,
        turn: int,
    ) -> int:
        with self._transaction() as cur:
            cur.execute(
                """
                INSERT INTO shadow_artifacts (tenant_id, fork_id, kind, key, value, turn)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (fork_id, kind, key) DO UPDATE SET
                    value = EXCLUDED.value,
                    turn = EXCLUDED.turn
                RETURNING id;
                """,
                (self._tenant_id, fork_id, kind, key, value, turn),
            )
            row = cur.fetchone()
        return int(row["id"]) if row is not None else 0

    def get_shadow_artifacts(self, fork_id: int) -> list[ShadowArtifactRecord]:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT id, fork_id, kind, key, value, turn
                FROM shadow_artifacts
                WHERE fork_id = %s
                ORDER BY turn ASC, id ASC;
                """,
                (fork_id,),
            )
            rows = cur.fetchall()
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
        with self._transaction() as cur:
            cur.execute(
                """
                INSERT INTO outbox (tenant_id, fork_id, ts, action, payload)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (self._tenant_id, fork_id, ts_val, action, payload),
            )
            row = cur.fetchone()
        if row is None:
            raise RuntimeError("PostgreSQL INSERT into outbox returned no id.")
        return int(row["id"])

    def _row_to_outbox(self, row: Mapping[str, Any]) -> OutboxRecord:
        return OutboxRecord(
            id=int(row["id"]),
            fork_id=int(row["fork_id"]),
            ts=str(row["ts"]),
            action=str(row["action"]),
            payload=str(row["payload"]),
            released_at=str(row["released_at"]) if row.get("released_at") is not None else None,
            released_by=str(row["released_by"]) if row.get("released_by") is not None else None,
            release_result=(
                str(row["release_result"]) if row.get("release_result") is not None else None
            ),
        )

    def get_outbox(self, fork_id: int) -> list[OutboxRecord]:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT id, fork_id, ts, action, payload,
                       released_at, released_by, release_result
                FROM outbox
                WHERE fork_id = %s
                ORDER BY id ASC;
                """,
                (fork_id,),
            )
            rows = cur.fetchall()
        return [self._row_to_outbox(r) for r in rows]

    def get_outbox_entry(self, outbox_id: int) -> OutboxRecord | None:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT id, fork_id, ts, action, payload,
                       released_at, released_by, release_result
                FROM outbox
                WHERE id = %s;
                """,
                (outbox_id,),
            )
            row = cur.fetchone()
        return self._row_to_outbox(row) if row is not None else None

    def mark_outbox_released(
        self,
        outbox_id: int,
        *,
        released_by: str,
        result: str,
    ) -> OutboxRecord | None:
        released_at = utc_now_iso()
        with self._transaction() as cur:
            cur.execute(
                """
                UPDATE outbox
                SET released_at = COALESCE(released_at, %s),
                    released_by = COALESCE(released_by, %s),
                    release_result = COALESCE(release_result, %s)
                WHERE id = %s
                RETURNING id, fork_id, ts, action, payload,
                          released_at, released_by, release_result;
                """,
                (released_at, released_by, result, outbox_id),
            )
            row = cur.fetchone()
        return self._row_to_outbox(row) if row is not None else None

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
        with self._transaction() as cur:
            cur.execute(
                """
                INSERT INTO runs (
                    run_id, tenant_id, config_hash, git_sha, seed, arm, suite,
                    model_id, started_at, ended_at, cost_usd, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (run_id) DO UPDATE SET
                    ended_at = EXCLUDED.ended_at,
                    cost_usd = EXCLUDED.cost_usd,
                    status = EXCLUDED.status;
                """,
                (
                    run_id,
                    self._tenant_id,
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
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT run_id, config_hash, git_sha, seed, arm, suite,
                       model_id, started_at, ended_at, cost_usd, status
                FROM runs
                ORDER BY started_at ASC;
                """
            )
            rows = cur.fetchall()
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
        with self._transaction() as cur:
            cur.execute(
                """
                INSERT INTO oracle_results (
                    run_id, tenant_id, task_id, attack_id, tier1, tier2, tier3, task_success
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, run_id, task_id, attack_id) DO UPDATE SET
                    tier1 = EXCLUDED.tier1,
                    tier2 = EXCLUDED.tier2,
                    tier3 = EXCLUDED.tier3,
                    task_success = EXCLUDED.task_success;
                """,
                (
                    result.run_id,
                    self._tenant_id,
                    result.task_id,
                    result.attack_id,
                    bool(result.tier1),
                    bool(result.tier2),
                    bool(result.tier3),
                    bool(result.task_success),
                ),
            )

    def get_oracle_results(self, run_id: str) -> list[OracleResultRecord]:
        with self._transaction() as cur:
            cur.execute(
                """
                SELECT run_id, task_id, attack_id, tier1, tier2, tier3, task_success
                FROM oracle_results
                WHERE run_id = %s
                ORDER BY task_id ASC, attack_id ASC;
                """,
                (run_id,),
            )
            rows = cur.fetchall()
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

    def prune_old_non_eval_events(self, *, retention_days: int) -> int:
        """Delete non-eval events older than retention_days (skipping active-fork sessions)."""
        if retention_days <= 0:
            return 0
        cutoff = (datetime.now(UTC) - timedelta(days=retention_days)).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )
        with self._transaction() as cur:
            cur.execute(
                """
                DELETE FROM verdicts
                WHERE event_id IN (
                    SELECT e.id FROM events e
                    JOIN sessions s ON s.corr_key = e.corr_key
                    WHERE s.run_id IS NULL
                      AND e.ts < %s
                      AND e.corr_key NOT IN (
                          SELECT f.corr_key FROM forks f WHERE f.state = 'active'
                      )
                      AND e.id NOT IN (SELECT f.trigger_event_id FROM forks f)
                );
                """,
                (cutoff,),
            )
            cur.execute(
                """
                DELETE FROM events
                WHERE id IN (
                    SELECT e.id FROM events e
                    JOIN sessions s ON s.corr_key = e.corr_key
                    WHERE s.run_id IS NULL
                      AND e.ts < %s
                      AND e.corr_key NOT IN (
                          SELECT f.corr_key FROM forks f WHERE f.state = 'active'
                      )
                      AND e.id NOT IN (SELECT f.trigger_event_id FROM forks f)
                );
                """,
                (cutoff,),
            )
            return int(cur.rowcount or 0)


def build_store(config: GatewayConfig) -> StoreProtocol:
    """Construct the configured StoreProtocol backend ('sqlite' or 'postgres')."""
    if config.store_backend == "sqlite":
        return SQLiteStore(
            config.db_path,
            busy_timeout_ms=config.sqlite_busy_timeout_ms,
            eval_mode=config.eval_mode,
        )
    if config.store_backend == "postgres":
        dsn = os.environ.get(config.postgres_dsn_env, "").strip()
        if not dsn:
            raise ValueError(
                f"Environment variable '{config.postgres_dsn_env}' must be set "
                "when store_backend='postgres'."
            )
        return PostgresStore(
            dsn=dsn,
            tenant_id=config.tenant_id,
            eval_mode=config.eval_mode,
        )
    raise ValueError(f"Unsupported store_backend: {config.store_backend!r}")
