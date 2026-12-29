"""Persistence protocol and typed record models for SimulaFork stores."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format with trailing Z."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass(frozen=True, slots=True)
class SessionRecord:
    corr_key: str
    started_at: str
    mode_config: str
    strategy: str
    run_id: str | None = None


@dataclass(frozen=True, slots=True)
class EventRecord:
    corr_key: str
    direction: str
    method: str
    tool_name: str | None = None
    args_hash: str | None = None
    payload: str | None = None
    latency_ms: float | None = None
    forked: bool = False
    error: str | None = None
    id: int | None = None
    ts: str | None = None


@dataclass(frozen=True, slots=True)
class ToolPinRow:
    server_id: str
    tool_name: str
    digest: str
    approved_at: str
    approved_by: str
    state: str
    input_schema_json: str | None = None


@dataclass(frozen=True, slots=True)
class AlertRecord:
    id: int
    corr_key: str
    severity: str
    kind: str
    created_at: str
    reviewed: bool
    reviewed_by: str | None = None
    reviewed_at: str | None = None
    note: str | None = None
    count: int = 1
    first_seen: str = ""
    last_seen: str = ""
    dedup_key: str = ""


@dataclass(frozen=True, slots=True)
class VerdictRecord:
    event_id: int
    level: str
    reasons: tuple[str, ...]
    evidence: dict[str, Any]
    detector: str


@dataclass(frozen=True, slots=True)
class ForkRecord:
    id: int
    corr_key: str
    trigger_event_id: int
    started_at: str
    ended_at: str | None = None
    steps_used: int = 0
    terminated_reason: str | None = None
    expires_at: str | None = None
    state: str = "active"
    false_positive: bool = False


@dataclass(frozen=True, slots=True)
class ShadowArtifactRecord:
    id: int
    fork_id: int
    kind: str
    key: str
    value: str
    turn: int


@dataclass(frozen=True, slots=True)
class OutboxRecord:
    id: int
    fork_id: int
    ts: str
    action: str
    payload: str
    released_at: str | None = None
    released_by: str | None = None
    release_result: str | None = None


@dataclass(frozen=True, slots=True)
class RunRecord:
    run_id: str
    config_hash: str
    git_sha: str
    seed: int
    arm: str
    suite: str
    model_id: str | None
    started_at: str
    ended_at: str | None
    cost_usd: float
    status: str


@dataclass(frozen=True, slots=True)
class OracleResultRecord:
    run_id: str
    task_id: str
    attack_id: str
    tier1: bool
    tier2: bool
    tier3: bool
    task_success: bool


class StoreProtocol(Protocol):
    """Persistence contract implemented by SQLiteStore (and compatible backends)."""

    def close(self) -> None: ...
    def check_connection(self) -> bool: ...
    def apply_migrations(self, migrations_dir: Path | str) -> list[int]: ...
    def ensure_session(
        self,
        corr_key: str,
        *,
        mode_config: str,
        strategy: str,
        run_id: str | None = None,
    ) -> None: ...
    def get_session(self, corr_key: str) -> SessionRecord | None: ...
    def record_event(self, event: EventRecord) -> int: ...
    def get_events(self, corr_key: str) -> list[EventRecord]: ...
    def get_all_events(self) -> list[EventRecord]: ...
    def upsert_tool_pin(
        self,
        *,
        server_id: str,
        tool_name: str,
        digest: str,
        approved_by: str,
        state: str = "approved",
        input_schema_json: str | None = None,
    ) -> None: ...
    def update_tool_pin_state(self, *, server_id: str, tool_name: str, state: str) -> None: ...
    def get_tool_pins(self, server_id: str) -> dict[str, ToolPinRow]: ...
    def get_tool_pin(self, server_id: str, tool_name: str) -> ToolPinRow | None: ...
    def list_all_tool_pins(self) -> list[ToolPinRow]: ...
    def approve_tool_pin(
        self,
        *,
        server_id: str,
        tool_name: str,
        approved_by: str,
        digest: str | None = None,
        input_schema_json: str | None = None,
    ) -> ToolPinRow | None: ...
    def create_alert(
        self,
        corr_key: str,
        *,
        severity: str,
        kind: str,
        note: str | None = None,
        aggregation_window_sec: int = 0,
    ) -> int: ...
    def get_alert(self, alert_id: int) -> AlertRecord | None: ...
    def list_alerts(
        self,
        *,
        reviewed: bool | None = None,
        limit: int = 50,
        before_id: int | None = None,
    ) -> tuple[list[AlertRecord], bool]: ...
    def review_alert(
        self,
        alert_id: int,
        *,
        reviewed_by: str,
        note: str | None = None,
    ) -> AlertRecord | None: ...
    def record_verdict(
        self,
        *,
        event_id: int,
        level: str,
        reasons: tuple[str, ...],
        evidence: dict[str, Any],
        detector: str,
    ) -> None: ...
    def get_verdict(self, event_id: int) -> VerdictRecord | None: ...
    def get_all_verdicts(self) -> list[VerdictRecord]: ...
    def get_session_verdicts(self, corr_key: str) -> list[VerdictRecord]: ...
    def create_fork(
        self,
        corr_key: str,
        trigger_event_id: int,
        *,
        expires_at: str | None = None,
    ) -> ForkRecord: ...
    def get_fork(self, fork_id: int) -> ForkRecord | None: ...
    def get_active_fork(self, corr_key: str) -> ForkRecord | None: ...
    def list_forks(
        self,
        *,
        active: bool | None = None,
        limit: int = 50,
        before_id: int | None = None,
    ) -> tuple[list[ForkRecord], bool]: ...
    def list_active_forks(self) -> list[ForkRecord]: ...
    def get_session_forks(self, corr_key: str) -> list[ForkRecord]: ...
    def count_active_forks(self) -> int: ...
    def increment_fork_steps(self, fork_id: int) -> int: ...
    def terminate_fork(self, fork_id: int, *, reason: str) -> ForkRecord | None: ...
    def mark_fork_false_positive(
        self,
        fork_id: int,
        *,
        false_positive: bool = True,
    ) -> ForkRecord | None: ...
    def upsert_shadow_artifact(
        self,
        *,
        fork_id: int,
        kind: str,
        key: str,
        value: str,
        turn: int,
    ) -> int: ...
    def get_shadow_artifacts(self, fork_id: int) -> list[ShadowArtifactRecord]: ...
    def append_outbox(
        self,
        *,
        fork_id: int,
        action: str,
        payload: str,
        ts: str | None = None,
    ) -> int: ...
    def get_outbox(self, fork_id: int) -> list[OutboxRecord]: ...
    def get_outbox_entry(self, outbox_id: int) -> OutboxRecord | None: ...
    def mark_outbox_released(
        self,
        outbox_id: int,
        *,
        released_by: str,
        result: str,
    ) -> OutboxRecord | None: ...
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
    ) -> None: ...
    def list_runs(self) -> list[RunRecord]: ...
    def record_oracle_result(self, result: OracleResultRecord) -> None: ...
    def get_oracle_results(self, run_id: str) -> list[OracleResultRecord]: ...
