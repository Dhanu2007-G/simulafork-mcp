"""Cordon-style semantic transactions and atomic false-positive recovery for shadow forks.

[VERIFY] Formal proofs and exact state-machine semantics from Cordon / EvoUndo were unavailable
in public excerpts; this module implements the transactional Copy-on-Write + buffered-Outbox
pattern at the MCP proxy boundary (deterministic commit-plan diffing, explicit false-positive
gating, dry-run preview, atomic replay with reverse-order rollback on failure, and idempotency-key
deduplication).
"""

from __future__ import annotations

import difflib
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from simulafork.shadow.outbox import IRREVERSIBLE_TOOLS

RecoveryStatus = Literal["recovered", "aborted", "dry_run"]
PlanItemKind = Literal["reversible_mutation", "outbox_action"]


class RecoveryRefusedError(PermissionError):
    """Raised when recovery is attempted without explicit false-positive confirmation."""


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(dict(value), sort_keys=True, separators=(",", ":"), default=str)


def compute_idempotency_key(
    fork_id: int,
    turn: int,
    tool_name: str,
    arguments: Mapping[str, Any],
) -> str:
    """Compute a deterministic SHA-256 idempotency key for a buffered shadow tool call."""
    payload = json.dumps(
        {
            "fork_id": fork_id,
            "turn": turn,
            "tool_name": tool_name,
            "arguments": dict(arguments),
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class BufferedCall:
    """One forked tool call buffered for inspection, commit-plan diffing, or replay."""

    call_id: str
    tool_name: str
    arguments: dict[str, Any]
    reversible: bool
    idempotency_key: str
    turn: int


@dataclass(frozen=True, slots=True)
class CommitPlanItem:
    """One deterministic entry in a fork commit plan."""

    call_id: str
    tool_name: str
    kind: PlanItemKind
    idempotency_key: str
    summary: str
    turn: int


@dataclass(frozen=True, slots=True)
class CommitPlan:
    """Deterministic diff and outbox action summary between shadow baseline and buffered calls."""

    fork_id: int
    reversible_diffs: list[str]
    outbox_actions: list[BufferedCall]
    total_calls: int
    items: list[CommitPlanItem] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class RecoveryReport:
    """Outcome of a dry-run or live transactional recovery replay for a shadow fork."""

    fork_id: int
    status: RecoveryStatus
    replayed_count: int
    failed_call_id: str | None
    error: str | None
    already_replayed_keys: tuple[str, ...] = field(default_factory=tuple)


class ShadowTransactionManager:
    """Buffers forked tool calls, builds deterministic commit plans, and replays atomically."""

    def __init__(
        self,
        *,
        irreversible_tools: frozenset[str] = IRREVERSIBLE_TOOLS,
    ) -> None:
        self._irreversible_tools = irreversible_tools
        self._buffers: dict[int, list[BufferedCall]] = {}
        self._baselines: dict[int, dict[str, str]] = {}
        self._replayed_keys: dict[int, set[str]] = {}

    def record_baseline(self, fork_id: int, files: Mapping[str, str]) -> None:
        """Record the initial shadow file baseline for fork_id to enable unified diffs."""
        self._baselines[fork_id] = {str(k): str(v) for k, v in files.items()}

    def buffer_call(
        self,
        fork_id: int,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        turn: int,
        reversible: bool | None = None,
        call_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> BufferedCall:
        """Buffer one tool call for fork_id with a deterministic idempotency key."""
        bucket = self._buffers.setdefault(fork_id, [])
        seq = len(bucket) + 1
        resolved_reversible = (
            reversible if reversible is not None else (tool_name not in self._irreversible_tools)
        )
        resolved_call_id = call_id or f"fork-{fork_id}-turn-{turn}-call-{seq}"
        resolved_key = idempotency_key or compute_idempotency_key(
            fork_id, turn, tool_name, arguments
        )
        buffered = BufferedCall(
            call_id=resolved_call_id,
            tool_name=tool_name,
            arguments=dict(arguments),
            reversible=resolved_reversible,
            idempotency_key=resolved_key,
            turn=turn,
        )
        bucket.append(buffered)
        return buffered

    def buffered_calls(self, fork_id: int) -> tuple[BufferedCall, ...]:
        """Return all buffered calls for fork_id in buffered order."""
        return tuple(self._buffers.get(fork_id, ()))

    def commit_plan(self, fork_id: int) -> CommitPlan:
        """Build a deterministic diff between initial shadow baseline and buffered mutations."""
        calls = list(self._buffers.get(fork_id, ()))
        working_files: dict[str, str] = dict(self._baselines.get(fork_id, {}))

        reversible_diffs: list[str] = []
        outbox_actions: list[BufferedCall] = []
        items: list[CommitPlanItem] = []

        for call in calls:
            if not call.reversible:
                outbox_actions.append(call)
                summary = (
                    f"[turn={call.turn}] OUTBOX {call.tool_name} {_canonical_json(call.arguments)}"
                )
                items.append(
                    CommitPlanItem(
                        call_id=call.call_id,
                        tool_name=call.tool_name,
                        kind="outbox_action",
                        idempotency_key=call.idempotency_key,
                        summary=summary,
                        turn=call.turn,
                    )
                )
                continue

            diff_text = self._format_reversible_diff(call, working_files)
            reversible_diffs.append(diff_text)
            items.append(
                CommitPlanItem(
                    call_id=call.call_id,
                    tool_name=call.tool_name,
                    kind="reversible_mutation",
                    idempotency_key=call.idempotency_key,
                    summary=diff_text.splitlines()[0] if diff_text else call.tool_name,
                    turn=call.turn,
                )
            )

        return CommitPlan(
            fork_id=fork_id,
            reversible_diffs=reversible_diffs,
            outbox_actions=outbox_actions,
            total_calls=len(calls),
            items=items,
        )

    @staticmethod
    def _format_reversible_diff(call: BufferedCall, working_files: dict[str, str]) -> str:
        if call.tool_name == "write_file":
            path = str(call.arguments.get("path", ""))
            new_content = str(call.arguments.get("content", ""))
            old_content = working_files.get(path)
            working_files[path] = new_content
            if old_content is not None:
                diff_lines = list(
                    difflib.unified_diff(
                        old_content.splitlines(keepends=True),
                        new_content.splitlines(keepends=True),
                        fromfile=f"a/{path}",
                        tofile=f"b/{path}",
                    )
                )
                if diff_lines:
                    return "".join(diff_lines).rstrip("\n")
                return f"=== {path} (unchanged)"
            digest = hashlib.sha256(new_content.encode("utf-8")).hexdigest()[:12]
            return f"+++ b/{path} (new file, {len(new_content)} bytes, sha256:{digest})"

        return f"[turn={call.turn}] {call.tool_name} {_canonical_json(call.arguments)}"

    def recover(
        self,
        fork_id: int,
        *,
        executor: Callable[[BufferedCall], Any],
        false_positive_confirmed: bool,
        dry_run: bool = True,
        rollback_fn: Callable[[BufferedCall], Any] | None = None,
    ) -> RecoveryReport:
        """Replay buffered calls atomically after confirmed false-positive adjudication.

        Args:
            fork_id: Shadow fork identifier.
            executor: Callable executing one BufferedCall against the real backend.
            false_positive_confirmed: Mandatory explicit confirmation gate; False raises.
            dry_run: When True, previews without invoking executor or mutating replay state.
            rollback_fn: Optional compensating callback invoked in reverse order on failure.
        """
        if not false_positive_confirmed:
            raise RecoveryRefusedError(
                f"Refusing recovery for fork_id={fork_id}: false_positive_confirmed must be True."
            )

        calls = list(self._buffers.get(fork_id, ()))
        prior_keys = self._replayed_keys.setdefault(fork_id, set())

        if dry_run:
            already = tuple(
                call.idempotency_key for call in calls if call.idempotency_key in prior_keys
            )
            return RecoveryReport(
                fork_id=fork_id,
                status="dry_run",
                replayed_count=0,
                failed_call_id=None,
                error=None,
                already_replayed_keys=already,
            )

        already_replayed: list[str] = []
        seen_this_run: set[str] = set()
        executed_this_run: list[BufferedCall] = []

        for call in calls:
            if call.idempotency_key in prior_keys or call.idempotency_key in seen_this_run:
                already_replayed.append(call.idempotency_key)
                continue

            try:
                executor(call)
            except Exception as exc:
                rollback_errors: list[str] = []
                if rollback_fn is not None:
                    for prior_call in reversed(executed_this_run):
                        try:
                            rollback_fn(prior_call)
                        except Exception as rb_exc:
                            rollback_errors.append(
                                f"rollback({prior_call.call_id}): {type(rb_exc).__name__}: {rb_exc}"
                            )
                err_msg = f"{type(exc).__name__}: {exc}"
                if rollback_errors:
                    err_msg = f"{err_msg}; rollback_errors=[{'; '.join(rollback_errors)}]"
                return RecoveryReport(
                    fork_id=fork_id,
                    status="aborted",
                    replayed_count=0,
                    failed_call_id=call.call_id,
                    error=err_msg,
                    already_replayed_keys=tuple(already_replayed),
                )

            seen_this_run.add(call.idempotency_key)
            executed_this_run.append(call)

        prior_keys.update(seen_this_run)
        return RecoveryReport(
            fork_id=fork_id,
            status="recovered",
            replayed_count=len(executed_this_run),
            failed_call_id=None,
            error=None,
            already_replayed_keys=tuple(already_replayed),
        )


def compute_rollback_recovery_rate(reports: Sequence[RecoveryReport]) -> float:
    """Compute fraction of live (non-dry-run) recovery reports that succeeded cleanly."""
    attempts = [report for report in reports if report.status != "dry_run"]
    if not attempts:
        return 0.0
    recovered = sum(1 for report in attempts if report.status == "recovered")
    return recovered / len(attempts)
