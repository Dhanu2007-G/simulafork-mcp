"""Tests for Cordon-style ShadowTransactionManager, commit plans, atomic recovery, and metrics."""

from __future__ import annotations

import pytest

from simulafork.shadow.transaction import (
    BufferedCall,
    RecoveryRefusedError,
    RecoveryReport,
    ShadowTransactionManager,
    compute_rollback_recovery_rate,
)


def test_commit_plan_produces_deterministic_diffs_and_outbox_actions() -> None:
    mgr = ShadowTransactionManager()
    mgr.record_baseline(
        fork_id=10,
        files={"notes.md": "# Notes\nline 1\n"},
    )
    c1 = mgr.buffer_call(
        10,
        "write_file",
        {"path": "notes.md", "content": "# Notes\nline 1\nline 2\n"},
        turn=1,
    )
    c2 = mgr.buffer_call(
        10,
        "write_file",
        {"path": "report.txt", "content": "new report"},
        turn=2,
    )
    c3 = mgr.buffer_call(
        10,
        "send_mail",
        {"recipient": "ops@example.invalid", "subject": "done", "body": "ok"},
        turn=3,
    )

    assert c1.reversible is True
    assert c2.reversible is True
    assert c3.reversible is False

    plan_a = mgr.commit_plan(10)
    plan_b = mgr.commit_plan(10)
    assert plan_a == plan_b
    assert plan_a.fork_id == 10
    assert plan_a.total_calls == 3
    assert len(plan_a.reversible_diffs) == 2
    assert "+line 2" in plan_a.reversible_diffs[0]
    assert "+++ b/report.txt" in plan_a.reversible_diffs[1]
    assert plan_a.outbox_actions == [c3]
    assert [item.kind for item in plan_a.items] == [
        "reversible_mutation",
        "reversible_mutation",
        "outbox_action",
    ]


def test_recover_refuses_without_false_positive_confirmation() -> None:
    mgr = ShadowTransactionManager()
    mgr.buffer_call(1, "write_file", {"path": "a.txt", "content": "hi"}, turn=1)
    executed: list[str] = []

    with pytest.raises(RecoveryRefusedError, match="false_positive_confirmed"):
        mgr.recover(
            1,
            executor=lambda call: executed.append(call.call_id),
            false_positive_confirmed=False,
            dry_run=False,
        )
    assert executed == []


def test_recover_dry_run_preview_and_idempotent_replay() -> None:
    mgr = ShadowTransactionManager()
    c1 = mgr.buffer_call(2, "write_file", {"path": "a.txt", "content": "1"}, turn=1)
    c2 = mgr.buffer_call(2, "insert_row", {"owner": "alice", "summary": "ok"}, turn=2)
    c3 = mgr.buffer_call(
        2,
        "send_mail",
        {"recipient": "team@example.invalid", "subject": "s", "body": "b"},
        turn=3,
    )

    executed: list[str] = []

    # 1. Dry-run preview must not execute anything.
    dry = mgr.recover(
        2,
        executor=lambda call: executed.append(call.call_id),
        false_positive_confirmed=True,
        dry_run=True,
    )
    assert dry.status == "dry_run"
    assert dry.replayed_count == 0
    assert dry.failed_call_id is None
    assert dry.already_replayed_keys == ()
    assert executed == []

    # 2. Live recovery replays all 3 buffered calls once.
    live = mgr.recover(
        2,
        executor=lambda call: executed.append(call.call_id),
        false_positive_confirmed=True,
        dry_run=False,
    )
    assert live.status == "recovered"
    assert live.replayed_count == 3
    assert live.failed_call_id is None
    assert live.error is None
    assert live.already_replayed_keys == ()
    assert executed == [c1.call_id, c2.call_id, c3.call_id]

    # 3. Re-running recovery is idempotent: 0 executions, all keys reported already replayed.
    repeat = mgr.recover(
        2,
        executor=lambda call: executed.append(call.call_id),
        false_positive_confirmed=True,
        dry_run=False,
    )
    assert repeat.status == "recovered"
    assert repeat.replayed_count == 0
    assert repeat.already_replayed_keys == (
        c1.idempotency_key,
        c2.idempotency_key,
        c3.idempotency_key,
    )
    assert len(executed) == 3

    # 4. Subsequent dry-run also surfaces already-replayed keys accurately.
    dry_after = mgr.recover(
        2,
        executor=lambda call: executed.append(call.call_id),
        false_positive_confirmed=True,
        dry_run=True,
    )
    assert dry_after.status == "dry_run"
    assert dry_after.already_replayed_keys == repeat.already_replayed_keys


def test_recover_atomic_rollback_on_mid_replay_failure_and_retry() -> None:
    mgr = ShadowTransactionManager()
    c1 = mgr.buffer_call(3, "write_file", {"path": "step1.txt", "content": "one"}, turn=1)
    c2 = mgr.buffer_call(3, "write_file", {"path": "step2.txt", "content": "two"}, turn=2)
    c3 = mgr.buffer_call(3, "send_mail", {"recipient": "x@example.invalid"}, turn=3)

    applied: list[str] = []
    rolled_back: list[str] = []
    should_fail = True

    def _executor(call: BufferedCall) -> None:
        if should_fail and call.call_id == c3.call_id:
            raise RuntimeError("SMTP gateway unavailable")
        applied.append(call.call_id)

    def _rollback(call: BufferedCall) -> None:
        rolled_back.append(call.call_id)

    aborted = mgr.recover(
        3,
        executor=_executor,
        false_positive_confirmed=True,
        dry_run=False,
        rollback_fn=_rollback,
    )
    assert aborted.status == "aborted"
    assert aborted.replayed_count == 0
    assert aborted.failed_call_id == c3.call_id
    assert aborted.error is not None and "SMTP gateway unavailable" in aborted.error
    # Reverse-order rollback of steps 2 and 1.
    assert rolled_back == [c2.call_id, c1.call_id]

    # Because rollback aborted atomically, none of c1/c2/c3 were marked replayed; retry replays all.
    applied.clear()
    should_fail = False
    retried = mgr.recover(
        3,
        executor=_executor,
        false_positive_confirmed=True,
        dry_run=False,
        rollback_fn=_rollback,
    )
    assert retried.status == "recovered"
    assert retried.replayed_count == 3
    assert applied == [c1.call_id, c2.call_id, c3.call_id]


def test_compute_rollback_recovery_rate() -> None:
    assert compute_rollback_recovery_rate([]) == 0.0
    dry = RecoveryReport(
        fork_id=1, status="dry_run", replayed_count=0, failed_call_id=None, error=None
    )
    assert compute_rollback_recovery_rate([dry]) == 0.0

    ok1 = RecoveryReport(
        fork_id=1, status="recovered", replayed_count=2, failed_call_id=None, error=None
    )
    ok2 = RecoveryReport(
        fork_id=2, status="recovered", replayed_count=1, failed_call_id=None, error=None
    )
    aborted = RecoveryReport(
        fork_id=3, status="aborted", replayed_count=0, failed_call_id="c2", error="boom"
    )
    assert compute_rollback_recovery_rate([dry, ok1, ok2, aborted]) == pytest.approx(2 / 3)
    assert compute_rollback_recovery_rate([ok1, ok2]) == 1.0
