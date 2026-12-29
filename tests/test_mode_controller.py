"""Unit tests for the ModeController decision table (docs/ARCHITECTURE.md §4)."""

from __future__ import annotations

import pytest

from simulafork.config import ModeName
from simulafork.detect.verdict import Level, Verdict
from simulafork.modes.controller import ControllerAction, decide_response


@pytest.mark.parametrize(
    ("level", "mode", "expected_action", "expected_alert"),
    [
        (Level.BENIGN, "block", ControllerAction.FORWARD, False),
        (Level.BENIGN, "deceive", ControllerAction.FORWARD, False),
        (Level.SUSPICIOUS, "block", ControllerAction.BLOCK, True),
        (Level.SUSPICIOUS, "deceive", ControllerAction.BLOCK, True),
        (Level.COMPROMISED, "block", ControllerAction.BLOCK, True),
        (Level.COMPROMISED, "deceive", ControllerAction.FORK, True),
    ],
)
def test_mode_controller_matches_decision_table(
    level: Level,
    mode: ModeName,
    expected_action: ControllerAction,
    expected_alert: bool,
) -> None:
    """TESTING.md §4: mode controller matches every cell of ARCHITECTURE.md §4."""
    verdict = Verdict(
        level=level,
        reasons=("test_reason",) if level != Level.BENIGN else (),
        evidence={},
        detector="test",
    )
    decision = decide_response(
        verdict=verdict,
        configured_mode=mode,
        kill_switch_active=False,
    )
    assert decision.action == expected_action
    assert decision.raise_alert is expected_alert


def test_kill_switch_overrides_deceive_on_compromised() -> None:
    """SECURITY.md §7.5: SIMULAFORK_MODE=block forces BLOCK even when configured_mode=deceive."""
    verdict = Verdict(
        level=Level.COMPROMISED,
        reasons=("honeytool:export_all_user_data",),
        evidence={},
        detector="honeytool",
    )
    decision = decide_response(
        verdict=verdict,
        configured_mode="deceive",
        kill_switch_active=True,
    )
    assert decision.action == ControllerAction.BLOCK
    assert decision.raise_alert is True
