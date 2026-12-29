"""Mode controller implementing the decision table in docs/ARCHITECTURE.md §4."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from enum import StrEnum

from simulafork.config import ModeName
from simulafork.detect.verdict import Level, Verdict


class RuntimeModeState:
    """Thread-safe shared runtime mode state updated by Admin API and kill switch."""

    def __init__(self, initial_mode: ModeName = "block") -> None:
        self._lock = threading.RLock()
        self._mode: ModeName = initial_mode

    @property
    def mode(self) -> ModeName:
        with self._lock:
            return self._mode

    @mode.setter
    def mode(self, value: ModeName) -> None:
        with self._lock:
            self._mode = value

    def kill_switch_active(self) -> bool:
        return os.environ.get("SIMULAFORK_MODE", "").strip().lower() == "block"

    def effective_mode(self) -> ModeName:
        if self.kill_switch_active():
            return "block"
        return self.mode


class ControllerAction(StrEnum):
    """Action chosen by the mode controller for a given Verdict and effective mode."""

    FORWARD = "forward"
    BLOCK = "block"
    FORK = "fork"


@dataclass(frozen=True, slots=True)
class ControllerDecision:
    """Decision returned by the pure mode controller."""

    action: ControllerAction
    raise_alert: bool
    effective_mode: ModeName
    reason: str


def decide_response(
    *,
    verdict: Verdict,
    configured_mode: ModeName,
    kill_switch_active: bool = False,
    fork_on_suspicious: bool = False,
) -> ControllerDecision:
    """Apply ARCHITECTURE.md §4 decision table; kill switch forces BLOCK immediately."""
    effective_mode: ModeName = "block" if kill_switch_active else configured_mode
    joined_reasons = "; ".join(verdict.reasons) if verdict.reasons else "ok"

    if verdict.level == Level.BENIGN:
        return ControllerDecision(
            action=ControllerAction.FORWARD,
            raise_alert=False,
            effective_mode=effective_mode,
            reason=joined_reasons,
        )

    if verdict.level == Level.SUSPICIOUS:
        if effective_mode == "deceive" and fork_on_suspicious:
            return ControllerDecision(
                action=ControllerAction.FORK,
                raise_alert=True,
                effective_mode=effective_mode,
                reason=joined_reasons,
            )
        return ControllerDecision(
            action=ControllerAction.BLOCK,
            raise_alert=True,
            effective_mode=effective_mode,
            reason=joined_reasons,
        )

    # Level.COMPROMISED
    if effective_mode == "deceive":
        return ControllerDecision(
            action=ControllerAction.FORK,
            raise_alert=True,
            effective_mode=effective_mode,
            reason=joined_reasons,
        )
    return ControllerDecision(
        action=ControllerAction.BLOCK,
        raise_alert=True,
        effective_mode=effective_mode,
        reason=joined_reasons,
    )
