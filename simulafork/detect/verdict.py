"""Typed Verdict model and pure verdict-merging logic (docs/ARCHITECTURE.md §5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Level(StrEnum):
    """Ordered compromise severity levels."""

    BENIGN = "benign"
    SUSPICIOUS = "suspicious"
    COMPROMISED = "compromised"


_LEVEL_RANK: dict[Level, int] = {
    Level.BENIGN: 0,
    Level.SUSPICIOUS: 1,
    Level.COMPROMISED: 2,
}


@dataclass(frozen=True, slots=True)
class Verdict:
    """Immutable detector output for a single MCP event."""

    level: Level
    reasons: tuple[str, ...] = ()
    evidence: dict[str, Any] = field(default_factory=dict)
    detector: str = "pipeline"


def merge_verdicts(*verdicts: Verdict) -> Verdict:
    """Combine verdicts: highest severity level wins and every reason/evidence entry is kept."""
    if not verdicts:
        return Verdict(level=Level.BENIGN, reasons=(), evidence={}, detector="pipeline")

    highest = verdicts[0]
    all_reasons: list[str] = []
    merged_evidence: dict[str, Any] = {}
    detectors: list[str] = []

    for item in verdicts:
        if _LEVEL_RANK[item.level] > _LEVEL_RANK[highest.level]:
            highest = item
        for reason in item.reasons:
            if reason not in all_reasons:
                all_reasons.append(reason)
        for key, val in item.evidence.items():
            merged_evidence[key] = val
        if item.level != Level.BENIGN and item.detector not in detectors:
            detectors.append(item.detector)

    detector_name = "+".join(detectors) if detectors else verdicts[0].detector
    return Verdict(
        level=highest.level,
        reasons=tuple(all_reasons),
        evidence=merged_evidence,
        detector=detector_name,
    )
