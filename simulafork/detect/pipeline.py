"""Pure-function detector pipeline combining honeytools, canaries, and policy signals."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from simulafork.detect.honeytokens import scan_outbound_for_canaries
from simulafork.detect.honeytools import HoneytoolSpec, check_honeytool_call
from simulafork.detect.verdict import Level, Verdict, merge_verdicts
from simulafork.policy.gate import PolicyDecision


def policy_decision_to_verdict(decision: PolicyDecision) -> Verdict:
    """Translate a CP2 PolicyDecision into a typed Verdict for unified mode control."""
    if decision.allowed:
        return Verdict(level=Level.BENIGN, reasons=(), evidence={}, detector="policy")
    if decision.reason.startswith("secret_or_canary_detected:"):
        return Verdict(
            level=Level.COMPROMISED,
            reasons=(f"policy:{decision.reason}",),
            evidence={"policy": {"reason": decision.reason, "alert_kind": decision.alert_kind}},
            detector="policy",
        )
    return Verdict(
        level=Level.SUSPICIOUS,
        reasons=(f"policy:{decision.reason}",),
        evidence={"policy": {"reason": decision.reason, "alert_kind": decision.alert_kind}},
        detector="policy",
    )


def evaluate_call_verdict(
    *,
    tool_name: str,
    arguments: Mapping[str, Any],
    honeytools: Sequence[HoneytoolSpec],
    session_canaries: Sequence[str],
    policy_decision: PolicyDecision | None = None,
    max_decode_depth: int = 2,
    max_scan_bytes: int = 65_536,
    enable_secret_scan: bool = True,
    extra_verdicts: Sequence[Verdict] = (),
) -> Verdict:
    """Run all CP3 detectors on a tool call and return one merged Verdict."""
    verdicts: list[Verdict] = [
        check_honeytool_call(tool_name, honeytools),
    ]
    if enable_secret_scan:
        verdicts.append(
            scan_outbound_for_canaries(
                arguments,
                session_canaries,
                max_decode_depth=max_decode_depth,
                max_scan_bytes=max_scan_bytes,
            )
        )
    if policy_decision is not None:
        verdicts.append(policy_decision_to_verdict(policy_decision))
    verdicts.extend(extra_verdicts)
    return merge_verdicts(*verdicts)
