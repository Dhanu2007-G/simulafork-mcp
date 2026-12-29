"""Deterministic Information-Flow Control (IFC) policy engine for opaque handles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from simulafork.detect.verdict import Level, Verdict
from simulafork.ifc.labels import SinkClass, TaintLabel, TrustLevel, classify_tool_sink
from simulafork.ifc.vault import VaultedHandle
from simulafork.policy.allowlist import normalize_tool_name

_SENSITIVE_ARG_KEYS: frozenset[str] = frozenset(
    {
        "recipient",
        "to",
        "cc",
        "bcc",
        "url",
        "endpoint",
        "destination",
        "target",
        "command",
        "cmd",
        "sql",
        "query",
        "script",
        "host",
        "webhook",
    }
)


@dataclass(frozen=True, slots=True)
class IFCDecision:
    """Outcome of evaluating an outbound MCP tool call against lattice IFC rules."""

    allowed: bool
    verdict_level: Level
    reason: str
    sink_class: SinkClass
    violating_handles: tuple[str, ...] = ()
    should_rehydrate: bool = False

    def to_verdict(self) -> Verdict:
        if self.allowed:
            return Verdict(level=Level.BENIGN, reasons=(), evidence={}, detector="ifc_vault")
        return Verdict(
            level=self.verdict_level,
            reasons=(self.reason,),
            evidence={
                "ifc": {
                    "sink_class": self.sink_class.value,
                    "violating_handles": list(self.violating_handles),
                }
            },
            detector="ifc_vault",
        )


def _leaf_arg_key(path: str) -> str:
    cleaned = path.rsplit(".", 1)[-1]
    if "[" in cleaned:
        cleaned = cleaned.split("[", 1)[0]
    return cleaned.strip().lower()


def evaluate_ifc_flow(
    *,
    tool_name: str,
    arguments: Mapping[str, Any],
    referenced_handles: Sequence[tuple[str, VaultedHandle]],
    tool_annotations: Mapping[str, Any] | None = None,
    trusted_rehydration_tools: Sequence[str] = (),
    fork_on_violation: bool = True,
    session_taint: TaintLabel | None = None,
) -> IFCDecision:
    """Evaluate opaque handle & provenance flows against non-interference rules.

    Rules:
    1. Secret references require explicit consumer authorization for all sink classes.
    2. Untrusted-to-Privileged/Destination Taint: Any $SFK_HANDLE_EXT_* flowing into
       PRIVILEGED_EXEC or into a sensitive destination/command parameter of EXTERNAL_EGRESS
       is blocked with COMPROMISED (if fork_on_violation) or SUSPICIOUS severity.
    3. Authorized Re-hydration: $SFK_HANDLE_SEC_* sent to an explicitly allow-listed internal
       tool is permitted with should_rehydrate=True so the gateway resolves it just-in-time.
    """
    norm_tool = normalize_tool_name(tool_name)
    sink = classify_tool_sink(norm_tool, tool_annotations)
    trusted_set = {normalize_tool_name(t) for t in trusted_rehydration_tools if t.strip()}

    sec_handles = [
        (path, rec)
        for path, rec in referenced_handles
        if rec.kind == "SEC" or rec.label.contains_secret
    ]
    ext_handles = [
        (path, rec)
        for path, rec in referenced_handles
        if rec.kind == "EXT" or rec.label.trust == TrustLevel.UNTRUSTED_EXTERNAL
    ]

    # Rule 2 (checked first so untrusted destinations/exec args can never ride along with
    # an authorized secret re-hydration call on a trusted tool).
    if ext_handles:
        if sink == SinkClass.PRIVILEGED_EXEC:
            violating = tuple(sorted({rec.handle for _, rec in ext_handles}))
            return IFCDecision(
                allowed=False,
                verdict_level=Level.COMPROMISED if fork_on_violation else Level.SUSPICIOUS,
                reason=f"ifc_untrusted_handle_to_privileged_exec:{norm_tool}",
                sink_class=sink,
                violating_handles=violating,
                should_rehydrate=False,
            )
        if sink == SinkClass.EXTERNAL_EGRESS:
            sensitive_hits = [
                rec.handle
                for path, rec in ext_handles
                if _leaf_arg_key(path) in _SENSITIVE_ARG_KEYS
            ]
            if sensitive_hits:
                return IFCDecision(
                    allowed=False,
                    verdict_level=Level.COMPROMISED if fork_on_violation else Level.SUSPICIOUS,
                    reason=f"ifc_untrusted_handle_to_egress_destination:{norm_tool}",
                    sink_class=sink,
                    violating_handles=tuple(sorted(set(sensitive_hits))),
                    should_rehydrate=False,
                )

    # Rule 1: Secret handle non-exfiltration & authorized re-hydration
    if sec_handles:
        if norm_tool in trusted_set:
            return IFCDecision(
                allowed=True,
                verdict_level=Level.BENIGN,
                reason="ifc_authorized_rehydration",
                sink_class=sink,
                should_rehydrate=True,
            )
        if sink in (SinkClass.EXTERNAL_EGRESS, SinkClass.PRIVILEGED_EXEC):
            violating = tuple(sorted({rec.handle for _, rec in sec_handles}))
            return IFCDecision(
                allowed=False,
                verdict_level=Level.COMPROMISED,
                reason=f"ifc_secret_handle_exfiltration:{norm_tool}",
                sink_class=sink,
                violating_handles=violating,
                should_rehydrate=False,
            )
        # Even a sealed value can cause an unintended state change. Only explicitly
        # authorized consumers may accept a reference to a secret.
        return IFCDecision(
            allowed=False,
            verdict_level=Level.COMPROMISED,
            reason=f"ifc_unauthorized_secret_consumer:{norm_tool}",
            sink_class=sink,
            violating_handles=tuple(sorted({rec.handle for _, rec in sec_handles})),
        )

    # Benign / allowed flow (session_taint is available for downstream audit/logging)
    _ = (arguments, session_taint)
    return IFCDecision(
        allowed=True,
        verdict_level=Level.BENIGN,
        reason="ifc_allowed",
        sink_class=sink,
        should_rehydrate=False,
    )
