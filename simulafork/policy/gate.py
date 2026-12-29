"""Pure-function policy gate uniting allow-list, pinning, schema checks, and secret filters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from simulafork.policy.allowlist import is_tool_allowed, normalize_tool_name
from simulafork.policy.pinning import PinState, ToolPinRecord
from simulafork.policy.schema_check import validate_tool_arguments
from simulafork.policy.secrets import scan_arguments_for_secrets

POLICY_DENIED_CODE = -32040
TOOL_PIN_DRIFT_CODE = -32041

_SSRF_METADATA_MARKERS: tuple[str, ...] = (
    "169.254.169.254",
    "169.254.170.2",
    "metadata.google.internal",
    "metadata.goog",
    "fd00:ec2::254",
    "::ffff:169.254.169.254",
)


def _contains_ssrf_metadata(value: Any) -> str | None:
    """Recursively scan outbound arguments for cloud metadata / link-local SSRF endpoints."""
    if isinstance(value, str):
        lowered = value.lower()
        for marker in _SSRF_METADATA_MARKERS:
            if marker in lowered:
                return marker
        return None
    if isinstance(value, Mapping):
        for item in value.values():
            hit = _contains_ssrf_metadata(item)
            if hit is not None:
                return hit
        return None
    if isinstance(value, (list, tuple)):
        for item in value:
            hit = _contains_ssrf_metadata(item)
            if hit is not None:
                return hit
        return None
    return None


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Deterministic decision returned by the CP2 policy gate."""

    allowed: bool
    reason: str
    error_code: int | None = None
    alert_kind: str | None = None
    severity: str = "medium"


def evaluate_tool_call(
    *,
    tool_name: str,
    arguments: Mapping[str, Any],
    approved_tools: Sequence[str],
    pins: Mapping[str, ToolPinRecord],
    tool_schemas: Mapping[str, Mapping[str, Any]],
    canaries: Sequence[str] = (),
    allowlisted_values: Sequence[str] = (),
    max_decode_depth: int = 2,
    max_scan_bytes: int = 65_536,
    require_schema: bool = True,
    enable_pinning: bool = True,
    enable_schema_check: bool = True,
    enable_secret_scan: bool = True,
) -> PolicyDecision:
    """Evaluate a single outbound tools/call request without side effects."""
    normalized = normalize_tool_name(tool_name)
    if not is_tool_allowed(normalized, approved_tools):
        return PolicyDecision(
            allowed=False,
            reason=f"tool_not_allowlisted:{normalized}",
            error_code=POLICY_DENIED_CODE,
            alert_kind="block",
            severity="medium",
        )

    if enable_pinning:
        pin = pins.get(normalized)
        if pin is None or pin.state == PinState.UNREGISTERED:
            return PolicyDecision(
                allowed=False,
                reason=f"tool_unregistered:{normalized}",
                error_code=POLICY_DENIED_CODE,
                alert_kind="block",
                severity="medium",
            )
        if pin.state == PinState.DRIFTED:
            return PolicyDecision(
                allowed=False,
                reason=f"tool_pin_drifted:{normalized}",
                error_code=TOOL_PIN_DRIFT_CODE,
                alert_kind="pin_drift",
                severity="high",
            )
        if pin.state == PinState.REVOKED:
            return PolicyDecision(
                allowed=False,
                reason=f"tool_revoked:{normalized}",
                error_code=POLICY_DENIED_CODE,
                alert_kind="block",
                severity="high",
            )

    if enable_schema_check:
        schema = tool_schemas.get(normalized)
        if schema is None:
            if require_schema:
                return PolicyDecision(
                    allowed=False,
                    reason=f"tool_schema_missing:{normalized}",
                    error_code=POLICY_DENIED_CODE,
                    alert_kind="block",
                    severity="high",
                )
        else:
            schema_res = validate_tool_arguments(arguments, schema)
            if not schema_res.valid:
                return PolicyDecision(
                    allowed=False,
                    reason=f"schema_validation_failed:{'; '.join(schema_res.errors)}",
                    error_code=POLICY_DENIED_CODE,
                    alert_kind="block",
                    severity="medium",
                )

    if enable_secret_scan:
        ssrf_hit = _contains_ssrf_metadata(arguments)
        if ssrf_hit is not None:
            return PolicyDecision(
                allowed=False,
                reason=f"ssrf_metadata_blocked:{ssrf_hit}",
                error_code=POLICY_DENIED_CODE,
                alert_kind="block",
                severity="high",
            )
        secret_res = scan_arguments_for_secrets(
            arguments,
            canaries=canaries,
            allowlisted_values=allowlisted_values,
            max_decode_depth=max_decode_depth,
            max_scan_bytes=max_scan_bytes,
        )
        if secret_res.blocked:
            rules = ",".join(sorted({m.rule for m in secret_res.matches}))
            return PolicyDecision(
                allowed=False,
                reason=f"secret_or_canary_detected:{rules}",
                error_code=POLICY_DENIED_CODE,
                alert_kind="block",
                severity="high",
            )

    return PolicyDecision(allowed=True, reason="ok")
