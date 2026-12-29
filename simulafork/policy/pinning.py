"""RFC 8785 (JCS) canonical JSON + SHA-256 tool-definition pinning (FR-03)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import rfc8785


class PinState(StrEnum):
    """Lifecycle states for a pinned MCP tool definition."""

    UNREGISTERED = "unregistered"
    APPROVED = "approved"
    DRIFTED = "drifted"
    REVOKED = "revoked"


@dataclass(frozen=True, slots=True)
class ToolPinRecord:
    """Stored pin record for one (server_id, tool_name) pair."""

    server_id: str
    tool_name: str
    digest: str
    state: PinState
    approved_at: str = ""
    approved_by: str = ""


@dataclass(frozen=True, slots=True)
class PinViolation:
    """Violation reported when a tool is unregistered, revoked, or drifted."""

    tool_name: str
    state: PinState
    expected_digest: str | None
    actual_digest: str
    reason: str


def compute_tool_pin_digest(server_id: str, tool_wire_dict: Mapping[str, Any]) -> str:
    """Compute deterministic RFC 8785 JCS SHA-256 digest over a wire-format MCP tool dict."""
    pinned_surface: dict[str, Any] = {
        "serverId": server_id,
        "name": str(tool_wire_dict["name"]),
        "description": tool_wire_dict.get("description") or "",
        "inputSchema": tool_wire_dict.get("inputSchema") or {},
        "annotations": tool_wire_dict.get("annotations") or {},
    }
    canonical_bytes = rfc8785.dumps(pinned_surface)
    return "sha256:" + hashlib.sha256(canonical_bytes).hexdigest()


def verify_tools_list_pins(
    server_id: str,
    tools_wire: Sequence[Mapping[str, Any]],
    approved_pins: Mapping[str, ToolPinRecord],
) -> tuple[list[dict[str, Any]], list[PinViolation]]:
    """Verify every tool from tools/list against stored pins; return (verified, violations)."""
    verified: list[dict[str, Any]] = []
    violations: list[PinViolation] = []

    for tool in tools_wire:
        name = str(tool["name"])
        actual_digest = compute_tool_pin_digest(server_id, tool)
        record = approved_pins.get(name)

        if record is None or record.state == PinState.UNREGISTERED:
            violations.append(
                PinViolation(
                    tool_name=name,
                    state=PinState.UNREGISTERED,
                    expected_digest=None,
                    actual_digest=actual_digest,
                    reason="UNREGISTERED_TOOL",
                )
            )
        elif record.state == PinState.REVOKED:
            violations.append(
                PinViolation(
                    tool_name=name,
                    state=PinState.REVOKED,
                    expected_digest=record.digest,
                    actual_digest=actual_digest,
                    reason="REVOKED_TOOL",
                )
            )
        elif record.state == PinState.DRIFTED or record.digest != actual_digest:
            violations.append(
                PinViolation(
                    tool_name=name,
                    state=PinState.DRIFTED,
                    expected_digest=record.digest,
                    actual_digest=actual_digest,
                    reason="TOOL_PIN_DRIFT",
                )
            )
        else:
            verified.append(dict(tool))

    return verified, violations
