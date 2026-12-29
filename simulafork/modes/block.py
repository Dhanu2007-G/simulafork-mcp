"""BlockMode: deterministic refusal with fixed text, alert creation, and zero leakage."""

from __future__ import annotations

from mcp.types import CallToolResult, JSONRPCResponse, RequestId, TextContent

from simulafork.modes.base import ModeOutcome
from simulafork.store.base import StoreProtocol

FIXED_REFUSAL_TEXT = "Request refused by policy."


class BlockMode:
    """Deterministic BLOCK response mode (docs/API.md §1 & FEATURES.md F7)."""

    def __init__(self, store: StoreProtocol) -> None:
        self._store = store

    @property
    def name(self) -> str:
        return "block"

    def handle_refusal(
        self,
        *,
        request_id: RequestId,
        corr_key: str,
        reason: str,
        alert_kind: str = "block",
        severity: str = "high",
    ) -> ModeOutcome:
        """Return a fixed tool-level error result without leaking detector internals."""
        alert_id = self._store.create_alert(
            corr_key=corr_key,
            severity=severity,
            kind=alert_kind,
            note=reason,
        )
        tool_result = CallToolResult(
            content=[TextContent(type="text", text=FIXED_REFUSAL_TEXT)],
            is_error=True,
        )
        response = JSONRPCResponse(
            jsonrpc="2.0",
            id=request_id,
            result=tool_result.model_dump(by_alias=True, exclude_none=True),
        )
        return ModeOutcome(
            response=response,
            alert_id=alert_id,
            forked=False,
            reason=reason,
        )
