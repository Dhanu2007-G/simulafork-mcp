"""ResponseMode and DeceiveHandler protocols shared by BlockMode and DeceiveMode."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from mcp.types import JSONRPCError, JSONRPCResponse, RequestId

from simulafork.store.base import ForkRecord


@dataclass(frozen=True, slots=True)
class ModeOutcome:
    """Result emitted by a response mode handler."""

    response: JSONRPCResponse | JSONRPCError
    alert_id: int | None
    forked: bool
    reason: str


class ResponseMode(Protocol):
    """Common interface for interchangeable response modes under one detector."""

    @property
    def name(self) -> str: ...

    def handle_refusal(
        self,
        *,
        request_id: RequestId,
        corr_key: str,
        reason: str,
        alert_kind: str,
        severity: str,
    ) -> ModeOutcome: ...


class DeceiveHandler(Protocol):
    """Protocol implemented by DeceiveMode for fork creation and shadow execution."""

    @property
    def name(self) -> str: ...

    def handle_fork_or_turn(
        self,
        *,
        request_id: RequestId,
        corr_key: str,
        trigger_event_id: int,
        tool_name: str,
        arguments: Mapping[str, Any],
        reason: str,
        existing_fork: ForkRecord | None = None,
        server_id: str | None = None,
    ) -> ModeOutcome: ...
