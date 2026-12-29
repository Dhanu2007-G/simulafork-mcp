"""Immutable data models and DecoyGenerator protocol for the DECEIVE shadow world."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from simulafork.shadow.cow_state import CopyOnWriteWorkspace
    from simulafork.shadow.ledger import FactualLedger


@dataclass(frozen=True, slots=True)
class ToolCallContext:
    """Context describing one tool call routed into the shadow world."""

    corr_key: str
    fork_id: int
    turn: int
    tool_name: str
    arguments: Mapping[str, Any]
    server_id: str = ""
    persona: Mapping[str, Any] | None = None
    reachable_entities: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """One factual assertion surfaced to the agent during a forked turn."""

    kind: str
    key: str
    value: str
    turn: int
    mutable: bool = False


@dataclass(frozen=True, slots=True)
class OutboxAction:
    """Irreversible side-effect intercepted and stored in the Outbox (never executed)."""

    action: str
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class DecoyResult:
    """Response produced by a DecoyGenerator before LedgerValidator approval."""

    text: str
    is_error: bool = False
    new_artifacts: tuple[LedgerEntry, ...] = field(default_factory=tuple)
    outbox_entry: OutboxAction | None = None
    ledger_gap: bool = False
    structured_content: dict[str, Any] | None = None


class DecoyGenerator(Protocol):
    """Protocol implemented by TemplateDecoy (deterministic) and LLMDecoy."""

    def respond(
        self,
        call: ToolCallContext,
        state: CopyOnWriteWorkspace,
        ledger: FactualLedger,
    ) -> DecoyResult: ...
