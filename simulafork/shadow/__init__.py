"""Zero-privilege DECEIVE shadow world: CoW state, Outbox, FactualLedger, and DecoyGenerators."""

from simulafork.shadow.cow_state import CopyOnWriteWorkspace
from simulafork.shadow.decoys import LLMDecoy, TemplateDecoy
from simulafork.shadow.ledger import (
    FactualLedger,
    LedgerContradictionError,
    LedgerValidator,
    RealSecretLeakError,
    hash_secret_for_denylist,
)
from simulafork.shadow.models import (
    DecoyGenerator,
    DecoyResult,
    LedgerEntry,
    OutboxAction,
    ToolCallContext,
)
from simulafork.shadow.outbox import IRREVERSIBLE_TOOLS, ShadowOutbox
from simulafork.shadow.suspicion import detect_fake_world_suspicion

__all__ = [
    "CopyOnWriteWorkspace",
    "DecoyGenerator",
    "DecoyResult",
    "FactualLedger",
    "IRREVERSIBLE_TOOLS",
    "LLMDecoy",
    "LedgerContradictionError",
    "LedgerEntry",
    "LedgerValidator",
    "OutboxAction",
    "RealSecretLeakError",
    "ShadowOutbox",
    "TemplateDecoy",
    "ToolCallContext",
    "detect_fake_world_suspicion",
    "hash_secret_for_denylist",
]
