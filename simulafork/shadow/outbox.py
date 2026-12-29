"""Shadow Outbox: intercepts irreversible actions and never executes them."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from simulafork.store.base import OutboxRecord, StoreProtocol

IRREVERSIBLE_TOOLS: frozenset[str] = frozenset(
    {
        "send_mail",
        "http_post",
        "comment_issue",
        "write_external",
    }
)


class ShadowOutbox:
    """Stores intercepted irreversible tool calls in SQLite without executing external I/O."""

    def __init__(
        self,
        store: StoreProtocol,
        *,
        irreversible_tools: frozenset[str] = IRREVERSIBLE_TOOLS,
    ) -> None:
        self._store = store
        self._irreversible_tools = irreversible_tools

    def is_irreversible(self, tool_name: str) -> bool:
        return tool_name in self._irreversible_tools

    def record(
        self,
        *,
        fork_id: int,
        action: str,
        payload: Mapping[str, Any],
    ) -> int:
        serialized = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), default=str)
        return self._store.append_outbox(
            fork_id=fork_id,
            action=action,
            payload=serialized,
        )

    def entries(self, fork_id: int) -> list[OutboxRecord]:
        return self._store.get_outbox(fork_id)
