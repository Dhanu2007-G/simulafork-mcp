"""Minimal async pub/sub broker for MCP ``subscriptions/listen`` notifications.

Supports delivering ``tools/list_changed`` events (e.g., emitted on tool pin drift
or pin approval) to connected listeners over bounded per-subscriber queues with
clean unsubscribe semantics.
"""

from __future__ import annotations

import asyncio
import secrets
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

TOOLS_LIST_CHANGED_TOPIC = "tools/list_changed"
TOOLS_LIST_CHANGED_NOTIFICATION = "notifications/tools/list_changed"


@dataclass(frozen=True, slots=True)
class SubscriptionEvent:
    """Notification event dispatched to ``subscriptions/listen`` subscribers."""

    method: str
    params: Mapping[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_jsonrpc_notification(self) -> dict[str, Any]:
        """Serialize as a JSON-RPC 2.0 notification frame."""
        return {
            "jsonrpc": "2.0",
            "method": self.method,
            "params": dict(self.params),
        }


@dataclass(slots=True)
class Subscription:
    """Per-subscriber handle backed by a bounded ``asyncio.Queue``."""

    subscriber_id: str
    topics: frozenset[str]
    queue: asyncio.Queue[SubscriptionEvent]
    dropped_count: int = 0

    async def next_event(self, *, timeout: float | None = None) -> SubscriptionEvent:
        """Await the next notification event, optionally bounded by ``timeout`` seconds."""
        if timeout is None:
            return await self.queue.get()
        return await asyncio.wait_for(self.queue.get(), timeout=timeout)


def _normalize_topic(topic: str) -> str:
    cleaned = topic.strip()
    if cleaned.startswith("notifications/"):
        return cleaned.removeprefix("notifications/")
    return cleaned


def _topic_matches(subscribed_topics: frozenset[str], event_method: str) -> bool:
    if "*" in subscribed_topics:
        return True
    norm_event = _normalize_topic(event_method)
    return event_method in subscribed_topics or norm_event in subscribed_topics


class SubscriptionBroker:
    """Async pub/sub broker with bounded per-subscriber queues and clean unsubscribe."""

    def __init__(self, *, max_queue_size: int = 64) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be at least 1.")
        self._max_queue_size = max_queue_size
        self._subscribers: dict[str, Subscription] = {}

    @property
    def max_queue_size(self) -> int:
        return self._max_queue_size

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def subscribe(
        self,
        topics: Sequence[str] | None = None,
        *,
        subscriber_id: str | None = None,
    ) -> Subscription:
        """Register a subscriber for ``topics`` (defaults to ``tools/list_changed``)."""
        sub_id = (
            subscriber_id.strip()
            if isinstance(subscriber_id, str) and subscriber_id.strip()
            else f"sub-{secrets.token_hex(8)}"
        )
        if sub_id in self._subscribers:
            raise ValueError(f"Duplicate subscriber_id: '{sub_id}'.")

        raw_topics = (TOOLS_LIST_CHANGED_TOPIC,) if topics is None else tuple(topics)
        norm_topics = frozenset(_normalize_topic(t) for t in raw_topics if t.strip())
        if not norm_topics:
            raise ValueError("At least one non-empty subscription topic is required.")

        subscription = Subscription(
            subscriber_id=sub_id,
            topics=norm_topics,
            queue=asyncio.Queue(maxsize=self._max_queue_size),
        )
        self._subscribers[sub_id] = subscription
        return subscription

    def unsubscribe(self, subscriber_id: str) -> bool:
        """Remove a subscriber and discard its queue; returns True if removed."""
        return self._subscribers.pop(subscriber_id, None) is not None

    @asynccontextmanager
    async def listen(
        self,
        topics: Sequence[str] | None = None,
        *,
        subscriber_id: str | None = None,
    ) -> AsyncIterator[Subscription]:
        """Context manager that subscribes on entry and cleanly unsubscribes on exit."""
        sub = self.subscribe(topics, subscriber_id=subscriber_id)
        try:
            yield sub
        finally:
            self.unsubscribe(sub.subscriber_id)

    async def publish(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
    ) -> int:
        """Publish an event to matching subscribers, dropping oldest item on full queues."""
        event = SubscriptionEvent(method=method, params=dict(params or {}))
        delivered = 0
        for sub in list(self._subscribers.values()):
            if not _topic_matches(sub.topics, method):
                continue
            if sub.queue.full():
                try:
                    sub.queue.get_nowait()
                    sub.dropped_count += 1
                except asyncio.QueueEmpty:
                    pass
            try:
                sub.queue.put_nowait(event)
                delivered += 1
            except asyncio.QueueFull:
                sub.dropped_count += 1
        return delivered

    async def emit_tools_list_changed(
        self,
        *,
        reason: str,
        server_id: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> int:
        """Emit a ``notifications/tools/list_changed`` event (e.g., pin drift or approval)."""
        payload: dict[str, Any] = {"reason": reason}
        if server_id is not None:
            payload["server_id"] = server_id
        if details is not None:
            payload["details"] = dict(details)
        return await self.publish(TOOLS_LIST_CHANGED_NOTIFICATION, payload)


__all__ = [
    "TOOLS_LIST_CHANGED_NOTIFICATION",
    "TOOLS_LIST_CHANGED_TOPIC",
    "Subscription",
    "SubscriptionBroker",
    "SubscriptionEvent",
]
