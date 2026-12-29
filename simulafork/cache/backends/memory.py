"""In-memory semantic cache backend with TTL expiry and strict namespace isolation."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from simulafork.cache.deletion_gain import ShortenedVariant

DEFAULT_CACHE_TTL_SEC = 1800


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """Stored semantic cache record scoped to a single HMAC namespace prefix."""

    entry_id: str
    namespace_prefix: str
    tool_name: str
    query_text: str
    salted_query: str
    salt_id: str
    query_embedding: tuple[float, ...]
    response_payload: dict[str, Any]
    answer_text: str
    full_answer_similarity: float
    shortened_variants: tuple[ShortenedVariant, ...]
    created_at: float
    expires_at: float
    perplexity: float
    ttl_sec: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this cache entry into a JSON-compatible dictionary."""
        return {
            "entry_id": self.entry_id,
            "namespace_prefix": self.namespace_prefix,
            "tool_name": self.tool_name,
            "query_text": self.query_text,
            "salted_query": self.salted_query,
            "salt_id": self.salt_id,
            "query_embedding": list(self.query_embedding),
            "response_payload": self.response_payload,
            "answer_text": self.answer_text,
            "full_answer_similarity": self.full_answer_similarity,
            "shortened_variants": [
                {
                    "span_start": v.span_start,
                    "span_end": v.span_end,
                    "text": v.text,
                    "embedding": list(v.embedding),
                    "answer_similarity": v.answer_similarity,
                }
                for v in self.shortened_variants
            ],
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "perplexity": self.perplexity,
            "ttl_sec": self.ttl_sec,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CacheEntry:
        """Deserialize a ``CacheEntry`` from a JSON-compatible dictionary."""
        raw_variants = data.get("shortened_variants", ())
        variants = tuple(
            ShortenedVariant(
                span_start=int(v["span_start"]),
                span_end=int(v["span_end"]),
                text=str(v["text"]),
                embedding=tuple(float(x) for x in v["embedding"]),
                answer_similarity=float(v["answer_similarity"]),
            )
            for v in raw_variants
        )
        return cls(
            entry_id=str(data["entry_id"]),
            namespace_prefix=str(data["namespace_prefix"]),
            tool_name=str(data["tool_name"]),
            query_text=str(data["query_text"]),
            salted_query=str(data["salted_query"]),
            salt_id=str(data["salt_id"]),
            query_embedding=tuple(float(x) for x in data["query_embedding"]),
            response_payload=dict(data["response_payload"]),
            answer_text=str(data["answer_text"]),
            full_answer_similarity=float(data["full_answer_similarity"]),
            shortened_variants=variants,
            created_at=float(data["created_at"]),
            expires_at=float(data["expires_at"]),
            perplexity=float(data["perplexity"]),
            ttl_sec=float(data["ttl_sec"]),
        )


@runtime_checkable
class CacheBackend(Protocol):
    """Storage backend interface for hardened semantic cache entries."""

    def put(self, entry: CacheEntry, ttl_sec: float = DEFAULT_CACHE_TTL_SEC) -> None:
        """Store ``entry`` under its ``namespace_prefix`` for ``ttl_sec`` seconds."""
        ...

    def list_namespace(self, namespace_prefix: str) -> list[CacheEntry]:
        """Return all non-expired entries belonging solely to ``namespace_prefix``."""
        ...

    def delete(self, namespace_prefix: str, entry_id: str) -> bool:
        """Delete one entry from ``namespace_prefix``; return True if removed."""
        ...

    def clear_namespace(self, namespace_prefix: str) -> int:
        """Remove all entries in ``namespace_prefix``; return count removed."""
        ...


class InMemoryCacheBackend:
    """Process-local in-memory cache backend with TTL expiry and namespace isolation."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] | None = None,
        max_entries_per_namespace: int = 1024,
    ) -> None:
        if max_entries_per_namespace < 1:
            raise ValueError("max_entries_per_namespace must be >= 1.")
        self._clock: Callable[[], float] = clock if clock is not None else time.time
        self._max_entries = max_entries_per_namespace
        self._store: dict[str, dict[str, CacheEntry]] = {}

    def _prune_expired(self, namespace_prefix: str, now: float) -> dict[str, CacheEntry]:
        bucket = self._store.get(namespace_prefix)
        if not bucket:
            return {}
        expired_ids = [entry_id for entry_id, entry in bucket.items() if entry.expires_at <= now]
        for entry_id in expired_ids:
            del bucket[entry_id]
        if not bucket:
            self._store.pop(namespace_prefix, None)
            return {}
        return bucket

    def put(self, entry: CacheEntry, ttl_sec: float = DEFAULT_CACHE_TTL_SEC) -> None:
        if ttl_sec <= 0.0:
            return
        now = self._clock()
        bucket = self._store.setdefault(entry.namespace_prefix, {})
        self._prune_expired(entry.namespace_prefix, now)
        bucket = self._store.setdefault(entry.namespace_prefix, {})

        # Enforce bounded memory per namespace by evicting the oldest entry first.
        while len(bucket) >= self._max_entries and entry.entry_id not in bucket:
            oldest_key = next(iter(bucket))
            del bucket[oldest_key]

        bucket[entry.entry_id] = entry

    def list_namespace(self, namespace_prefix: str) -> list[CacheEntry]:
        now = self._clock()
        bucket = self._prune_expired(namespace_prefix, now)
        return list(bucket.values())

    def delete(self, namespace_prefix: str, entry_id: str) -> bool:
        bucket = self._store.get(namespace_prefix)
        if not bucket or entry_id not in bucket:
            return False
        del bucket[entry_id]
        if not bucket:
            self._store.pop(namespace_prefix, None)
        return True

    def clear_namespace(self, namespace_prefix: str) -> int:
        bucket = self._store.pop(namespace_prefix, None)
        return len(bucket) if bucket else 0
