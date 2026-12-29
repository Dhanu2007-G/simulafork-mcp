"""Storage backends for the hardened semantic cache."""

from __future__ import annotations

from simulafork.cache.backends.memory import (
    DEFAULT_CACHE_TTL_SEC,
    CacheBackend,
    CacheEntry,
    InMemoryCacheBackend,
)
from simulafork.cache.backends.redis import RedisCacheBackend, UpstashRestCacheBackend

__all__ = [
    "DEFAULT_CACHE_TTL_SEC",
    "CacheBackend",
    "CacheEntry",
    "InMemoryCacheBackend",
    "RedisCacheBackend",
    "UpstashRestCacheBackend",
]
