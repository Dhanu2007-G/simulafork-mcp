"""Hardened FinOps semantic cache with five-layer poisoning and isolation defenses."""

from __future__ import annotations

from simulafork.cache.backends import (
    DEFAULT_CACHE_TTL_SEC,
    CacheBackend,
    CacheEntry,
    InMemoryCacheBackend,
    RedisCacheBackend,
    UpstashRestCacheBackend,
)
from simulafork.cache.deletion_gain import (
    DeletionGainDecision,
    ShortenedVariant,
    build_shortened_variants,
    check_deletion_gain_and_answer,
)
from simulafork.cache.embedder import (
    Embedder,
    HashedNgramEmbedder,
    ONNXEmbedder,
    cosine_similarity,
)
from simulafork.cache.keys import (
    CacheNamespace,
    CacheScope,
    build_namespace_prefix,
    is_forensic_prefix,
)
from simulafork.cache.lacache import (
    LaCacheDecision,
    LaCacheVerifier,
    PrefixGenerator,
)
from simulafork.cache.policy import (
    DEFAULT_READONLY_ALLOWLIST,
    EXPLICIT_MUTATING_TOOLS,
    MUTATING_TOOL_PREFIXES,
    is_cacheable_tool,
)
from simulafork.cache.salting import KeySalter, SaltMode, generate_salt
from simulafork.cache.screening import (
    CharEntropyPerplexityBackend,
    GPT2ONNXPerplexityBackend,
    PerplexityBackend,
    PerplexityResult,
    PerplexityScreener,
)
from simulafork.cache.service import (
    CacheAdmissionResult,
    CacheLookupResult,
    CacheTelemetry,
    HardenedSemanticCache,
)

__all__ = [
    "DEFAULT_CACHE_TTL_SEC",
    "DEFAULT_READONLY_ALLOWLIST",
    "EXPLICIT_MUTATING_TOOLS",
    "MUTATING_TOOL_PREFIXES",
    "CacheAdmissionResult",
    "CacheBackend",
    "CacheEntry",
    "CacheLookupResult",
    "CacheNamespace",
    "CacheScope",
    "CacheTelemetry",
    "CharEntropyPerplexityBackend",
    "DeletionGainDecision",
    "Embedder",
    "GPT2ONNXPerplexityBackend",
    "HardenedSemanticCache",
    "HashedNgramEmbedder",
    "InMemoryCacheBackend",
    "KeySalter",
    "LaCacheDecision",
    "LaCacheVerifier",
    "ONNXEmbedder",
    "PerplexityBackend",
    "PerplexityResult",
    "PerplexityScreener",
    "PrefixGenerator",
    "RedisCacheBackend",
    "SaltMode",
    "ShortenedVariant",
    "UpstashRestCacheBackend",
    "build_namespace_prefix",
    "build_shortened_variants",
    "check_deletion_gain_and_answer",
    "cosine_similarity",
    "generate_salt",
    "is_cacheable_tool",
    "is_forensic_prefix",
]
