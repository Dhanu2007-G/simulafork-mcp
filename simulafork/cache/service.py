"""Hardened FinOps Semantic Cache orchestrating all five defense layers."""

from __future__ import annotations

import json
import secrets
import time
from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from simulafork.cache.backends.memory import (
    DEFAULT_CACHE_TTL_SEC,
    CacheBackend,
    CacheEntry,
    InMemoryCacheBackend,
)
from simulafork.cache.backends.redis import RedisCacheBackend, UpstashRestCacheBackend
from simulafork.cache.deletion_gain import (
    DeletionGainDecision,
    ShortenedVariant,
    build_shortened_variants,
    check_deletion_gain_and_answer,
)
from simulafork.cache.embedder import Embedder, HashedNgramEmbedder, ONNXEmbedder, cosine_similarity
from simulafork.cache.keys import CacheNamespace, build_namespace_prefix
from simulafork.cache.lacache import (
    EchoTemplatePrefixGenerator,
    LaCacheDecision,
    LaCacheVerifier,
    OpenAICompatiblePrefixGenerator,
    PrefixGenerator,
)
from simulafork.cache.policy import is_cacheable_tool
from simulafork.cache.salting import KeySalter
from simulafork.cache.screening import (
    GPT2ONNXPerplexityBackend,
    PerplexityResult,
    PerplexityScreener,
)

if TYPE_CHECKING:
    from simulafork.config import GatewayConfig


@dataclass(frozen=True, slots=True)
class CacheLookupResult:
    """Structured outcome of a hardened semantic cache lookup."""

    hit: bool
    response_payload: dict[str, Any] | None
    similarity: float
    namespace_prefix: str
    entry_id: str | None
    reason: str
    latency_ms: float
    deletion_gain_decision: DeletionGainDecision | None = None
    lacache_decision: LaCacheDecision | None = None
    rejected_candidates: int = 0


@dataclass(frozen=True, slots=True)
class CacheAdmissionResult:
    """Structured outcome of a hardened semantic cache admission attempt."""

    admitted: bool
    entry_id: str | None
    namespace_prefix: str
    ttl_sec: float
    reason: str
    latency_ms: float
    perplexity_result: PerplexityResult | None = None


@dataclass(frozen=True, slots=True)
class CacheTelemetry:
    """Snapshot of hardened semantic cache hit/miss and defense rejection counters."""

    lookups: int
    hits: int
    misses: int
    admissions: int
    policy_rejections: int
    perplexity_rejections: int
    deletion_gain_rejections: int
    lacache_rejections: int
    ttl_disabled_skips: int


def _resolve_ttl_ms(
    ttl_ms: int | None,
    cache_hints: Mapping[str, Any] | None,
) -> int | None:
    if ttl_ms is not None:
        return int(ttl_ms)
    if cache_hints is not None:
        raw = cache_hints.get("ttlMs", cache_hints.get("ttl_ms"))
        if raw is not None and not isinstance(raw, bool):
            return int(raw)
    return None


def _extract_answer_text(response_payload: Mapping[str, Any]) -> str:
    """Extract canonical answer text from an MCP tool response payload."""
    content = response_payload.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping):
                text_val = item.get("text")
                if isinstance(text_val, str) and text_val.strip():
                    parts.append(text_val.strip())
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
        if parts:
            return " ".join(parts)

    for key in ("answer", "text", "result", "output", "message"):
        val = response_payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    return json.dumps(response_payload, sort_keys=True, default=str)


class HardenedSemanticCache:
    """Five-layer hardened semantic cache for read-only, idempotent MCP tool calls.

    Defense layers:
    1. Cryptographic namespace isolation (``CacheNamespace`` HMAC prefix +
       ``forensic:``/``benign:`` plane split) and tool cacheability policy.
    2. Instance-local key salting (``KeySalter``) with rotation isolation.
    3. Perplexity admission screening (``PerplexityScreener``).
    4. Inline Deletion Gain + Answer Check (``check_deletion_gain_and_answer``).
    5. Optional LaCache 20-token speculative prefix verification (``LaCacheVerifier``).
    """

    def __init__(
        self,
        *,
        namespace_secret: bytes,
        backend: CacheBackend | None = None,
        embedder: Embedder | None = None,
        salter: KeySalter | None = None,
        screener: PerplexityScreener | None = None,
        lacache: LaCacheVerifier | None = None,
        similarity_threshold: float = 0.92,
        default_ttl_sec: float = DEFAULT_CACHE_TTL_SEC,
        enable_deletion_gain: bool = True,
        enable_lacache: bool = False,
        deletion_gain_margin: float = 0.015,
        answer_drop_margin: float = 0.02,
        max_shortened_variants: int = 6,
        readonly_allowlist: AbstractSet[str] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not namespace_secret:
            raise ValueError("namespace_secret must be non-empty.")
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0.")
        if default_ttl_sec <= 0.0:
            raise ValueError("default_ttl_sec must be > 0.")

        self._namespace_secret = namespace_secret
        self._clock: Callable[[], float] = clock if clock is not None else time.time
        self._backend: CacheBackend = (
            backend if backend is not None else InMemoryCacheBackend(clock=self._clock)
        )
        self._embedder: Embedder = embedder if embedder is not None else HashedNgramEmbedder()
        self._salter: KeySalter = salter if salter is not None else KeySalter()
        self._screener: PerplexityScreener = (
            screener if screener is not None else PerplexityScreener()
        )
        self._lacache: LaCacheVerifier | None = lacache
        self._similarity_threshold = float(similarity_threshold)
        self._default_ttl_sec = float(default_ttl_sec)
        self._enable_deletion_gain = enable_deletion_gain
        self._enable_lacache = enable_lacache or (lacache is not None)
        self._deletion_gain_margin = float(deletion_gain_margin)
        self._answer_drop_margin = float(answer_drop_margin)
        self._max_shortened_variants = max_shortened_variants
        self._readonly_allowlist = readonly_allowlist

        self._lookups = 0
        self._hits = 0
        self._misses = 0
        self._admissions = 0
        self._policy_rejections = 0
        self._perplexity_rejections = 0
        self._deletion_gain_rejections = 0
        self._lacache_rejections = 0
        self._ttl_disabled_skips = 0

    @classmethod
    def from_config(
        cls,
        cfg: GatewayConfig,
        *,
        embedder: Embedder | None = None,
        screener: PerplexityScreener | None = None,
        lacache: LaCacheVerifier | None = None,
        backend: CacheBackend | None = None,
        clock: Callable[[], float] | None = None,
    ) -> HardenedSemanticCache:
        """Build a ``HardenedSemanticCache`` wired from ``GatewayConfig``."""
        resolved_backend: CacheBackend
        if backend is not None:
            resolved_backend = backend
        elif cfg.cache_backend == "redis":
            if cfg.cache_upstash_url and cfg.cache_upstash_token:
                resolved_backend = UpstashRestCacheBackend(
                    rest_url=cfg.cache_upstash_url,
                    rest_token=cfg.cache_upstash_token,
                    default_ttl_sec=cfg.cache_ttl_sec,
                    clock=clock,
                )
            else:
                resolved_backend = RedisCacheBackend(
                    redis_url=cfg.cache_redis_url,
                    default_ttl_sec=cfg.cache_ttl_sec,
                    clock=clock,
                )
        else:
            resolved_backend = InMemoryCacheBackend(clock=clock)

        resolved_embedder: Embedder | None = embedder
        if resolved_embedder is None and cfg.cache_embedder_model_path:
            resolved_embedder = ONNXEmbedder(cfg.cache_embedder_model_path)

        if screener is not None:
            resolved_screener = screener
        elif cfg.cache_ppl_model_path:
            resolved_screener = PerplexityScreener(
                threshold=cfg.cache_ppl_threshold,
                backend=GPT2ONNXPerplexityBackend(cfg.cache_ppl_model_path),
            )
        else:
            resolved_screener = PerplexityScreener(threshold=cfg.cache_ppl_threshold)

        resolved_lacache = lacache
        if resolved_lacache is None and cfg.cache_enable_lacache:
            prefix_gen: PrefixGenerator = (
                OpenAICompatiblePrefixGenerator(
                    cfg.local_decoy_base_url,
                    model=cfg.local_decoy_model,
                    timeout_s=min(2.0, cfg.local_decoy_timeout_sec),
                )
                if cfg.local_decoy_base_url
                else EchoTemplatePrefixGenerator()
            )
            resolved_lacache = LaCacheVerifier(
                generator=prefix_gen,
                embedder=resolved_embedder or HashedNgramEmbedder(),
            )

        salter = KeySalter(salt=cfg.cache_key_salt)
        return cls(
            namespace_secret=cfg.correlation_secret.encode("utf-8"),
            backend=resolved_backend,
            embedder=resolved_embedder,
            salter=salter,
            screener=resolved_screener,
            lacache=resolved_lacache,
            similarity_threshold=cfg.cache_similarity_threshold,
            default_ttl_sec=float(cfg.cache_ttl_sec),
            enable_deletion_gain=cfg.cache_enable_deletion_gain,
            enable_lacache=cfg.cache_enable_lacache,
            clock=clock,
        )

    @property
    def salter(self) -> KeySalter:
        """Active key salter (supports runtime rotation)."""
        return self._salter

    @property
    def backend(self) -> CacheBackend:
        """Underlying cache storage backend."""
        return self._backend

    @property
    def embedder(self) -> Embedder:
        """Active text embedder."""
        return self._embedder

    @property
    def screener(self) -> PerplexityScreener:
        """Active perplexity admission screener."""
        return self._screener

    def telemetry(self) -> CacheTelemetry:
        """Return a snapshot of cache hit/miss and defense rejection counters."""
        return CacheTelemetry(
            lookups=self._lookups,
            hits=self._hits,
            misses=self._misses,
            admissions=self._admissions,
            policy_rejections=self._policy_rejections,
            perplexity_rejections=self._perplexity_rejections,
            deletion_gain_rejections=self._deletion_gain_rejections,
            lacache_rejections=self._lacache_rejections,
            ttl_disabled_skips=self._ttl_disabled_skips,
        )

    def admit(
        self,
        *,
        namespace: CacheNamespace,
        tool_name: str,
        query: str,
        response_payload: Mapping[str, Any],
        answer_text: str | None = None,
        annotations: Mapping[str, Any] | None = None,
        ttl_ms: int | None = None,
        cache_hints: Mapping[str, Any] | None = None,
    ) -> CacheAdmissionResult:
        """Screen and store a cache entry after enforcing policy, TTL, PPL, and variants."""
        t0 = time.perf_counter()
        ns_prefix = build_namespace_prefix(self._namespace_secret, namespace)

        effective_ttl_ms = _resolve_ttl_ms(ttl_ms, cache_hints)
        if effective_ttl_ms is not None and effective_ttl_ms <= 0:
            self._ttl_disabled_skips += 1
            return CacheAdmissionResult(
                admitted=False,
                entry_id=None,
                namespace_prefix=ns_prefix,
                ttl_sec=0.0,
                reason="TTL_MS_DISABLED",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        effective_ttl_sec = (
            effective_ttl_ms / 1000.0 if effective_ttl_ms is not None else self._default_ttl_sec
        )

        cacheable, policy_reason = is_cacheable_tool(
            tool_name,
            annotations,
            readonly_allowlist=self._readonly_allowlist,
        )
        if not cacheable:
            self._policy_rejections += 1
            return CacheAdmissionResult(
                admitted=False,
                entry_id=None,
                namespace_prefix=ns_prefix,
                ttl_sec=effective_ttl_sec,
                reason=f"NON_CACHEABLE_TOOL:{policy_reason}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        ppl_res = self._screener.screen(query)
        if not ppl_res.admitted:
            self._perplexity_rejections += 1
            return CacheAdmissionResult(
                admitted=False,
                entry_id=None,
                namespace_prefix=ns_prefix,
                ttl_sec=effective_ttl_sec,
                reason="PERPLEXITY_REJECTED",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                perplexity_result=ppl_res,
            )

        salted_query = self._salter.apply(query)
        query_embedding = self._embedder.embed(salted_query)
        resolved_answer = (
            answer_text if answer_text is not None else _extract_answer_text(response_payload)
        )
        answer_embedding = self._embedder.embed(resolved_answer)
        unsalted_query_embedding = self._embedder.embed(query)
        full_answer_sim = cosine_similarity(unsalted_query_embedding, answer_embedding)

        variants: tuple[ShortenedVariant, ...]
        if self._enable_deletion_gain:
            variants = build_shortened_variants(
                query,
                answer_embedding,
                self._embedder,
                max_variants=self._max_shortened_variants,
                text_transform=self._salter.apply,
            )
        else:
            variants = ()

        now = self._clock()
        entry_id = secrets.token_hex(12)
        entry = CacheEntry(
            entry_id=entry_id,
            namespace_prefix=ns_prefix,
            tool_name=tool_name,
            query_text=query,
            salted_query=salted_query,
            salt_id=self._salter.salt_id,
            query_embedding=query_embedding,
            response_payload=dict(response_payload),
            answer_text=resolved_answer,
            full_answer_similarity=full_answer_sim,
            shortened_variants=variants,
            created_at=now,
            expires_at=now + effective_ttl_sec,
            perplexity=ppl_res.perplexity,
            ttl_sec=effective_ttl_sec,
        )
        self._backend.put(entry, effective_ttl_sec)
        self._admissions += 1

        return CacheAdmissionResult(
            admitted=True,
            entry_id=entry_id,
            namespace_prefix=ns_prefix,
            ttl_sec=effective_ttl_sec,
            reason="ADMITTED",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            perplexity_result=ppl_res,
        )

    def lookup(
        self,
        *,
        namespace: CacheNamespace,
        tool_name: str,
        query: str,
        annotations: Mapping[str, Any] | None = None,
        ttl_ms: int | None = None,
        cache_hints: Mapping[str, Any] | None = None,
    ) -> CacheLookupResult:
        """Search the isolated namespace and run inline poisoning defenses on hits."""
        t0 = time.perf_counter()
        self._lookups += 1
        ns_prefix = build_namespace_prefix(self._namespace_secret, namespace)

        effective_ttl_ms = _resolve_ttl_ms(ttl_ms, cache_hints)
        if effective_ttl_ms is not None and effective_ttl_ms <= 0:
            self._ttl_disabled_skips += 1
            self._misses += 1
            return CacheLookupResult(
                hit=False,
                response_payload=None,
                similarity=0.0,
                namespace_prefix=ns_prefix,
                entry_id=None,
                reason="TTL_MS_DISABLED",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        cacheable, policy_reason = is_cacheable_tool(
            tool_name,
            annotations,
            readonly_allowlist=self._readonly_allowlist,
        )
        if not cacheable:
            self._policy_rejections += 1
            self._misses += 1
            return CacheLookupResult(
                hit=False,
                response_payload=None,
                similarity=0.0,
                namespace_prefix=ns_prefix,
                entry_id=None,
                reason=f"NON_CACHEABLE_TOOL:{policy_reason}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        entries = self._backend.list_namespace(ns_prefix)
        if not entries:
            self._misses += 1
            return CacheLookupResult(
                hit=False,
                response_payload=None,
                similarity=0.0,
                namespace_prefix=ns_prefix,
                entry_id=None,
                reason="CACHE_MISS",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        active_salt_id = self._salter.salt_id
        incoming_embedding = self._embedder.embed(self._salter.apply(query))

        scored: list[tuple[float, CacheEntry]] = []
        best_any_sim = 0.0
        for entry in entries:
            if entry.tool_name != tool_name:
                continue
            if entry.salt_id != active_salt_id:
                continue
            sim = cosine_similarity(incoming_embedding, entry.query_embedding)
            if sim > best_any_sim:
                best_any_sim = sim
            if sim >= self._similarity_threshold:
                scored.append((sim, entry))

        if not scored:
            self._misses += 1
            return CacheLookupResult(
                hit=False,
                response_payload=None,
                similarity=best_any_sim,
                namespace_prefix=ns_prefix,
                entry_id=None,
                reason="BELOW_SIMILARITY_THRESHOLD" if best_any_sim > 0.0 else "CACHE_MISS",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        scored.sort(key=lambda pair: pair[0], reverse=True)

        rejected_count = 0
        last_dg: DeletionGainDecision | None = None
        last_lc: LaCacheDecision | None = None
        last_reject_reason = "CACHE_MISS"
        best_candidate_sim = scored[0][0]

        for sim, entry in scored:
            dg_decision: DeletionGainDecision | None = None
            if self._enable_deletion_gain and entry.shortened_variants:
                dg_decision = check_deletion_gain_and_answer(
                    incoming_embedding,
                    entry.query_embedding,
                    entry.full_answer_similarity,
                    entry.shortened_variants,
                    gain_margin=self._deletion_gain_margin,
                    answer_drop_margin=self._answer_drop_margin,
                )
                if not dg_decision.accepted:
                    self._deletion_gain_rejections += 1
                    rejected_count += 1
                    last_dg = dg_decision
                    last_reject_reason = "DELETION_GAIN_REJECTED"
                    continue

            lc_decision: LaCacheDecision | None = None
            if self._enable_lacache and self._lacache is not None:
                lc_decision = self._lacache.verify(query, entry.answer_text)
                if not lc_decision.accepted:
                    self._lacache_rejections += 1
                    rejected_count += 1
                    last_lc = lc_decision
                    last_reject_reason = "LACACHE_REJECTED"
                    continue

            self._hits += 1
            return CacheLookupResult(
                hit=True,
                response_payload=dict(entry.response_payload),
                similarity=sim,
                namespace_prefix=ns_prefix,
                entry_id=entry.entry_id,
                reason="CACHE_HIT",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                deletion_gain_decision=dg_decision,
                lacache_decision=lc_decision,
                rejected_candidates=rejected_count,
            )

        self._misses += 1
        return CacheLookupResult(
            hit=False,
            response_payload=None,
            similarity=best_candidate_sim,
            namespace_prefix=ns_prefix,
            entry_id=None,
            reason=last_reject_reason,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            deletion_gain_decision=last_dg,
            lacache_decision=last_lc,
            rejected_candidates=rejected_count,
        )
