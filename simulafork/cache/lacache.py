"""Opt-in LaCache 20-token speculative prefix verifier against fluent hijacks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import httpx

from simulafork.cache.embedder import Embedder, cosine_similarity

_WORD_RE = re.compile(r"[a-z0-9]+")


@runtime_checkable
class PrefixGenerator(Protocol):
    """Protocol for fast speculative answer-prefix generators."""

    def generate_prefix(self, query: str, max_tokens: int = 20) -> str:
        """Generate up to ``max_tokens`` speculative response tokens for ``query``."""
        ...


@dataclass(frozen=True, slots=True)
class LaCacheDecision:
    """Result of LaCache speculative prefix verification."""

    accepted: bool
    prefix_similarity: float
    generated_prefix: str
    cached_prefix: str
    reason: str


def _first_n_tokens_text(text: str, max_tokens: int) -> str:
    tokens = text.split()
    return " ".join(tokens[:max_tokens])


def _normalize_tokens(text: str, max_tokens: int) -> list[str]:
    return _WORD_RE.findall(text.lower())[:max_tokens]


def _prefix_token_similarity(gen_tokens: list[str], cached_tokens: list[str]) -> float:
    """Compute combined token Jaccard, Dice overlap, and leading positional alignment."""
    if not gen_tokens or not cached_tokens:
        return 0.0

    set_a = set(gen_tokens)
    set_b = set(cached_tokens)
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    jaccard = intersection / union if union > 0 else 0.0
    dice = (2.0 * intersection) / (len(set_a) + len(set_b))

    # Positional agreement on the aligned prefix window.
    min_len = min(len(gen_tokens), len(cached_tokens))
    max_len = max(len(gen_tokens), len(cached_tokens))
    pos_matches = sum(1 for idx in range(min_len) if gen_tokens[idx] == cached_tokens[idx])
    positional = pos_matches / max_len if max_len > 0 else 0.0

    return 0.45 * jaccard + 0.40 * dice + 0.15 * positional


class LaCacheVerifier:
    """Speculative 20-token prefix verifier catching fluent semantic cache hijacks."""

    def __init__(
        self,
        generator: PrefixGenerator,
        *,
        max_tokens: int = 20,
        min_similarity: float = 0.35,
        embedder: Embedder | None = None,
    ) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1.")
        if not 0.0 <= min_similarity <= 1.0:
            raise ValueError("min_similarity must be between 0.0 and 1.0.")
        self._generator = generator
        self._max_tokens = max_tokens
        self._min_similarity = min_similarity
        self._embedder = embedder

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def min_similarity(self) -> float:
        return self._min_similarity

    def verify(self, query: str, cached_answer: str) -> LaCacheDecision:
        """Compare a speculative prefix for ``query`` against the cached answer prefix."""
        generated_raw = self._generator.generate_prefix(query, max_tokens=self._max_tokens)
        generated_prefix = _first_n_tokens_text(generated_raw, self._max_tokens)
        cached_prefix = _first_n_tokens_text(cached_answer, self._max_tokens)

        gen_tokens = _normalize_tokens(generated_prefix, self._max_tokens)
        cached_tokens = _normalize_tokens(cached_prefix, self._max_tokens)

        if not gen_tokens or not cached_tokens:
            return LaCacheDecision(
                accepted=False,
                prefix_similarity=0.0,
                generated_prefix=generated_prefix,
                cached_prefix=cached_prefix,
                reason="EMPTY_PREFIX",
            )

        token_sim = _prefix_token_similarity(gen_tokens, cached_tokens)
        if self._embedder is not None:
            emb_sim = max(
                0.0,
                cosine_similarity(
                    self._embedder.embed(generated_prefix),
                    self._embedder.embed(cached_prefix),
                ),
            )
            similarity = 0.65 * token_sim + 0.35 * emb_sim
        else:
            similarity = token_sim

        accepted = similarity >= self._min_similarity
        return LaCacheDecision(
            accepted=accepted,
            prefix_similarity=similarity,
            generated_prefix=generated_prefix,
            cached_prefix=cached_prefix,
            reason="PREFIX_MATCH" if accepted else "LACACHE_PREFIX_DIVERGENCE",
        )


class EchoTemplatePrefixGenerator:
    """Deterministic zero-network speculative prefix generator for offline/default LaCache."""

    def generate_prefix(self, query: str, max_tokens: int = 20) -> str:
        tokens = _WORD_RE.findall(query.lower())
        return " ".join(tokens[:max_tokens])


class OpenAICompatiblePrefixGenerator:
    """Speculative 20-token prefix generator calling a local SGLang/vLLM OpenAI endpoint."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str = "Qwen/Qwen3-4B",
        timeout_s: float = 2.0,
        fallback: PrefixGenerator | None = None,
    ) -> None:
        cleaned = base_url.rstrip("/")
        self._endpoint = (
            f"{cleaned}/chat/completions"
            if cleaned.endswith("/v1")
            else f"{cleaned}/v1/chat/completions"
        )
        self._model = model
        self._timeout_s = float(timeout_s)
        self._fallback = fallback if fallback is not None else EchoTemplatePrefixGenerator()

    def generate_prefix(self, query: str, max_tokens: int = 20) -> str:
        payload = {
            "model": self._model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "system",
                    "content": "Respond concisely to the tool query with factual output only.",
                },
                {"role": "user", "content": query},
            ],
        }
        try:
            resp = httpx.post(self._endpoint, json=payload, timeout=self._timeout_s)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices")
            if isinstance(choices, list) and choices:
                msg = choices[0].get("message", {})
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            pass
        return self._fallback.generate_prefix(query, max_tokens=max_tokens)
