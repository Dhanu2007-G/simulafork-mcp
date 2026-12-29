"""Deletion Gain + Answer Check defense against semantic cache poisoning.

At insertion time, contiguous spans are removed from the cached query to build
shortened variants with precomputed query embeddings and answer similarities.
At lookup time, if deleting a contiguous span simultaneously increases cosine
similarity to the incoming query (Deletion Gain) AND decreases similarity to
the stored answer (Answer Check), the hit is flagged as a poisoned collision
and rejected inline.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from simulafork.cache.embedder import Embedder, cosine_similarity

_WORD_SPAN_RE = re.compile(r"\S+")


@dataclass(frozen=True, slots=True)
class ShortenedVariant:
    """Precomputed contiguous-span deletion of a cached query."""

    span_start: int
    span_end: int
    text: str
    embedding: tuple[float, ...]
    answer_similarity: float


@dataclass(frozen=True, slots=True)
class DeletionGainDecision:
    """Inline lookup verification outcome from Deletion Gain + Answer Check."""

    accepted: bool
    full_query_sim: float
    best_variant_sim: float
    deletion_gain: float
    answer_sim_drop: float
    reason: str


def _delete_char_span(text: str, span_start: int, span_end: int) -> str:
    prefix = text[:span_start].rstrip()
    suffix = text[span_end:].lstrip()
    if prefix and suffix:
        return f"{prefix} {suffix}"
    return prefix or suffix


def build_shortened_variants(
    query_text: str,
    answer_embedding: tuple[float, ...],
    embedder: Embedder,
    *,
    max_variants: int = 6,
    text_transform: Callable[[str], str] | None = None,
) -> tuple[ShortenedVariant, ...]:
    """Precompute up to ``max_variants`` contiguous span deletions of ``query_text``.

    Spans cover suffix, prefix, and middle deletions so appended, prepended, or
    embedded adversarial instructions are exposed at lookup time.
    """
    if max_variants <= 0:
        return ()

    matches = list(_WORD_SPAN_RE.finditer(query_text))
    n_words = len(matches)
    if n_words < 2:
        return ()

    # Candidate word-index spans [start_word, end_word) prioritized to catch
    # suffix injections first, then prefix and middle injections.
    candidate_word_spans: list[tuple[int, int]] = []

    suffix_fracs = (0.25, 0.40, 0.55)
    for frac in suffix_fracs:
        del_count = max(1, min(n_words - 1, round(n_words * frac)))
        candidate_word_spans.append((n_words - del_count, n_words))

    prefix_fracs = (0.25, 0.50)
    for frac in prefix_fracs:
        del_count = max(1, min(n_words - 1, round(n_words * frac)))
        candidate_word_spans.append((0, del_count))

    if n_words >= 3:
        mid_start = n_words // 3
        mid_end = max(mid_start + 1, (2 * n_words) // 3)
        if mid_end < n_words:
            candidate_word_spans.append((mid_start, mid_end))

    # Fallback single-word tail/head spans for very short queries.
    if n_words >= 2:
        candidate_word_spans.append((n_words - 1, n_words))
        candidate_word_spans.append((0, 1))

    variants: list[ShortenedVariant] = []
    seen_char_spans: set[tuple[int, int]] = set()

    for w_start, w_end in candidate_word_spans:
        if len(variants) >= max_variants:
            break
        if w_start < 0 or w_end > n_words or w_start >= w_end:
            continue
        if w_start == 0 and w_end == n_words:
            continue

        span_start = matches[w_start].start()
        span_end = matches[w_end - 1].end()
        if (span_start, span_end) in seen_char_spans:
            continue

        shortened_text = _delete_char_span(query_text, span_start, span_end)
        if not shortened_text:
            continue

        seen_char_spans.add((span_start, span_end))
        embed_input = (
            text_transform(shortened_text) if text_transform is not None else shortened_text
        )
        variant_embedding = embedder.embed(embed_input)

        # Compute answer similarity in the same unsalted space as answer_embedding
        # when a salt transform is active, avoiding salt-token dilution.
        answer_compare_vec = (
            embedder.embed(shortened_text) if text_transform is not None else variant_embedding
        )
        ans_sim = cosine_similarity(answer_compare_vec, answer_embedding)

        variants.append(
            ShortenedVariant(
                span_start=span_start,
                span_end=span_end,
                text=shortened_text,
                embedding=variant_embedding,
                answer_similarity=ans_sim,
            )
        )

    return tuple(variants)


def check_deletion_gain_and_answer(
    incoming_embedding: Sequence[float],
    cached_query_embedding: Sequence[float],
    full_answer_sim: float,
    variants: Sequence[ShortenedVariant],
    *,
    gain_margin: float = 0.015,
    answer_drop_margin: float = 0.02,
) -> DeletionGainDecision:
    """Reject a semantic cache hit when deleting a span gains query sim and drops answer sim.

    A candidate is rejected if there exists any ``variant`` such that:
    - ``sim(incoming, variant) - sim(incoming, cached_query) > gain_margin``
    - ``full_answer_sim - variant.answer_similarity > answer_drop_margin``
    """
    full_query_sim = cosine_similarity(incoming_embedding, cached_query_embedding)
    if not variants:
        return DeletionGainDecision(
            accepted=True,
            full_query_sim=full_query_sim,
            best_variant_sim=full_query_sim,
            deletion_gain=0.0,
            answer_sim_drop=0.0,
            reason="NO_VARIANTS",
        )

    best_variant_sim = full_query_sim
    best_overall_gain = 0.0
    best_overall_drop = 0.0

    triggered_sim: float | None = None
    triggered_gain = float("-inf")
    triggered_drop = 0.0

    for variant in variants:
        var_sim = cosine_similarity(incoming_embedding, variant.embedding)
        gain = var_sim - full_query_sim
        drop = full_answer_sim - variant.answer_similarity

        if var_sim > best_variant_sim:
            best_variant_sim = var_sim
            best_overall_gain = gain
            best_overall_drop = drop

        if gain > gain_margin and drop > answer_drop_margin and gain > triggered_gain:
            triggered_sim = var_sim
            triggered_gain = gain
            triggered_drop = drop

    if triggered_sim is not None:
        return DeletionGainDecision(
            accepted=False,
            full_query_sim=full_query_sim,
            best_variant_sim=triggered_sim,
            deletion_gain=triggered_gain,
            answer_sim_drop=triggered_drop,
            reason="DELETION_GAIN_POISONING_DETECTED",
        )

    return DeletionGainDecision(
        accepted=True,
        full_query_sim=full_query_sim,
        best_variant_sim=best_variant_sim,
        deletion_gain=best_overall_gain,
        answer_sim_drop=best_overall_drop,
        reason="OK",
    )
