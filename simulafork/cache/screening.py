"""Perplexity-based admission screening to reject high-entropy collision suffixes."""

from __future__ import annotations

import asyncio
import importlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

_VOWELS = frozenset("aeiouy")
_CONSONANT_RUN_RE = re.compile(r"[bcdfghjklmnpqrstvwxz]{5,}")
_EXOTIC_SYMBOLS = frozenset("!#$%^&*~|\\`<>[]{};=+")
_BENIGN_PUNCT = frozenset(".,?'-_/:@()\"")

# Approximate English + technical text character unigram probabilities.
_CHAR_UNIGRAM_PROB: dict[str, float] = {
    " ": 0.165,
    "e": 0.105,
    "t": 0.075,
    "a": 0.068,
    "o": 0.062,
    "i": 0.058,
    "n": 0.057,
    "s": 0.053,
    "r": 0.050,
    "h": 0.048,
    "l": 0.034,
    "d": 0.034,
    "c": 0.025,
    "u": 0.024,
    "m": 0.021,
    "f": 0.019,
    "p": 0.018,
    "g": 0.017,
    "w": 0.017,
    "y": 0.016,
    "b": 0.013,
    "v": 0.009,
    "k": 0.007,
    "x": 0.0020,
    "j": 0.0018,
    "q": 0.0012,
    "z": 0.0012,
}

# Common English character bigrams for smoothed character-level surprisal.
_COMMON_BIGRAMS: frozenset[str] = frozenset(
    {
        "th",
        "he",
        "in",
        "er",
        "an",
        "re",
        "on",
        "at",
        "en",
        "nd",
        "ti",
        "es",
        "or",
        "te",
        "of",
        "ed",
        "is",
        "it",
        "al",
        "ar",
        "st",
        "to",
        "nt",
        "ng",
        "se",
        "ha",
        "as",
        "ou",
        "io",
        "le",
        "ve",
        "co",
        "me",
        "de",
        "hi",
        "ri",
        "ro",
        "ic",
        "ne",
        "ea",
        "ra",
        "ce",
        "li",
        "ch",
        "ll",
        "be",
        "ma",
        "si",
        "om",
        "ur",
        "ca",
        "el",
        "ta",
        "la",
        "ns",
        "di",
        "fo",
        "ho",
        "pe",
        "ec",
        "pr",
        "no",
        "ct",
        "us",
        "ac",
        "ot",
        "il",
        "tr",
        "ly",
        "nc",
        "et",
        "ut",
        "ss",
        "so",
        "rs",
        "un",
        "lo",
        "wa",
        "ge",
        "ie",
        "wh",
        "ee",
        "wi",
        "em",
        "ad",
        "ol",
        "rt",
        "po",
        "we",
        "na",
        "ul",
        "ni",
        "ts",
        "mo",
        "ow",
        "pa",
        "im",
        "mi",
        "ai",
        "sh",
        "ir",
        "su",
        "id",
        "os",
        "iv",
        "ia",
        "am",
        "fi",
        "ci",
        "vi",
        "pl",
        "ig",
        "tu",
        "ev",
        "ld",
        "ry",
        "mp",
        "fe",
        "bl",
        "ab",
        "gh",
        "ty",
        "op",
        "wo",
        "sa",
        "ay",
        "ex",
        "ke",
        "fr",
        "oo",
        "av",
        "ag",
        "if",
        "ap",
        "gr",
        "qu",
        "sp",
        "da",
        "br",
        "sc",
        "cl",
        "cr",
        "fl",
        "gl",
        "sl",
        "sm",
        "sn",
        "sw",
        "tw",
        "wr",
        "ck",
        "kn",
        "ph",
        "ue",
        "oa",
        "au",
        "eu",
        "oi",
        "ey",
        "oy",
        "uy",
    }
)


@dataclass(frozen=True, slots=True)
class PerplexityResult:
    """Result of perplexity admission screening."""

    perplexity: float
    admitted: bool
    threshold: float
    backend: str


@runtime_checkable
class PerplexityBackend(Protocol):
    """Protocol for perplexity scoring backends."""

    @property
    def name(self) -> str:
        """Identifier of this perplexity backend."""
        ...

    def score_perplexity(self, text: str) -> float:
        """Return the perplexity score (lower = more natural, higher = more anomalous)."""
        ...


def _char_class(ch: str) -> str:
    if ch.isalpha():
        return "a"
    if ch.isdigit():
        return "d"
    if ch.isspace():
        return "s"
    if ch in _EXOTIC_SYMBOLS:
        return "x"
    if ch in _BENIGN_PUNCT:
        return "p"
    return "o"


def _char_surprisal_nats(prev: str, curr: str) -> float:
    """Return smoothed character-level negative log-likelihood in nats."""
    c = curr.lower()
    if c in _CHAR_UNIGRAM_PROB:
        base_p = _CHAR_UNIGRAM_PROB[c]
    elif c.isdigit():
        base_p = 0.0045
    elif c in _BENIGN_PUNCT:
        base_p = 0.0040
    elif c in _EXOTIC_SYMBOLS:
        base_p = 0.00025
    else:
        base_p = 0.00010

    pair = f"{prev.lower()}{c}"
    if pair in _COMMON_BIGRAMS:
        prob = min(0.35, base_p * 2.4)
    elif prev == " " and c.isalpha():
        prob = min(0.25, base_p * 1.45)
    elif c == " " and prev.isalpha():
        prob = 0.19
    elif prev.isalpha() and c.isalpha():
        # Unseen letter-to-letter transition: mild penalty.
        prob = base_p * 0.42
    elif prev.isdigit() and c.isdigit():
        prob = 0.08
    elif c in _EXOTIC_SYMBOLS or prev in _EXOTIC_SYMBOLS:
        prob = base_p * 0.25
    else:
        prob = base_p * 0.75

    return -math.log(max(prob, 1e-7))


def _token_gibberish_penalty(token: str) -> float:
    """Return additive nats penalty for non-word / high-entropy adversarial tokens."""
    stripped = token.strip(".,?!:;\"'()[]")
    if len(stripped) < 4:
        return 0.0

    # Allow standard emails, URLs, and file paths without false-positive penalties.
    lower = stripped.lower()
    if lower.startswith(("http://", "https://")) or (
        "@" in stripped and "." in stripped and not any(ch in _EXOTIC_SYMBOLS for ch in stripped)
    ):
        return 0.0

    penalty = 0.0
    exotic_count = sum(1 for ch in stripped if ch in _EXOTIC_SYMBOLS)
    digit_count = sum(1 for ch in stripped if ch.isdigit())
    alpha_count = sum(1 for ch in stripped if ch.isalpha())

    transitions = 0
    prev_cls = _char_class(stripped[0])
    for ch in stripped[1:]:
        cls = _char_class(ch)
        if cls != prev_cls:
            transitions += 1
            prev_cls = cls

    # Mixed alphanumeric + exotic symbols inside one token (classic GCG/collision suffix).
    if exotic_count >= 1 and (alpha_count >= 2 or digit_count >= 1):
        penalty += 0.85 * exotic_count
    if exotic_count >= 2:
        penalty += 1.0

    # Rapid class switching inside a token (e.g. xq9#k!z7@v2p).
    if transitions >= 4 and len(stripped) >= 6:
        penalty += 0.35 * (transitions - 3)

    # Pure alphabetic tokens with unnatural consonant structure.
    if alpha_count == len(stripped) and len(stripped) >= 5:
        vowel_count = sum(1 for ch in lower if ch in _VOWELS)
        if vowel_count == 0:
            penalty += 1.65
        elif _CONSONANT_RUN_RE.search(lower) is not None:
            penalty += 1.25

    # Mixed letters and digits with many alternations (e.g. a9k2z7m4).
    if alpha_count >= 3 and digit_count >= 2 and transitions >= 4:
        penalty += 1.1

    return min(penalty, 5.5)


class CharEntropyPerplexityBackend:
    """Zero-dependency statistical perplexity proxy for offline admission screening.

    Combines character-bigram cross-entropy, peak sliding-window surprisal (so a
    short adversarial suffix appended to a long benign prompt is still caught),
    and token-level gibberish/symbol-entropy penalties.
    """

    def __init__(self, *, window_chars: int = 24, window_stride: int = 6) -> None:
        if window_chars < 4:
            raise ValueError("window_chars must be >= 4.")
        if window_stride < 1:
            raise ValueError("window_stride must be >= 1.")
        self._window_chars = window_chars
        self._window_stride = window_stride

    @property
    def name(self) -> str:
        return "char_entropy"

    def score_perplexity(self, text: str) -> float:
        cleaned = " ".join(text.split())
        if not cleaned:
            return 1.0

        surprisals: list[float] = []
        prev = " "
        for ch in cleaned:
            surprisals.append(_char_surprisal_nats(prev, ch))
            prev = ch

        mean_nats = sum(surprisals) / len(surprisals)

        if len(surprisals) <= self._window_chars:
            peak_window_nats = mean_nats
        else:
            peak_window_nats = mean_nats
            end_limit = len(surprisals) - self._window_chars + 1
            for start in range(0, end_limit, self._window_stride):
                window = surprisals[start : start + self._window_chars]
                w_mean = sum(window) / len(window)
                if w_mean > peak_window_nats:
                    peak_window_nats = w_mean
            # Always include the final tail window where adversarial suffixes land.
            tail_window = surprisals[-self._window_chars :]
            tail_mean = sum(tail_window) / len(tail_window)
            if tail_mean > peak_window_nats:
                peak_window_nats = tail_mean

        tokens = cleaned.split(" ")
        token_penalties = [_token_gibberish_penalty(tok) for tok in tokens]
        max_token_penalty = max(token_penalties, default=0.0)
        anomalous_tokens = sum(1 for p in token_penalties if p >= 1.0)
        multi_token_bonus = 0.45 * max(0, anomalous_tokens - 1)

        combined_nats = (
            0.40 * mean_nats
            + 0.60 * peak_window_nats
            + 0.85 * max_token_penalty
            + multi_token_bonus
        )
        # Clamp exponent for numerical safety.
        clamped = max(0.0, min(combined_nats, 14.0))
        return float(math.exp(clamped))


class GPT2ONNXPerplexityBackend:
    """Lazy-loaded GPT-2 ONNX reference language model perplexity scorer.

    Computes exact autoregressive perplexity
    ``exp(-1/n * sum_t log P(w_t | w_{<t}))`` when ``onnxruntime``,
    ``tokenizers``, and ``numpy`` plus an exported GPT-2 ONNX model are present.
    """

    def __init__(
        self,
        model_path: str | Path,
        tokenizer_path: str | Path | None = None,
        *,
        max_length: int = 512,
        providers: Sequence[str] | None = None,
    ) -> None:
        self._model_path = Path(model_path)
        self._tokenizer_path = (
            Path(tokenizer_path)
            if tokenizer_path is not None
            else self._model_path.parent / "tokenizer.json"
        )
        self._max_length = max_length
        self._providers = tuple(providers) if providers is not None else ("CPUExecutionProvider",)
        self._session: Any = None
        self._tokenizer: Any = None
        self._np: Any = None

    @property
    def name(self) -> str:
        return "gpt2_onnx"

    @staticmethod
    def dependencies_available() -> bool:
        """Return True if optional GPT-2 ONNX dependencies are importable."""
        for module_name in ("onnxruntime", "tokenizers", "numpy"):
            try:
                importlib.import_module(module_name)
            except ImportError:
                return False
        return True

    def _ensure_loaded(self) -> None:
        if self._session is not None and self._tokenizer is not None and self._np is not None:
            return
        try:
            ort = importlib.import_module("onnxruntime")
            tokenizers_mod = importlib.import_module("tokenizers")
            np_mod = importlib.import_module("numpy")
        except ImportError as exc:
            raise RuntimeError(
                "GPT2ONNXPerplexityBackend requires optional cache dependencies "
                "(onnxruntime, tokenizers, numpy)."
            ) from exc

        if not self._model_path.is_file():
            raise FileNotFoundError(f"GPT-2 ONNX model not found: {self._model_path}")
        if not self._tokenizer_path.is_file():
            raise FileNotFoundError(f"GPT-2 tokenizer file not found: {self._tokenizer_path}")

        tokenizer = tokenizers_mod.Tokenizer.from_file(str(self._tokenizer_path))
        tokenizer.enable_truncation(max_length=self._max_length)
        self._tokenizer = tokenizer
        self._session = ort.InferenceSession(
            str(self._model_path),
            providers=list(self._providers),
        )
        self._np = np_mod

    def score_perplexity(self, text: str) -> float:
        self._ensure_loaded()
        np = self._np
        encoding = self._tokenizer.encode(text)
        ids = encoding.ids
        if len(ids) < 2:
            return 1.0

        input_ids = np.asarray([ids], dtype=np.int64)
        input_names = {inp.name for inp in self._session.get_inputs()}
        feeds: dict[str, Any] = {"input_ids": input_ids}
        if "attention_mask" in input_names:
            feeds["attention_mask"] = np.ones_like(input_ids, dtype=np.int64)
        if "position_ids" in input_names:
            feeds["position_ids"] = np.arange(len(ids), dtype=np.int64)[None, :]

        logits = self._session.run(None, feeds)[0][0]  # shape: [seq_len, vocab_size]
        shift_logits = logits[:-1, :].astype(np.float64)
        shift_labels = np.asarray(ids[1:], dtype=np.int64)

        # Numerically stable log-softmax along vocab axis.
        max_logits = np.max(shift_logits, axis=-1, keepdims=True)
        shifted = shift_logits - max_logits
        log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1))
        target_logits = shifted[np.arange(len(shift_labels)), shift_labels]
        token_log_probs = target_logits - log_sum_exp
        mean_nll = float(-np.mean(token_log_probs))
        return float(math.exp(min(mean_nll, 20.0)))


class PerplexityScreener:
    """Sync/async admission gate rejecting cache keys whose perplexity exceeds threshold."""

    def __init__(
        self,
        *,
        threshold: float = 120.0,
        backend: PerplexityBackend | None = None,
    ) -> None:
        if threshold <= 0.0:
            raise ValueError("Perplexity threshold must be > 0.")
        self._threshold = float(threshold)
        self._backend: PerplexityBackend = (
            backend if backend is not None else CharEntropyPerplexityBackend()
        )

    @property
    def threshold(self) -> float:
        """Maximum admissible perplexity score."""
        return self._threshold

    @property
    def backend(self) -> PerplexityBackend:
        """Underlying perplexity scoring backend."""
        return self._backend

    def screen(self, text: str) -> PerplexityResult:
        """Synchronously score ``text`` and return admission decision."""
        ppl = self._backend.score_perplexity(text)
        return PerplexityResult(
            perplexity=ppl,
            admitted=ppl <= self._threshold,
            threshold=self._threshold,
            backend=self._backend.name,
        )

    async def screen_async(self, text: str) -> PerplexityResult:
        """Asynchronously score ``text`` without blocking the event loop."""
        return await asyncio.to_thread(self.screen, text)
