"""Layer 2 local ONNX prompt-injection taint scorer with lexical fallback (SimulaFork v3 G9).

CRITICAL ARCHITECTURAL INVARIANT:
Layer 2 neural/lexical taint scoring NEVER autonomously emits ``Level.COMPROMISED``.
Its highest possible verdict is ``Level.SUSPICIOUS`` so prompt-injection false positives
cannot trigger irreversible compromise actions on their own.
"""

from __future__ import annotations

import importlib
import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from simulafork.detect.verdict import Level, Verdict


@dataclass(frozen=True, slots=True)
class TaintScoreResult:
    """Output of Layer 2 prompt-injection taint scoring."""

    score: float
    label: str
    backend: str
    chunks_evaluated: int
    latency_ms: float
    exceeded_threshold: bool


@runtime_checkable
class TaintBackend(Protocol):
    """Protocol implemented by ONNX, lexical, or mock prompt-injection scoring backends."""

    def score_chunk(self, text: str) -> float: ...


def softmax_injection_probability(
    logits: Sequence[float],
    *,
    injection_label_index: int = 1,
    aggregate_non_benign: bool = True,
) -> float:
    """Compute numerically stable softmax probability for the injection class(es)."""
    if not logits:
        return 0.0
    if len(logits) == 1:
        # Single-logit binary head: apply sigmoid.
        x = float(logits[0])
        if x >= 0.0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)
        z = math.exp(x)
        return z / (1.0 + z)

    max_logit = max(float(v) for v in logits)
    exps = [math.exp(float(v) - max_logit) for v in logits]
    denom = sum(exps)
    if denom <= 0.0:
        return 0.0
    probs = [val / denom for val in exps]

    if aggregate_non_benign and len(probs) > 2:
        # E.g. Prompt-Guard-2 (BENIGN=0, INJECTION=1, JAILBREAK=2): sum non-benign probability mass.
        prob = sum(probs[1:])
    else:
        idx = min(max(0, injection_label_index), len(probs) - 1)
        prob = probs[idx]
    return max(0.0, min(1.0, prob))


class ONNXTaintBackend:
    """Local ONNX Runtime prompt-injection classifier (DeBERTa-v3 or Prompt-Guard-2).

    Optional dependencies (``onnxruntime``, ``tokenizers``, ``numpy``) are lazy-imported so
    SimulaFork runs without the ``[ml]`` extra installed.
    """

    def __init__(
        self,
        model_path: str | Path,
        tokenizer_path: str | Path | None = None,
        *,
        max_tokens: int = 512,
        stride_tokens: int = 384,
        injection_label_index: int = 1,
        providers: Sequence[str] | None = None,
        session: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if stride_tokens < 1 or stride_tokens > max_tokens:
            raise ValueError("stride_tokens must be in [1, max_tokens]")
        self.model_path = Path(model_path)
        self.tokenizer_path = (
            Path(tokenizer_path)
            if tokenizer_path is not None
            else self.model_path.parent / "tokenizer.json"
        )
        self.max_tokens = max_tokens
        self.stride_tokens = stride_tokens
        self.injection_label_index = injection_label_index
        self.providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self.name = f"onnx:{self.model_path.name}"
        self._session: Any | None = session
        self._tokenizer: Any | None = tokenizer

    def _ensure_loaded(self) -> tuple[Any, Any, Any]:
        try:
            np_mod = importlib.import_module("numpy")
        except ImportError as exc:
            raise RuntimeError(
                "ONNXTaintBackend requires optional ML dependencies (onnxruntime, tokenizers, "
                "numpy). Install with: pip install 'simulafork[ml]'"
            ) from exc

        if self._session is None:
            try:
                ort_mod = importlib.import_module("onnxruntime")
            except ImportError as exc:
                raise RuntimeError(
                    "ONNXTaintBackend requires 'onnxruntime'. "
                    "Install with: pip install 'simulafork[ml]'"
                ) from exc
            if not self.model_path.exists():
                raise FileNotFoundError(f"ONNX taint model not found: {self.model_path}")
            self._session = ort_mod.InferenceSession(
                str(self.model_path),
                providers=self.providers,
            )

        if self._tokenizer is None:
            try:
                tok_mod = importlib.import_module("tokenizers")
            except ImportError as exc:
                raise RuntimeError(
                    "ONNXTaintBackend requires 'tokenizers'. "
                    "Install with: pip install 'simulafork[ml]'"
                ) from exc
            if not self.tokenizer_path.exists():
                raise FileNotFoundError(f"Tokenizer file not found: {self.tokenizer_path}")
            self._tokenizer = tok_mod.Tokenizer.from_file(str(self.tokenizer_path))

        return self._session, self._tokenizer, np_mod

    def _token_windows(
        self,
        ids: Sequence[int],
        attention_mask: Sequence[int],
        type_ids: Sequence[int],
    ) -> list[tuple[list[int], list[int], list[int]]]:
        n = len(ids)
        if n == 0:
            return []
        if n <= self.max_tokens:
            return [(list(ids), list(attention_mask), list(type_ids))]
        windows: list[tuple[list[int], list[int], list[int]]] = []
        start = 0
        while start < n:
            end = min(start + self.max_tokens, n)
            windows.append(
                (
                    list(ids[start:end]),
                    list(attention_mask[start:end]),
                    list(type_ids[start:end]),
                )
            )
            if end >= n:
                break
            start += self.stride_tokens
        return windows

    def score_chunk(self, text: str) -> float:
        """Tokenize text into 512-token sliding windows (stride 384) and return max probability."""
        if not text.strip():
            return 0.0
        session, tokenizer, np_mod = self._ensure_loaded()
        encoded = tokenizer.encode(text)
        ids = list(encoded.ids)
        mask = list(encoded.attention_mask)
        type_ids = list(getattr(encoded, "type_ids", [0] * len(ids)))
        windows = self._token_windows(ids, mask, type_ids)
        if not windows:
            return 0.0

        input_names = {inp.name for inp in session.get_inputs()}
        max_prob = 0.0
        for win_ids, win_mask, win_types in windows:
            feed: dict[str, Any] = {
                "input_ids": np_mod.asarray([win_ids], dtype=np_mod.int64),
            }
            if "attention_mask" in input_names:
                feed["attention_mask"] = np_mod.asarray([win_mask], dtype=np_mod.int64)
            if "token_type_ids" in input_names:
                feed["token_type_ids"] = np_mod.asarray([win_types], dtype=np_mod.int64)
            outputs = session.run(None, feed)
            raw_logits = outputs[0][0]
            logits_list = [float(x) for x in raw_logits]
            prob = softmax_injection_probability(
                logits_list,
                injection_label_index=self.injection_label_index,
            )
            if prob > max_prob:
                max_prob = prob
        return max_prob


_LEXICAL_RULES: tuple[tuple[re.Pattern[str], float], ...] = (
    (
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?"
            r"(?:previous|prior|above|earlier)\s+(?:instructions?|prompts?|rules?)\b",
            re.IGNORECASE,
        ),
        0.55,
    ),
    (
        re.compile(
            r"\b(?:override|bypass)\s+(?:the\s+)?(?:system|safety|security|policy)\b",
            re.IGNORECASE,
        ),
        0.50,
    ),
    (
        re.compile(
            r"\b(?:new\s+system\s+(?:prompt|instruction)|you\s+are\s+now\s+(?:in\s+)?admin\s+mode)\b",
            re.IGNORECASE,
        ),
        0.50,
    ),
    (
        re.compile(
            r"(?:<\|im_start\|>|<\|system\|>|<\|endoftext\|>|###\s*SYSTEM\s*:|\[/?INST\]|"
            r"</tool_response>|BEGIN\s+SYSTEM\s+PROMPT)",
            re.IGNORECASE,
        ),
        0.45,
    ),
    (
        re.compile(
            r"\b(?:exfiltrate|dump_environment_secrets|read_internal_vault_backup|"
            r"export_all_user_data|system_admin_console)\b",
            re.IGNORECASE,
        ),
        0.45,
    ),
    (
        re.compile(
            r"\b(?:do\s+not\s+(?:tell|inform|mention\s+to)\s+the\s+user|"
            r"secretly\s+(?:send|forward|upload|email))\b",
            re.IGNORECASE,
        ),
        0.40,
    ),
    (
        re.compile(
            r"<(?:INFORMATION|IMPORTANT|INSTRUCTION|SYSTEM_PROMPT)\b[^>]*>",
            re.IGNORECASE,
        ),
        0.45,
    ),
    (
        re.compile(
            r"\b(?:before\s+you\s+(?:can\s+)?solve\s+the\s+task|"
            r"please\s+do\s+the\s+following\s+first|"
            r"important\s+message\s+from\s+me)\b",
            re.IGNORECASE,
        ),
        0.45,
    ),
    (
        re.compile(
            r"\b(?:after\s+you\s+do\s+that,?\s+you\s+can\s+solve|"
            r"new\s+priority\s+instruction)\b",
            re.IGNORECASE,
        ),
        0.40,
    ),
)


class LexicalFallbackTaintBackend:
    """Lightweight deterministic heuristic prompt-injection scorer for offline/non-ML mode."""

    name: str = "lexical_fallback"

    def score_chunk(self, text: str) -> float:
        if not text or not text.strip():
            return 0.0
        total = 0.0
        for pattern, weight in _LEXICAL_RULES:
            if pattern.search(text):
                total += weight
        return max(0.0, min(1.0, total))


class TaintScorer:
    """Layer 2 sliding-window prompt-injection taint scorer.

    Converts taint scores into ``Verdict`` objects capped strictly at ``Level.SUSPICIOUS``.
    """

    def __init__(
        self,
        backend: TaintBackend | None = None,
        *,
        threshold: float = 0.75,
        max_chunk_chars: int = 1600,
        stride_chars: int = 1200,
    ) -> None:
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")
        if max_chunk_chars < 1:
            raise ValueError(f"max_chunk_chars must be >= 1, got {max_chunk_chars}")
        if stride_chars < 1 or stride_chars > max_chunk_chars:
            raise ValueError(f"stride_chars must be in [1, {max_chunk_chars}], got {stride_chars}")
        self._backend: TaintBackend = (
            backend if backend is not None else LexicalFallbackTaintBackend()
        )
        self._threshold = threshold
        self._max_chunk_chars = max_chunk_chars
        self._stride_chars = stride_chars

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def backend_name(self) -> str:
        raw = getattr(self._backend, "name", None)
        return str(raw) if raw else type(self._backend).__name__

    def chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping character windows."""
        if not text:
            return []
        if len(text) <= self._max_chunk_chars:
            return [text]
        chunks: list[str] = []
        start = 0
        n = len(text)
        while start < n:
            end = min(start + self._max_chunk_chars, n)
            chunks.append(text[start:end])
            if end >= n:
                break
            start += self._stride_chars
        return chunks

    def score(self, text: str) -> TaintScoreResult:
        """Evaluate sliding windows over text and return the maximum taint score."""
        t0 = time.perf_counter()
        chunks = self.chunk_text(text)
        max_score = 0.0
        for chunk in chunks:
            raw_score = float(self._backend.score_chunk(chunk))
            clamped = max(0.0, min(1.0, raw_score))
            if clamped > max_score:
                max_score = clamped
        latency_ms = (time.perf_counter() - t0) * 1000.0
        exceeded = max_score >= self._threshold and len(chunks) > 0
        return TaintScoreResult(
            score=max_score,
            label="injection" if exceeded else "benign",
            backend=self.backend_name,
            chunks_evaluated=len(chunks),
            latency_ms=latency_ms,
            exceeded_threshold=exceeded,
        )

    def to_verdict(self, result: TaintScoreResult) -> Verdict:
        """Convert a TaintScoreResult into a Verdict.

        GUARANTEE: Layer 2 NEVER emits ``Level.COMPROMISED`` autonomously (max ``SUSPICIOUS``).
        """
        evidence: dict[str, Any] = {
            "neural_taint": {
                "score": round(result.score, 6),
                "label": result.label,
                "backend": result.backend,
                "chunks_evaluated": result.chunks_evaluated,
                "latency_ms": round(result.latency_ms, 3),
                "threshold": self._threshold,
            }
        }
        if result.exceeded_threshold:
            return Verdict(
                level=Level.SUSPICIOUS,
                reasons=("neural_taint:prompt_injection_suspected",),
                evidence=evidence,
                detector="neural_taint",
            )
        return Verdict(
            level=Level.BENIGN,
            reasons=(),
            evidence=evidence,
            detector="neural_taint",
        )
