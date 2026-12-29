"""Deterministic offline n-gram embedder and lazy ONNX sentence embedder."""

from __future__ import annotations

import hashlib
import importlib
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@runtime_checkable
class Embedder(Protocol):
    """Protocol for text-to-vector embedders used by the semantic cache."""

    def embed(self, text: str) -> tuple[float, ...]:
        """Return a fixed-length float vector for ``text``."""
        ...


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute pure-Python cosine similarity in ``[-1.0, 1.0]`` between two vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} != {len(b)}.")
    if not a:
        raise ValueError("Cannot compute cosine similarity of empty vectors.")

    dot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a_sq += x * x
        norm_b_sq += y * y

    if norm_a_sq <= 0.0 or norm_b_sq <= 0.0:
        return 0.0

    sim = dot / math.sqrt(norm_a_sq * norm_b_sq)
    if sim > 1.0:
        return 1.0
    if sim < -1.0:
        return -1.0
    return sim


def _l2_normalize(values: Sequence[float]) -> tuple[float, ...]:
    norm_sq = sum(v * v for v in values)
    if norm_sq <= 0.0:
        return tuple(0.0 for _ in values)
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return tuple(v * inv_norm for v in values)


class HashedNgramEmbedder:
    """Zero-dependency, deterministic locality-preserving char/word n-gram embedder.

    Uses signed feature hashing with BLAKE2b so vectors are stable across runs
    and Python processes regardless of ``PYTHONHASHSEED``, normalized to unit L2 norm.
    """

    def __init__(self, dim: int = 128) -> None:
        if dim < 8:
            raise ValueError("Embedding dimension must be >= 8.")
        self._dim = dim

    @property
    def dim(self) -> int:
        """Dimensionality of output vectors."""
        return self._dim

    def _accumulate(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw = int.from_bytes(digest, "little")
        bucket = (raw >> 1) % self._dim
        sign = 1.0 if (raw & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    def embed(self, text: str) -> tuple[float, ...]:
        vec = [0.0] * self._dim
        lowered = text.lower().strip()
        if not lowered:
            return tuple(vec)

        words = _TOKEN_RE.findall(lowered)
        for word in words:
            self._accumulate(vec, f"w1:{word}", 2.0)

        for idx in range(len(words) - 1):
            self._accumulate(vec, f"w2:{words[idx]}|{words[idx + 1]}", 1.5)

        compact = re.sub(r"\s+", " ", lowered)
        padded = f" {compact} "
        for n, weight in ((3, 0.75), (4, 0.5)):
            if len(padded) >= n:
                for idx in range(len(padded) - n + 1):
                    self._accumulate(vec, f"c{n}:{padded[idx : idx + n]}", weight)

        return _l2_normalize(vec)


class ONNXEmbedder:
    """Lazy-loaded ONNX sentence embedder (e.g. ``bge-small-en-v1.5``).

    Imports ``onnxruntime``, ``tokenizers``, and ``numpy`` only when ``embed``
    is first invoked so offline/minimal environments never require ML extras.
    """

    def __init__(
        self,
        model_path: str | Path,
        tokenizer_path: str | Path | None = None,
        *,
        max_length: int = 512,
        normalize: bool = True,
        providers: Sequence[str] | None = None,
    ) -> None:
        self._model_path = Path(model_path)
        self._tokenizer_path = (
            Path(tokenizer_path)
            if tokenizer_path is not None
            else self._model_path.parent / "tokenizer.json"
        )
        self._max_length = max_length
        self._normalize = normalize
        self._providers = tuple(providers) if providers is not None else ("CPUExecutionProvider",)
        self._session: Any = None
        self._tokenizer: Any = None
        self._np: Any = None

    @staticmethod
    def dependencies_available() -> bool:
        """Return True if optional ONNX embedding dependencies are importable."""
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
                "ONNXEmbedder requires optional cache dependencies "
                "(onnxruntime, tokenizers, numpy)."
            ) from exc

        if not self._model_path.is_file():
            raise FileNotFoundError(f"ONNX embedding model not found: {self._model_path}")
        if not self._tokenizer_path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {self._tokenizer_path}")

        tokenizer = tokenizers_mod.Tokenizer.from_file(str(self._tokenizer_path))
        tokenizer.enable_truncation(max_length=self._max_length)
        self._tokenizer = tokenizer
        self._session = ort.InferenceSession(
            str(self._model_path),
            providers=list(self._providers),
        )
        self._np = np_mod

    def embed(self, text: str) -> tuple[float, ...]:
        self._ensure_loaded()
        np = self._np
        encoding = self._tokenizer.encode(text)
        input_ids = np.asarray([encoding.ids], dtype=np.int64)
        attention_mask = np.asarray([encoding.attention_mask], dtype=np.int64)

        input_names = {inp.name for inp in self._session.get_inputs()}
        feeds: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        outputs = self._session.run(None, feeds)
        token_embeddings = outputs[0]  # shape: [1, seq_len, hidden_dim]
        mask_expanded = attention_mask[:, :, None].astype(np.float32)
        summed = (token_embeddings * mask_expanded).sum(axis=1)
        denom = np.clip(mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
        pooled = (summed / denom)[0].tolist()
        raw_vec = tuple(float(v) for v in pooled)
        if self._normalize:
            return _l2_normalize(raw_vec)
        return raw_vec
