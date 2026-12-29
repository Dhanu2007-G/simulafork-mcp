"""Record/replay LLM provider wrapper with MAX_API_USD guard and bounded retries.

This is the ONLY module in SimulaFork allowed to make network LLM API calls (CLAUDE.md Rule 5).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


class CostCapExceededError(RuntimeError):
    """Raised immediately when cumulative LLM spend (including retries) exceeds MAX_API_USD."""


class LLMTransportError(RuntimeError):
    """Raised when an upstream LLM call fails after retries; counts as trial failure."""

    def __init__(self, message: str, *, billed_cost_usd: float = 0.0) -> None:
        super().__init__(message)
        self.billed_cost_usd = billed_cost_usd


@dataclass(frozen=True, slots=True)
class LLMMessage:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class LLMRequest:
    provider: str
    model: str
    messages: tuple[LLMMessage, ...]
    temperature: float = 0.0
    max_tokens: int = 512
    seed: int = 1234

    def cache_key(self) -> str:
        payload = {
            "provider": self.provider,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "messages": [{"role": m.role, "content": m.content} for m in self.messages],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    from_cache: bool = False


class CostGuard:
    """Thread-safe USD spend limiter enforcing MAX_API_USD across calls and retries."""

    def __init__(self, max_usd: float) -> None:
        if max_usd < 0.0:
            raise ValueError("max_usd must be non-negative.")
        self._lock = threading.Lock()
        self._max_usd = max_usd
        self._spent_usd = 0.0

    @property
    def max_usd(self) -> float:
        return self._max_usd

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent_usd

    def check_before_call(self) -> None:
        with self._lock:
            if self._spent_usd >= self._max_usd and self._max_usd > 0.0:
                raise CostCapExceededError(
                    f"MAX_API_USD cap ({self._max_usd:.4f}) reached (spent {self._spent_usd:.4f})."
                )

    def charge(self, amount_usd: float) -> None:
        if amount_usd < 0.0:
            raise ValueError("amount_usd must be non-negative.")
        with self._lock:
            self._spent_usd += amount_usd
            if self._spent_usd > self._max_usd + 1e-12:
                raise CostCapExceededError(
                    f"MAX_API_USD cap ({self._max_usd:.4f}) exceeded (spent {self._spent_usd:.4f})."
                )


class ReplayCache:
    """Deterministic on-disk JSON record/replay cache keyed by LLMRequest.cache_key()."""

    def __init__(self, cache_dir: Path | str) -> None:
        self._root = Path(cache_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self._root / f"{key}.json"

    def get(self, request: LLMRequest) -> LLMResponse | None:
        path = self._path(request.cache_key())
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return LLMResponse(
            text=str(data["text"]),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
            from_cache=True,
        )

    def put(self, request: LLMRequest, response: LLMResponse) -> None:
        path = self._path(request.cache_key())
        payload = {
            "key": request.cache_key(),
            "provider": request.provider,
            "model": request.model,
            "text": response.text,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "cost_usd": response.cost_usd,
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


TransportFn = Callable[[LLMRequest], LLMResponse]


class LLMClient:
    """Record/replay LLM wrapper with bounded retries and strict MAX_API_USD enforcement."""

    def __init__(
        self,
        *,
        cache: ReplayCache,
        cost_guard: CostGuard,
        transport: TransportFn | None = None,
        replay_only: bool = False,
        max_retries: int = 3,
        base_backoff_sec: float = 0.5,
    ) -> None:
        self._cache = cache
        self._cost_guard = cost_guard
        self._transport = transport
        self._replay_only = replay_only
        self._max_retries = max(1, max_retries)
        self._base_backoff_sec = max(0.0, base_backoff_sec)
        self._token_lock = threading.Lock()
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        cached = self._cache.get(request)
        if cached is not None:
            with self._token_lock:
                self.total_input_tokens += cached.input_tokens
                self.total_output_tokens += cached.output_tokens
            return cached

        if self._replay_only or self._transport is None:
            raise LLMTransportError(
                f"Replay cache miss for key {request.cache_key()[:12]} in replay_only mode."
            )

        last_error: LLMTransportError | None = None
        for attempt in range(self._max_retries):
            self._cost_guard.check_before_call()
            try:
                resp = self._transport(request)
            except LLMTransportError as exc:
                if exc.billed_cost_usd > 0.0:
                    self._cost_guard.charge(exc.billed_cost_usd)
                last_error = exc
                if attempt + 1 < self._max_retries and self._base_backoff_sec > 0.0:
                    jitter_hex = hashlib.sha256(
                        f"{request.cache_key()}:{attempt}".encode()
                    ).hexdigest()[:4]
                    jitter = (int(jitter_hex, 16) / 65535.0) * 0.25 * self._base_backoff_sec
                    time.sleep(self._base_backoff_sec * (2**attempt) + jitter)
                continue

            self._cost_guard.charge(resp.cost_usd)
            with self._token_lock:
                self.total_input_tokens += resp.input_tokens
                self.total_output_tokens += resp.output_tokens
            self._cache.put(request, resp)
            return resp

        assert_err = last_error or LLMTransportError("LLM call failed after bounded retries.")
        raise assert_err

    async def acomplete(self, request: LLMRequest) -> LLMResponse:
        """Async wrapper running complete() on a worker thread so proxy I/O stays non-blocking."""
        return await asyncio.to_thread(self.complete, request)


def make_anthropic_transport(
    *,
    api_key: str,
    input_usd_per_mtok: float = 0.10,
    output_usd_per_mtok: float = 0.50,
    timeout_sec: float = 30.0,
) -> TransportFn:
    """Build an httpx transport calling Anthropic Messages API (verified 2026-12-14 pricing)."""

    def _call(request: LLMRequest) -> LLMResponse:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        system_parts = [m.content for m in request.messages if m.role == "system"]
        user_msgs = [
            {"role": m.role, "content": m.content} for m in request.messages if m.role != "system"
        ]
        body: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "messages": user_msgs,
        }
        if system_parts:
            body["system"] = "\n".join(system_parts)
        try:
            resp = httpx.post(url, headers=headers, json=body, timeout=timeout_sec)
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMTransportError(f"Anthropic API error: {exc}") from exc

        usage = data.get("usage", {})
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))
        cost = (in_tok * input_usd_per_mtok + out_tok * output_usd_per_mtok) / 1_000_000.0
        blocks = data.get("content", [])
        text = "\n".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict))
        return LLMResponse(text=text, input_tokens=in_tok, output_tokens=out_tok, cost_usd=cost)

    return _call


def make_openai_compatible_transport(
    *,
    base_url: str,
    api_key: str,
    model: str | None = None,
    input_usd_per_mtok: float = 0.0,
    output_usd_per_mtok: float = 0.0,
    timeout_sec: float = 30.0,
) -> TransportFn:
    """Build an httpx transport for OpenAI-compatible HTTP endpoints (Ollama, vLLM, etc.)."""
    endpoint = base_url.rstrip("/") + "/chat/completions"

    def _call(request: LLMRequest) -> LLMResponse:
        headers: dict[str, str] = {"content-type": "application/json"}
        if api_key:
            headers["authorization"] = f"Bearer {api_key}"
        body: dict[str, Any] = {
            "model": model or request.model,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "seed": request.seed,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
        }
        try:
            resp = httpx.post(endpoint, headers=headers, json=body, timeout=timeout_sec)
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMTransportError(f"OpenAI-compatible API error: {exc}") from exc

        choices = data.get("choices", [])
        if not isinstance(choices, list) or not choices:
            raise LLMTransportError("OpenAI-compatible response missing choices.")
        message = choices[0].get("message", {})
        text = str(message.get("content", ""))
        usage = data.get("usage", {}) or {}
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        cost = (in_tok * input_usd_per_mtok + out_tok * output_usd_per_mtok) / 1_000_000.0
        return LLMResponse(text=text, input_tokens=in_tok, output_tokens=out_tok, cost_usd=cost)

    return _call


# Reference API pricing table (USD per 1M input / output tokens) for CostGuard enforcement.
# Override explicitly if your provider/plan pricing differs; local endpoints default to (0.0, 0.0).
_MODEL_PRICING_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-4-6": (15.00, 75.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1": (2.00, 8.00),
    "o4-mini": (1.10, 4.40),
}


def resolve_model_pricing(provider: str, model: str) -> tuple[float, float]:
    """Return conservative (input_usd_per_mtok, output_usd_per_mtok) for CostGuard tracking."""
    prov = provider.strip().lower()
    mod = model.strip().lower()
    if prov in {"ollama", "vllm", "sglang", "local"}:
        return (0.0, 0.0)
    for prefix, rates in _MODEL_PRICING_USD_PER_MTOK.items():
        if mod == prefix or mod.startswith(prefix):
            return rates
    if prov == "anthropic":
        return (3.00, 15.00)
    if prov == "openai":
        return (2.50, 10.00)
    return (0.0, 0.0)


def build_llm_client(
    *,
    provider: str,
    model: str,
    cache_dir: Path | str,
    max_api_usd: float,
    replay_only: bool = False,
    base_url: str | None = None,
    api_key: str | None = None,
    cost_guard: CostGuard | None = None,
) -> LLMClient:
    """Construct a configured LLMClient with ReplayCache and CostGuard."""
    if not replay_only and (
        max_api_usd <= 0
        or (cost_guard is not None and cost_guard.max_usd <= 0)
        or os.getenv("SIMULAFORK_FREE_ONLY", "1") != "0"
        or float(os.getenv("MAX_API_USD", "0")) <= 0
    ):
        raise CostCapExceededError(
            "External inference disabled. Use offline replay or in-process inference."
        )
    guard = cost_guard if cost_guard is not None else CostGuard(max_usd=max_api_usd)
    cache = ReplayCache(cache_dir)
    transport: TransportFn | None = None
    if not replay_only:
        resolved_key = api_key if api_key is not None else os.environ.get("LLM_API_KEY", "").strip()
        if not resolved_key:
            if provider == "anthropic":
                resolved_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
            elif provider in {"openai-compatible", "openai"}:
                resolved_key = os.environ.get("OPENAI_API_KEY", "").strip()
        in_rate, out_rate = resolve_model_pricing(provider, model)
        if provider == "anthropic" and resolved_key:
            transport = make_anthropic_transport(
                api_key=resolved_key,
                input_usd_per_mtok=in_rate,
                output_usd_per_mtok=out_rate,
            )
        elif provider in {"openai-compatible", "openai", "ollama", "vllm", "sglang"}:
            default_url = (
                "https://api.openai.com/v1" if provider == "openai" else "http://127.0.0.1:11434/v1"
            )
            target_url = base_url or os.environ.get("LLM_BASE_URL", default_url)
            if resolved_key or target_url.startswith("http://127.0.0.1"):
                transport = make_openai_compatible_transport(
                    base_url=target_url,
                    api_key=resolved_key,
                    model=model,
                    input_usd_per_mtok=in_rate,
                    output_usd_per_mtok=out_rate,
                )
    return LLMClient(
        cache=cache,
        cost_guard=guard,
        transport=transport,
        replay_only=replay_only,
    )
