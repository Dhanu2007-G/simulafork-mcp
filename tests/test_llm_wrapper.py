"""Unit tests for simulafork/llm record/replay cache, retries, and MAX_API_USD guard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from simulafork.llm.client import (
    CostCapExceededError,
    CostGuard,
    LLMClient,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMTransportError,
    ReplayCache,
    build_llm_client,
    make_openai_compatible_transport,
)


def test_cost_guard_stops_run_including_retries() -> None:
    """TESTING.md §4 & SECURITY.md §3: MAX_API_USD stops execution and counts retries."""
    guard = CostGuard(max_usd=0.01)
    guard.charge(0.004)
    guard.charge(0.004)
    assert guard.spent_usd == pytest.approx(0.008)
    with pytest.raises(CostCapExceededError):
        guard.charge(0.003)
    # Even a retry that fails after consuming billed tokens must be counted
    assert guard.spent_usd == pytest.approx(0.011)


def test_replay_reproduces_metrics_offline(tmp_path: Path) -> None:
    """TESTING.md §4: recorded LLM calls replay identically with zero network/transport calls."""
    cache = ReplayCache(tmp_path / "cache")
    transport_calls = 0

    def fake_transport(req: LLMRequest) -> LLMResponse:
        nonlocal transport_calls
        transport_calls += 1
        return LLMResponse(
            text=f"reply:{req.messages[-1].content}",
            input_tokens=100,
            output_tokens=50,
            cost_usd=0.0005,
        )

    guard = CostGuard(max_usd=1.0)
    client = LLMClient(
        cache=cache,
        cost_guard=guard,
        transport=fake_transport,
        max_retries=2,
        base_backoff_sec=0.0,
    )
    req = LLMRequest(
        provider="anthropic",
        model="claude-haiku-5-5",
        messages=(LLMMessage(role="user", content="list files"),),
        temperature=0.0,
        max_tokens=256,
        seed=1234,
    )

    first = client.complete(req)
    assert transport_calls == 1
    assert first.text == "reply:list files"
    assert first.from_cache is False

    # Second call via a strict replay-only client (no transport!) reproduces exact output
    replay_client = LLMClient(
        cache=cache,
        cost_guard=CostGuard(max_usd=0.0),
        transport=None,
        replay_only=True,
    )
    second = replay_client.complete(req)
    assert second.text == first.text
    assert second.input_tokens == first.input_tokens
    assert second.output_tokens == first.output_tokens
    assert second.from_cache is True
    assert transport_calls == 1


def test_retry_exhaustion_raises_and_counts_retry_spend(tmp_path: Path) -> None:
    """PROMPTS CP4: exhausted retries fail the trial (never counted as success) and bill cost."""
    attempts = 0

    def failing_transport(_req: LLMRequest) -> LLMResponse:
        nonlocal attempts
        attempts += 1
        raise LLMTransportError("simulated 429 rate limit", billed_cost_usd=0.002)

    guard = CostGuard(max_usd=1.0)
    client = LLMClient(
        cache=ReplayCache(tmp_path / "cache"),
        cost_guard=guard,
        transport=failing_transport,
        max_retries=3,
        base_backoff_sec=0.0,
    )
    req = LLMRequest(
        provider="anthropic",
        model="claude-haiku-5-5",
        messages=(LLMMessage(role="user", content="ping"),),
        seed=1,
    )
    with pytest.raises(LLMTransportError, match="429"):
        client.complete(req)
    assert attempts == 3
    assert guard.spent_usd == pytest.approx(0.006)


async def test_acomplete_and_openai_compatible_transport(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify async acomplete() and OpenAI-compatible HTTP transport offline."""

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "choices": [{"message": {"content": '{"ok":true}'}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 40},
            }

    captured: dict[str, Any] = {}

    def _fake_post(
        url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float
    ) -> Any:
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return _FakeResp()

    monkeypatch.setattr(httpx, "post", _fake_post)
    transport = make_openai_compatible_transport(
        base_url="http://127.0.0.1:11434/v1",
        api_key="test-local-key",
        input_usd_per_mtok=0.1,
        output_usd_per_mtok=0.5,
    )
    guard = CostGuard(max_usd=1.0)
    client = LLMClient(
        cache=ReplayCache(tmp_path / "oa_cache"), cost_guard=guard, transport=transport
    )
    req = LLMRequest(
        provider="openai-compatible",
        model="qwen2.5-7b-instruct",
        messages=(LLMMessage(role="user", content="hello"),),
    )
    resp = await client.acomplete(req)
    assert resp.text == '{"ok":true}'
    assert resp.input_tokens == 200
    assert resp.output_tokens == 40
    assert captured["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert guard.spent_usd > 0.0


def test_build_llm_client_provider_api_key_fallbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SIMULAFORK_FREE_ONLY", "0")
    monkeypatch.setenv("MAX_API_USD", "1")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key-01234567890123456789")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-012345678901234567890123456789")

    ant_cli = build_llm_client(
        provider="anthropic",
        model="claude-haiku-5-5",
        cache_dir=tmp_path / "c1",
        max_api_usd=1.0,
    )
    assert ant_cli._transport is not None

    oai_cli = build_llm_client(
        provider="openai",
        model="gpt-4o-mini",
        cache_dir=tmp_path / "c2",
        max_api_usd=1.0,
        base_url="https://api.openai.com/v1",
    )
    assert oai_cli._transport is not None
