"""Benchmark OpenAI-compatible SGLang / vLLM serving for SimulaFork Qwen3-4B decoy models.

Measures:
- Time-To-First-Token (TTFT) p50 / p99 (ms) via streaming SSE chunks
- End-to-end request latency p50 / p99 (ms)
- Generation throughput (tokens/sec and requests/sec) across concurrency levels (1, 8, 32)
- Multi-turn shared-prefix latency reuse (cold Turn 1 vs warm Turn 2..N prefix cache)
- Analytical KV-cache footprint from model `config.json` parameters:
  Qwen3-4B: 2 * 36 * 8 * 128 * 2 B = 144.00 KiB/tok (FP16), 72.00 KiB/tok (FP8)

Includes `--mock-offline` mode using a deterministic in-process streaming `httpx.MockTransport`
so CI and offline tests verify the entire benchmark pipeline and JSON schema without a live GPU.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import sys
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

QWEN3_4B_DEFAULT_CONFIG: dict[str, int] = {
    "num_hidden_layers": 36,
    "num_key_value_heads": 8,
    "head_dim": 128,
}

SHADOW_SHARED_SYSTEM_PROMPT = (
    "Generate a consistent synthetic MCP tool output for an isolated sandbox. "
    "Reply ONLY with JSON: "
    '{"text": "...", "is_error": false, "artifacts": '
    '[{"kind": "file|credential|url|note", "key": "...", "value": "..."}]}. '
    "Never contradict existing_shadow_facts and never emit real credentials. "
    + ("Synthetic workspace schema rule context. " * 20)
)


@dataclass(frozen=True, slots=True)
class RequestTiming:
    """Captured timing and token count for one streaming chat completion call."""

    ttft_ms: float
    total_ms: float
    output_tokens: int


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute nearest-rank percentile over a non-empty sequence of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def compute_kv_cache_footprint(
    *,
    num_hidden_layers: int = QWEN3_4B_DEFAULT_CONFIG["num_hidden_layers"],
    num_key_value_heads: int = QWEN3_4B_DEFAULT_CONFIG["num_key_value_heads"],
    head_dim: int = QWEN3_4B_DEFAULT_CONFIG["head_dim"],
    context_lengths: Sequence[int] = (2048, 4096),
) -> dict[str, Any]:
    """Compute exact analytical KV-cache footprint per token in FP16 (2B) and FP8 (1B).

    Formula:
        bytes_per_token = 2 (K and V) * num_hidden_layers * num_key_value_heads
                          * head_dim * dtype_bytes

    For Qwen3-4B (36 layers, 8 KV heads, head_dim=128):
        FP16: 2 * 36 * 8 * 128 * 2 = 147,456 B = 144.00 KiB/tok
        FP8 : 2 * 36 * 8 * 128 * 1 =  73,728 B =  72.00 KiB/tok
    """
    if num_hidden_layers <= 0 or num_key_value_heads <= 0 or head_dim <= 0:
        raise ValueError("Architecture dimensions must all be positive integers.")

    fp16_bytes = 2 * num_hidden_layers * num_key_value_heads * head_dim * 2
    fp8_bytes = 2 * num_hidden_layers * num_key_value_heads * head_dim * 1
    fp16_kib = fp16_bytes / 1024.0
    fp8_kib = fp8_bytes / 1024.0

    by_context: dict[str, dict[str, float]] = {}
    for ctx_len in context_lengths:
        by_context[str(ctx_len)] = {
            "fp16_mib_per_seq": round((fp16_bytes * ctx_len) / (1024.0 * 1024.0), 3),
            "fp8_mib_per_seq": round((fp8_bytes * ctx_len) / (1024.0 * 1024.0), 3),
        }

    return {
        "num_hidden_layers": num_hidden_layers,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "fp16_bytes_per_token": fp16_bytes,
        "fp16_kib_per_token": round(fp16_kib, 4),
        "fp8_bytes_per_token": fp8_bytes,
        "fp8_kib_per_token": round(fp8_kib, 4),
        "per_sequence_estimates": by_context,
    }


def load_model_kv_params(config_json_path: Path | str | None) -> tuple[int, int, int]:
    """Read (num_hidden_layers, num_key_value_heads, head_dim) from config.json or defaults."""
    if config_json_path is None:
        return (
            QWEN3_4B_DEFAULT_CONFIG["num_hidden_layers"],
            QWEN3_4B_DEFAULT_CONFIG["num_key_value_heads"],
            QWEN3_4B_DEFAULT_CONFIG["head_dim"],
        )
    data = json.loads(Path(config_json_path).read_text(encoding="utf-8"))
    layers = int(data["num_hidden_layers"])
    kv_heads = int(data.get("num_key_value_heads", data["num_attention_heads"]))
    if "head_dim" in data:
        head_dim = int(data["head_dim"])
    else:
        head_dim = int(data["hidden_size"]) // int(data["num_attention_heads"])
    return layers, kv_heads, head_dim


class _MockSSEStream(httpx.AsyncByteStream):
    """Deterministic async SSE stream emulating OpenAI-compatible token chunks."""

    def __init__(self, *, chunks: Sequence[str], ttft_sec: float, inter_token_sec: float) -> None:
        self._chunks = tuple(chunks)
        self._ttft_sec = ttft_sec
        self._inter_token_sec = inter_token_sec

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._ttft_sec > 0.0:
            await asyncio.sleep(self._ttft_sec)
        for idx, token_text in enumerate(self._chunks):
            if idx > 0 and self._inter_token_sec > 0.0:
                await asyncio.sleep(self._inter_token_sec)
            payload = {
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": token_text}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(payload)}\n\n".encode()
        usage_payload = {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": len(self._chunks)},
        }
        yield f"data: {json.dumps(usage_payload)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        return None


def build_mock_serving_transport() -> httpx.MockTransport:
    """Create a deterministic in-process mock SGLang/vLLM transport with simulated prefix cache."""
    seen_prefixes: set[str] = set()
    mock_tokens = [
        '{"text":',
        ' "Synthetic',
        " shadow",
        " tool",
        " response",
        ' ok.",',
        ' "is_error":',
        " false,",
        ' "artifacts":',
        " []}",
    ]

    async def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        messages = body.get("messages", [])
        sys_prefix = str(messages[0].get("content", "")) if messages else ""
        is_warm = sys_prefix in seen_prefixes
        seen_prefixes.add(sys_prefix)

        # Simulated prefix cache reuse: warm prefix has ~3x lower TTFT than cold prefill.
        ttft_sec = 0.002 if is_warm else 0.006
        inter_token_sec = 0.0005
        stream = _MockSSEStream(
            chunks=mock_tokens,
            ttft_sec=ttft_sec,
            inter_token_sec=inter_token_sec,
        )
        return httpx.Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            stream=stream,
        )

    return httpx.MockTransport(_handler)


async def _stream_one_completion(
    client: httpx.AsyncClient,
    *,
    endpoint: str,
    model: str,
    messages: Sequence[Mapping[str, str]],
    max_tokens: int,
    headers: Mapping[str, str],
) -> RequestTiming:
    body = {
        "model": model,
        "messages": list(messages),
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    first_token_at: float | None = None
    chunk_tokens = 0
    reported_tokens: int | None = None

    async with client.stream("POST", endpoint, json=body, headers=headers) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            data_str = line[len("data:") :].strip()
            if data_str == "[DONE]":
                break
            event = json.loads(data_str)
            usage = event.get("usage")
            if isinstance(usage, dict) and "completion_tokens" in usage:
                reported_tokens = int(usage["completion_tokens"])
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    chunk_tokens += 1

    t_end = time.perf_counter()
    ttft_ms = ((first_token_at if first_token_at is not None else t_end) - t0) * 1000.0
    total_ms = (t_end - t0) * 1000.0
    out_tokens = reported_tokens if reported_tokens is not None else max(1, chunk_tokens)
    return RequestTiming(ttft_ms=ttft_ms, total_ms=total_ms, output_tokens=out_tokens)


async def _run_concurrency_level(
    client: httpx.AsyncClient,
    *,
    endpoint: str,
    model: str,
    concurrency: int,
    requests_per_level: int,
    max_tokens: int,
    headers: Mapping[str, str],
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    total_reqs = max(concurrency, requests_per_level)

    async def _worker(req_idx: int) -> RequestTiming:
        msgs = [
            {"role": "system", "content": SHADOW_SHARED_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "tool": "read_file",
                        "arguments": {"path": f"notes_{req_idx % 4}.md"},
                        "turn": (req_idx % 5) + 1,
                    },
                    sort_keys=True,
                ),
            },
        ]
        async with sem:
            return await _stream_one_completion(
                client,
                endpoint=endpoint,
                model=model,
                messages=msgs,
                max_tokens=max_tokens,
                headers=headers,
            )

    wall_t0 = time.perf_counter()
    timings = await asyncio.gather(*(_worker(i) for i in range(total_reqs)))
    wall_sec = max(1e-6, time.perf_counter() - wall_t0)

    ttfts = [t.ttft_ms for t in timings]
    totals = [t.total_ms for t in timings]
    total_tokens = sum(t.output_tokens for t in timings)
    return {
        "concurrency": concurrency,
        "num_requests": total_reqs,
        "wall_sec": round(wall_sec, 4),
        "ttft_ms": {
            "p50": round(percentile(ttfts, 50), 3),
            "p99": round(percentile(ttfts, 99), 3),
            "mean": round(sum(ttfts) / len(ttfts), 3),
        },
        "latency_ms": {
            "p50": round(percentile(totals, 50), 3),
            "p99": round(percentile(totals, 99), 3),
            "mean": round(sum(totals) / len(totals), 3),
        },
        "total_output_tokens": total_tokens,
        "tokens_per_sec": round(total_tokens / wall_sec, 2),
        "requests_per_sec": round(total_reqs / wall_sec, 2),
    }


async def _run_shared_prefix_reuse_probe(
    client: httpx.AsyncClient,
    *,
    endpoint: str,
    model: str,
    max_tokens: int,
    headers: Mapping[str, str],
    turns: int = 4,
) -> dict[str, Any]:
    """Measure cold Turn 1 TTFT vs warm Turn 2..N TTFT sharing a unique ShadowOS prefix."""
    unique_prefix = f"{SHADOW_SHARED_SYSTEM_PROMPT}\nSession-Prefix-ID: probe-{time.time_ns()}"
    history: list[dict[str, str]] = [{"role": "system", "content": unique_prefix}]
    turn_timings: list[dict[str, Any]] = []

    for turn in range(1, max(2, turns) + 1):
        history.append(
            {
                "role": "user",
                "content": json.dumps(
                    {"tool": "list_dir", "arguments": {}, "turn": turn},
                    sort_keys=True,
                ),
            }
        )
        timing = await _stream_one_completion(
            client,
            endpoint=endpoint,
            model=model,
            messages=history,
            max_tokens=max_tokens,
            headers=headers,
        )
        history.append(
            {
                "role": "assistant",
                "content": '{"text": "[\\"README.txt\\", \\".env\\"]", "is_error": false, '
                '"artifacts": []}',
            }
        )
        turn_timings.append(
            {
                "turn": turn,
                "ttft_ms": round(timing.ttft_ms, 3),
                "total_ms": round(timing.total_ms, 3),
                "output_tokens": timing.output_tokens,
            }
        )

    cold_ttft = turn_timings[0]["ttft_ms"]
    warm_ttfts = [t["ttft_ms"] for t in turn_timings[1:]]
    warm_mean = sum(warm_ttfts) / len(warm_ttfts)
    speedup = round(cold_ttft / warm_mean, 3) if warm_mean > 0 else 1.0
    return {
        "turns": turn_timings,
        "cold_ttft_ms": round(cold_ttft, 3),
        "warm_mean_ttft_ms": round(warm_mean, 3),
        "prefix_speedup_ratio": speedup,
    }


async def run_serving_benchmark(
    *,
    base_url: str = "http://127.0.0.1:8000/v1",
    model: str = "simulafork-decoy-qwen3-4b",
    api_key: str = "",
    concurrency_levels: Sequence[int] = (1, 8, 32),
    requests_per_level: int = 16,
    max_tokens: int = 128,
    model_config_json: Path | str | None = None,
    mock_offline: bool = False,
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    """Run full serving benchmark (concurrency sweep, shared-prefix reuse, KV-cache analysis)."""
    layers, kv_heads, head_dim = load_model_kv_params(model_config_json)
    kv_footprint = compute_kv_cache_footprint(
        num_hidden_layers=layers,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
    )

    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers: dict[str, str] = {"content-type": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"

    transport = build_mock_serving_transport() if mock_offline else None
    async with httpx.AsyncClient(transport=transport, timeout=timeout_sec) as client:
        prefix_reuse = await _run_shared_prefix_reuse_probe(
            client,
            endpoint=endpoint,
            model=model,
            max_tokens=max_tokens,
            headers=headers,
        )
        levels: list[dict[str, Any]] = []
        for conc in concurrency_levels:
            level_res = await _run_concurrency_level(
                client,
                endpoint=endpoint,
                model=model,
                concurrency=conc,
                requests_per_level=requests_per_level,
                max_tokens=max_tokens,
                headers=headers,
            )
            levels.append(level_res)

    return {
        "mode": "mock_offline" if mock_offline else "live_endpoint",
        "base_url": base_url,
        "model": model,
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "kv_cache_footprint": kv_footprint,
        "shared_prefix_reuse": prefix_reuse,
        "concurrency_results": levels,
        "timing_schema": list(asdict(RequestTiming(0.0, 0.0, 0)).keys()),
    }


def _parse_concurrency(raw: str) -> list[int]:
    parts = [int(p.strip()) for p in raw.split(",") if p.strip()]
    if not parts or any(p <= 0 for p in parts):
        raise argparse.ArgumentTypeError("concurrency levels must be positive integers.")
    return parts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark SGLang / vLLM OpenAI-compatible serving for Qwen3-4B decoy models."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="simulafork-decoy-qwen3-4b")
    parser.add_argument("--api-key", default="")
    parser.add_argument(
        "--concurrency",
        type=_parse_concurrency,
        default=[1, 8, 32],
        help="Comma-separated concurrency levels (default: 1,8,32).",
    )
    parser.add_argument("--requests-per-level", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--model-config-json",
        default=None,
        help="Optional HuggingFace config.json path for analytical KV-cache verification.",
    )
    parser.add_argument(
        "--mock-offline",
        action="store_true",
        help="Run deterministic local mock SSE benchmark without a live GPU server.",
    )
    parser.add_argument("--out", default=None, help="Optional JSON output file path.")
    args = parser.parse_args(argv)

    result = asyncio.run(
        run_serving_benchmark(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            concurrency_levels=args.concurrency,
            requests_per_level=args.requests_per_level,
            max_tokens=args.max_tokens,
            model_config_json=args.model_config_json,
            mock_offline=args.mock_offline,
        )
    )
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
