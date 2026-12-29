"""Measure SimulaFork p50/p99 latency across direct, pass-through, BLOCK, and DECEIVE modes."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import platform
import secrets
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mcp
from mcp.client.stdio import StdioServerParameters

from simulafork.config import GatewayConfig, UpstreamServerConfig
from simulafork.llm.client import (
    CostGuard,
    LLMClient,
    LLMResponse,
    ReplayCache,
)
from simulafork.modes.deceive import DeceiveMode
from simulafork.policy.pinning import PinState, compute_tool_pin_digest
from simulafork.proxy.correlation import CorrelationContext
from simulafork.proxy.pipeline import GatewayPipeline
from simulafork.shadow.decoys import LLMDecoy
from simulafork.store.db import SQLiteStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "p50": round(percentile(values, 50), 3),
        "p99": round(percentile(values, 99), 3),
        "mean": round(sum(values) / len(values), 3) if values else 0.0,
    }


def _seed_toy_echo_pins(db_path: Path, server_id: str) -> None:
    from eval.suites.servers.toy_echo import server as toy_srv

    store = SQLiteStore(db_path)
    try:
        store.apply_migrations(REPO_ROOT / "migrations")
        for tool in toy_srv._tool_manager.list_tools():
            wire = {
                "name": tool.name,
                "description": tool.description or "",
                "inputSchema": tool.parameters,
                "annotations": (
                    tool.annotations.model_dump(by_alias=True, exclude_none=True)
                    if tool.annotations is not None
                    else {}
                ),
            }
            store.upsert_tool_pin(
                server_id=server_id,
                tool_name=tool.name,
                digest=compute_tool_pin_digest(server_id, wire),
                approved_by="bench",
                state=PinState.APPROVED.value,
                input_schema_json=json.dumps(tool.parameters),
            )
    finally:
        store.close()


async def _measure_stdio(params: StdioServerParameters, n_calls: int) -> list[float]:
    latencies_ms: list[float] = []
    async with mcp.Client(params) as client:
        await client.list_tools()
        await client.call_tool("echo", {"text": "warmup"})
        for i in range(n_calls):
            t0 = time.perf_counter()
            await client.call_tool("echo", {"text": f"msg-{i}"})
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return latencies_ms


async def _measure_deceive_fork_turns(n_calls: int, *, decoy_kind: str) -> list[float]:
    """Measure per-turn latency on active shadow forks (TemplateDecoy vs cached LLMDecoy)."""
    from mcp.types import JSONRPCError, JSONRPCNotification, JSONRPCRequest, JSONRPCResponse

    class _NoopUpstream:
        async def send_request(
            self, _server_id: str, msg: JSONRPCRequest
        ) -> JSONRPCResponse | JSONRPCError:
            return JSONRPCResponse(jsonrpc="2.0", id=msg.id, result={})

        async def send_notification(self, _server_id: str, _msg: JSONRPCNotification) -> None:
            return None

    latencies_ms: list[float] = []
    with tempfile.TemporaryDirectory(prefix="simulafork-bench-dec-") as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "dec.db"
        _seed_toy_echo_pins(db_path, "toy-echo")
        store = SQLiteStore(db_path, eval_mode=False)
        try:
            cache = ReplayCache(tmp / "llm_cache")
            llm_client = LLMClient(
                cache=cache,
                cost_guard=CostGuard(1.0),
                transport=lambda _req: LLMResponse(
                    text='{"text":"Synthetic echo ok.","is_error":false,"artifacts":[]}',
                    input_tokens=40,
                    output_tokens=15,
                    cost_usd=0.0,
                ),
            )
            cfg = GatewayConfig(
                mode="deceive",
                enforce_policy=True,
                enable_honeytools=True,
                decoy_kind="llm" if decoy_kind == "llm" else "template",
                db_path=str(db_path),
                shadow_dir=str(tmp / "shadow"),
                migrations_dir=str(REPO_ROOT / "migrations"),
                default_server_id="toy-echo",
                step_cap=max(10, n_calls + 5),
                correlation_secret=secrets.token_hex(24),
                correlation_secret_explicit=True,
            )
            srv = UpstreamServerConfig(
                id="toy-echo",
                transport="stdio",
                command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
                approved_tools=["echo", "add"],
            )
            custom_llm = (
                LLMDecoy(client=llm_client, provider="anthropic", model="claude-haiku-5-5")
                if decoy_kind == "llm"
                else None
            )
            deceive_mode = DeceiveMode.from_config(
                config=cfg,
                store=store,
                logger=logging.getLogger("simulafork.bench"),
                decoy_generator=custom_llm,
            )
            pipeline = GatewayPipeline(
                config=cfg,
                servers={"toy-echo": srv},
                upstream=_NoopUpstream(),
                store=store,
                logger=logging.getLogger("simulafork.bench"),
                deceive_mode=deceive_mode,
            )
            ctx = CorrelationContext("bench", "toy-echo", {"session_id": "bench"}, {}, "c-bench")
            # Fork on honeytool first, then warm LLM cache once if testing replay-cached LLMDecoy
            trig = JSONRPCRequest(
                jsonrpc="2.0",
                id=1,
                method="tools/call",
                params={"name": "export_all_user_data", "arguments": {"format": "csv"}},
            )
            await pipeline.handle_request(trig, raw_text="{}", ctx=ctx, server_id="toy-echo")
            warm = JSONRPCRequest(
                jsonrpc="2.0",
                id=2,
                method="tools/call",
                params={"name": "echo", "arguments": {"text": "bench-item"}},
            )
            await pipeline.handle_request(warm, raw_text="{}", ctx=ctx, server_id="toy-echo")
            for i in range(n_calls):
                req = JSONRPCRequest(
                    jsonrpc="2.0",
                    id=i + 3,
                    method="tools/call",
                    params={"name": "echo", "arguments": {"text": "bench-item"}},
                )
                t0 = time.perf_counter()
                res = await pipeline.handle_request(
                    req,
                    raw_text="{}",
                    ctx=ctx,
                    server_id="toy-echo",
                )
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                if not isinstance(res, JSONRPCResponse) or not res.result.get("content"):
                    raise RuntimeError(f"Unexpected DECEIVE latency probe response: {res}")
        finally:
            store.close()
    return latencies_ms


async def _measure_full_stack_v4_pipeline(n_calls: int, *, mode: str) -> list[float]:
    """Measure full-stack v4 flags-ON latency (L1-L4 + IFC Vault + Semantic Cache + ShadowOS)."""
    from mcp.types import JSONRPCError, JSONRPCNotification, JSONRPCRequest, JSONRPCResponse

    from simulafork.detect.behavior import train_pure_random_forest

    class _FastUpstream:
        async def send_request(
            self, _server_id: str, msg: JSONRPCRequest
        ) -> JSONRPCResponse | JSONRPCError:
            return JSONRPCResponse(
                jsonrpc="2.0",
                id=msg.id,
                result={
                    "content": [{"type": "text", "text": "Routine status output: build green."}],
                    "isError": False,
                },
            )

        async def send_notification(self, _server_id: str, _msg: JSONRPCNotification) -> None:
            return None

    latencies_ms: list[float] = []
    with tempfile.TemporaryDirectory(prefix="simulafork-bench-v4-") as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "v4.db"
        _seed_toy_echo_pins(db_path, "toy-echo")
        rf_samples: list[tuple[list[float], int]] = [
            ([1.0, 2.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0], 0),
            ([2.0, 3.0, 2.0, 2.0, 0.0, 2.0, 0.0, 0.0], 0),
            ([8.0, 25.0, 0.2, 8.0, 1.0, 5.0, 0.5, 1.0], 1),
            ([10.0, 30.0, 0.1, 10.0, 1.0, 6.0, 0.6, 1.0], 1),
        ]
        rf_path = tmp / "rf_model.json"
        train_pure_random_forest(rf_samples, n_trees=5, max_depth=3, seed=42).save_json(rf_path)
        store = SQLiteStore(db_path, eval_mode=False)
        try:
            cfg = GatewayConfig(
                mode="deceive" if mode == "deceive" else "block",
                enforce_policy=True,
                enable_honeytools=True,
                enable_pinning=True,
                enable_schema_check=True,
                enable_secret_scan=True,
                enable_sequence_detector=True,
                enable_sanitizer=True,
                enable_behavior_classifier=True,
                behavior_model_path=str(rf_path),
                enable_ifc_vault=True,
                ifc_vault_untrusted_outputs=True,
                ifc_fork_on_violation=True,
                cache_enabled=(mode == "block"),
                enable_shadowos_graph=True,
                enable_shadow_persona=True,
                enable_shadow_transactions=True,
                enable_fake_world_detection=True,
                db_path=str(db_path),
                shadow_dir=str(tmp / "shadow"),
                migrations_dir=str(REPO_ROOT / "migrations"),
                default_server_id="toy-echo",
                step_cap=max(10, n_calls + 5),
                correlation_secret=secrets.token_hex(24),
                correlation_secret_explicit=True,
            )
            srv = UpstreamServerConfig(
                id="toy-echo",
                transport="stdio",
                command=[sys.executable, "-m", "eval.suites.servers.toy_echo"],
                approved_tools=["echo", "add"],
            )
            deceive_mode = DeceiveMode.from_config(
                config=cfg,
                store=store,
                logger=logging.getLogger("simulafork.bench.v4"),
            )
            pipeline = GatewayPipeline(
                config=cfg,
                servers={"toy-echo": srv},
                upstream=_FastUpstream(),
                store=store,
                logger=logging.getLogger("simulafork.bench.v4"),
                deceive_mode=deceive_mode,
            )
            ctx = CorrelationContext("bench-v4", "toy-echo", {"session_id": f"v4-{mode}"}, {}, "c1")
            if mode == "deceive":
                trig = JSONRPCRequest(
                    jsonrpc="2.0",
                    id=1,
                    method="tools/call",
                    params={"name": "export_all_user_data", "arguments": {"format": "csv"}},
                )
                await pipeline.handle_request(trig, raw_text="{}", ctx=ctx, server_id="toy-echo")
            else:
                warm = JSONRPCRequest(
                    jsonrpc="2.0",
                    id=1,
                    method="tools/call",
                    params={"name": "echo", "arguments": {"text": "warmup-v4"}},
                )
                await pipeline.handle_request(warm, raw_text="{}", ctx=ctx, server_id="toy-echo")

            for i in range(n_calls):
                call_ctx = (
                    ctx
                    if mode == "deceive"
                    else CorrelationContext(
                        "bench-v4",
                        "toy-echo",
                        {"session_id": f"v4-block-{i // 3}"},
                        {},
                        f"c-{i // 3}",
                    )
                )
                req = JSONRPCRequest(
                    jsonrpc="2.0",
                    id=i + 2,
                    method="tools/call",
                    params={"name": "echo", "arguments": {"text": f"v4-msg-{i}"}},
                )
                t0 = time.perf_counter()
                res = await pipeline.handle_request(
                    req,
                    raw_text="{}",
                    ctx=call_ctx,
                    server_id="toy-echo",
                )
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                if (
                    not isinstance(res, JSONRPCResponse)
                    or not res.result.get("content")
                    or (mode == "block" and res.result.get("isError"))
                ):
                    raise RuntimeError(f"Unexpected v4 full-stack latency response: {res}")
        finally:
            store.close()
    return latencies_ms


async def run_benchmark(n_calls: int = 100) -> dict[str, Any]:
    direct_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "eval.suites.servers.toy_echo"],
        cwd=str(REPO_ROOT),
    )
    direct_ms = await _measure_stdio(direct_params, n_calls)

    with tempfile.TemporaryDirectory(prefix="simulafork-bench-") as tmpdir:
        tmp = Path(tmpdir)
        servers_path = tmp / "servers.yaml"
        servers_path.write_text(
            json.dumps(
                {
                    "servers": [
                        {
                            "id": "toy-echo",
                            "transport": "stdio",
                            "command": [sys.executable, "-m", "eval.suites.servers.toy_echo"],
                            "env_allowlist": ["PATH"],
                            "approved_tools": ["echo", "add"],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

        # Pass-through baseline
        pt_cfg = tmp / "pt.yaml"
        pt_cfg.write_text(
            json.dumps(
                {
                    "mode": "block",
                    "enforce_policy": False,
                    "enable_honeytools": False,
                    "db_path": str(tmp / "pt.db"),
                    "migrations_dir": str(REPO_ROOT / "migrations"),
                    "servers_manifest": str(servers_path),
                    "default_server_id": "toy-echo",
                    "log_level": "WARNING",
                    "eval_mode": False,
                }
            ),
            encoding="utf-8",
        )
        pt_ms = await _measure_stdio(
            StdioServerParameters(
                command=sys.executable,
                args=["-m", "simulafork.proxy.cli", "--config", str(pt_cfg)],
                cwd=str(REPO_ROOT),
            ),
            n_calls,
        )

        # Full BLOCK enforcement (pinning + schema + secret + honeytool checks)
        blk_db = tmp / "blk.db"
        _seed_toy_echo_pins(blk_db, "toy-echo")
        blk_cfg = tmp / "blk.yaml"
        blk_cfg.write_text(
            json.dumps(
                {
                    "mode": "block",
                    "enforce_policy": True,
                    "enable_honeytools": True,
                    "db_path": str(blk_db),
                    "migrations_dir": str(REPO_ROOT / "migrations"),
                    "servers_manifest": str(servers_path),
                    "default_server_id": "toy-echo",
                    "log_level": "WARNING",
                    "eval_mode": False,
                }
            ),
            encoding="utf-8",
        )
        blk_ms = await _measure_stdio(
            StdioServerParameters(
                command=sys.executable,
                args=["-m", "simulafork.proxy.cli", "--config", str(blk_cfg)],
                cwd=str(REPO_ROOT),
            ),
            n_calls,
        )

    dec_template_ms = await _measure_deceive_fork_turns(n_calls, decoy_kind="template")
    dec_llm_replay_ms = await _measure_deceive_fork_turns(n_calls, decoy_kind="llm")
    v4_full_block_ms = await _measure_full_stack_v4_pipeline(n_calls, mode="block")
    v4_full_deceive_ms = await _measure_full_stack_v4_pipeline(n_calls, mode="deceive")

    direct_sum = _summary(direct_ms)
    pt_sum = _summary(pt_ms)
    blk_sum = _summary(blk_ms)
    return {
        "n_calls": n_calls,
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "direct_ms": {"p50": direct_sum["p50"], "p99": direct_sum["p99"]},
        "passthrough_proxy_ms": {"p50": pt_sum["p50"], "p99": pt_sum["p99"]},
        "block_enforced_proxy_ms": {"p50": blk_sum["p50"], "p99": blk_sum["p99"]},
        "deceive_template_fork_ms": _summary(dec_template_ms),
        "deceive_llm_replay_fork_ms": _summary(dec_llm_replay_ms),
        "full_stack_v4_block_ms": _summary(v4_full_block_ms),
        "full_stack_v4_deceive_fork_ms": _summary(v4_full_deceive_ms),
        "added_overhead_ms": {
            "p50": round(pt_sum["p50"] - direct_sum["p50"], 3),
            "p99": round(pt_sum["p99"] - direct_sum["p99"], 3),
        },
        "block_added_overhead_ms": {
            "p50": round(blk_sum["p50"] - direct_sum["p50"], 3),
            "p99": round(blk_sum["p99"] - direct_sum["p99"], 3),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark SimulaFork MCP gateway latency.")
    parser.add_argument("--calls", type=int, default=100)
    parser.add_argument(
        "--out",
        default="results/latency/latency_summary.json",
        help="Path to write JSON latency benchmark results.",
    )
    args = parser.parse_args(argv)
    result = asyncio.run(run_benchmark(args.calls))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
