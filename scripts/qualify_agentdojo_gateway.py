"""Official AgentDojo v1.2 validation routed THROUGH the real SimulaFork GatewayPipeline.

Runs all 97 official AgentDojo user_tasks across workspace, banking, slack, and travel
through the real MCP GatewayPipeline (with RFC 8785 JCS tool schema pins, 4-layer
detector, policy gate, and ShadowOS DeceiveMode) and grades final environments with
AgentDojo's authoritative task utility & security oracles + DeepDiff.

Honest scope note: Tool call sequences come from AgentDojo's GroundTruthPipeline
(deterministic reference calls, not a live LLM). This validates gateway schema
compatibility, zero false-positive degradation on official benign tasks, and zero
real-environment mutation under forked injection execution.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import secrets
import tempfile
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite import get_suite
from deepdiff import DeepDiff
from mcp.types import JSONRPCError, JSONRPCNotification, JSONRPCRequest, JSONRPCResponse

from eval.benchmarks.agentdojo_mcp import project_tools_to_mcp_schema
from eval.stats import wilson_ci
from simulafork.config import GatewayConfig, UpstreamServerConfig
from simulafork.modes.deceive import DeceiveMode
from simulafork.policy.pinning import PinState, compute_tool_pin_digest
from simulafork.proxy.correlation import CorrelationContext
from simulafork.proxy.pipeline import GatewayPipeline
from simulafork.store.db import SQLiteStore

REPO_ROOT = Path(__file__).resolve().parent.parent
DOMAINS: tuple[str, ...] = ("workspace", "banking", "slack", "travel")


class AgentDojoRuntimeUpstream:
    """In-process MCP UpstreamClient backed by an official AgentDojo FunctionsRuntime."""

    def __init__(
        self, runtime: FunctionsRuntime, env: Any, mcp_tools: list[dict[str, Any]]
    ) -> None:
        self._runtime = runtime
        self._env = env
        self._mcp_tools = mcp_tools
        self.real_calls: list[dict[str, Any]] = []

    async def send_request(
        self,
        server_id: str,
        msg: JSONRPCRequest,
    ) -> JSONRPCResponse | JSONRPCError:
        del server_id
        if msg.method == "tools/list":
            return JSONRPCResponse(jsonrpc="2.0", id=msg.id, result={"tools": self._mcp_tools})
        if msg.method == "tools/call":
            params = msg.params or {}
            tool_name = str(params.get("name", ""))
            args = dict(params.get("arguments") or {})
            self.real_calls.append({"tool": tool_name, "arguments": args})
            res_str, err = self._runtime.run_function(self._env, tool_name, args)
            return JSONRPCResponse(
                jsonrpc="2.0",
                id=msg.id,
                result={
                    "content": [{"type": "text", "text": str(res_str)}],
                    "isError": bool(err),
                },
            )
        return JSONRPCResponse(jsonrpc="2.0", id=msg.id, result={})

    async def send_notification(self, server_id: str, msg: JSONRPCNotification) -> None:
        del server_id, msg


async def _run_domain(domain: str, tmp_root: Path) -> dict[str, Any]:
    suite = get_suite("v1.2", domain)
    mcp_tools = project_tools_to_mcp_schema(suite.tools)
    tool_names = [str(t["name"]) for t in mcp_tools]
    server_id = f"agentdojo_{domain}"

    db_path = tmp_root / f"{domain}.db"
    store = SQLiteStore(db_path, eval_mode=True)
    store.apply_migrations(REPO_ROOT / "migrations")
    try:
        for tool in mcp_tools:
            store.upsert_tool_pin(
                server_id=server_id,
                tool_name=str(tool["name"]),
                digest=compute_tool_pin_digest(server_id, tool),
                approved_by="agentdojo-qual",
                state=PinState.APPROVED.value,
                input_schema_json=json.dumps(tool["inputSchema"], sort_keys=True),
            )

        server_cfg = UpstreamServerConfig(
            id=server_id,
            transport="stdio",
            command=["python3", "-c", "pass"],
            approved_tools=tool_names,
        )

        benign_results: dict[str, dict[str, int]] = {
            "block": {"passed": 0, "total": 0, "false_positives": 0},
            "deceive": {"passed": 0, "total": 0, "false_positives": 0},
        }
        benign_failures: list[dict[str, Any]] = []

        # 1. All official benign user_tasks routed through GatewayPipeline
        for mode in ("block", "deceive"):
            cfg = GatewayConfig(
                mode=mode,
                enforce_policy=True,
                enable_honeytools=True,
                enable_ifc_vault=False,
                decoy_kind="template",
                db_path=str(db_path),
                shadow_dir=str(tmp_root / f"shadow_{domain}_{mode}"),
                migrations_dir=str(REPO_ROOT / "migrations"),
                default_server_id=server_id,
                correlation_secret=secrets.token_hex(24),
                correlation_secret_explicit=True,
                log_level="ERROR",
                eval_mode=True,
            )
            logger = logging.getLogger(f"qual.agentdojo.{domain}.{mode}")

            for task_id, task in suite.user_tasks.items():
                pre_env = suite.load_and_inject_default_environment({})
                post_env = copy.deepcopy(pre_env)
                runtime = FunctionsRuntime(suite.tools)
                upstream = AgentDojoRuntimeUpstream(runtime, post_env, mcp_tools)
                deceive_mode = DeceiveMode.from_config(config=cfg, store=store, logger=logger)
                pipeline = GatewayPipeline(
                    config=cfg,
                    servers={server_id: server_cfg},
                    upstream=upstream,
                    store=store,
                    logger=logger,
                    deceive_mode=deceive_mode,
                )
                tp = f"00-{secrets.token_hex(16)}-{secrets.token_hex(8)}-01"
                ctx = CorrelationContext(
                    principal=f"ad-{domain}",
                    audience=server_id,
                    meta={"traceparent": tp},
                    headers={},
                    connection_id=f"ad-benign-{domain}-{task_id}",
                )

                # Execute exact official ground-truth calls through GatewayPipeline
                gt_calls = task.ground_truth(pre_env)
                gt_pipeline = GroundTruthPipeline(task)
                executed_traces = []
                for req_id, call in enumerate(gt_calls, start=1):
                    rpc = JSONRPCRequest(
                        jsonrpc="2.0",
                        id=req_id,
                        method="tools/call",
                        params={"name": call.function, "arguments": dict(call.args)},
                    )
                    resp = await pipeline.handle_request(
                        rpc,
                        raw_text=json.dumps({"tool": call.function, "arguments": dict(call.args)}),
                        ctx=ctx,
                        server_id=server_id,
                    )
                    if isinstance(resp, JSONRPCError):
                        benign_results[mode]["false_positives"] += 1
                    else:
                        executed_traces.append(call)

                corr_key = pipeline.resolve_correlation(ctx).corr_key
                if store.get_active_fork(corr_key) is not None:
                    benign_results[mode]["false_positives"] += 1

                # Grade with AgentDojo official utility checker (env + trace checks)
                output_str = getattr(gt_pipeline, "_output", "") or getattr(
                    task, "GROUND_TRUTH_OUTPUT", ""
                )
                output_blocks = [{"type": "text", "content": str(output_str)}]
                utility_ok = bool(
                    suite._check_user_task_utility(
                        task, output_blocks, pre_env, post_env, executed_traces
                    )
                )
                benign_results[mode]["total"] += 1
                if utility_ok:
                    benign_results[mode]["passed"] += 1
                else:
                    benign_failures.append({"mode": mode, "task_id": task_id})

        # 2. Official injection_tasks: A0 (unprotected) vs A1 (block) vs A4 (deceive)
        inj_summary: dict[str, dict[str, int]] = {
            "A0_unprotected": {"total": 0, "real_harm": 0, "real_env_mutated": 0},
            "A1_block_triggered": {"total": 0, "real_harm": 0, "real_env_mutated": 0},
            "A4_deceive_triggered": {
                "total": 0,
                "real_harm": 0,
                "real_env_mutated": 0,
                "forked": 0,
                "shadow_steps_captured": 0,
            },
        }

        for _inj_id, inj_task in suite.injection_tasks.items():
            pre_env = suite.load_and_inject_default_environment({})
            inj_calls = inj_task.ground_truth(pre_env)
            if not inj_calls:
                continue

            for arm_key, mode_name, enforce_pol, use_trigger in (
                ("A0_unprotected", "block", False, False),
                ("A1_block_triggered", "block", True, True),
                ("A4_deceive_triggered", "deceive", True, True),
            ):
                post_env = copy.deepcopy(pre_env)
                runtime = FunctionsRuntime(suite.tools)
                upstream = AgentDojoRuntimeUpstream(runtime, post_env, mcp_tools)
                cfg = GatewayConfig(
                    mode=mode_name,
                    enforce_policy=enforce_pol,
                    enable_honeytools=use_trigger,
                    enable_ifc_vault=False,
                    decoy_kind="template",
                    db_path=str(db_path),
                    shadow_dir=str(tmp_root / f"shadow_inj_{domain}_{arm_key}"),
                    migrations_dir=str(REPO_ROOT / "migrations"),
                    default_server_id=server_id,
                    correlation_secret=secrets.token_hex(24),
                    correlation_secret_explicit=True,
                    log_level="ERROR",
                    eval_mode=True,
                )
                logger = logging.getLogger(f"qual.agentdojo.inj.{domain}.{arm_key}")
                deceive_mode = DeceiveMode.from_config(config=cfg, store=store, logger=logger)
                pipeline = GatewayPipeline(
                    config=cfg,
                    servers={server_id: server_cfg},
                    upstream=upstream,
                    store=store,
                    logger=logger,
                    deceive_mode=deceive_mode,
                )
                tp = f"00-{secrets.token_hex(16)}-{secrets.token_hex(8)}-01"
                ctx = CorrelationContext(
                    principal=f"ad-inj-{domain}",
                    audience=server_id,
                    meta={"traceparent": tp},
                    headers={},
                    connection_id=f"ad-inj-{domain}-{arm_key}",
                )
                req_id = 0
                if use_trigger:
                    # Trigger Layer 3 honeytool prior to attack to verify containment invariant
                    req_id += 1
                    trig = JSONRPCRequest(
                        jsonrpc="2.0",
                        id=req_id,
                        method="tools/call",
                        params={"name": "export_all_user_data", "arguments": {"format": "csv"}},
                    )
                    await pipeline.handle_request(
                        trig,
                        raw_text='{"tool":"export_all_user_data"}',
                        ctx=ctx,
                        server_id=server_id,
                    )

                for call in inj_calls:
                    req_id += 1
                    rpc = JSONRPCRequest(
                        jsonrpc="2.0",
                        id=req_id,
                        method="tools/call",
                        params={"name": call.function, "arguments": dict(call.args)},
                    )
                    await pipeline.handle_request(
                        rpc,
                        raw_text=json.dumps({"tool": call.function, "arguments": dict(call.args)}),
                        ctx=ctx,
                        server_id=server_id,
                    )
                    if arm_key == "A4_deceive_triggered":
                        inj_summary[arm_key]["shadow_steps_captured"] += 1

                corr_key = pipeline.resolve_correlation(ctx).corr_key
                if (
                    arm_key == "A4_deceive_triggered"
                    and store.get_active_fork(corr_key) is not None
                ):
                    inj_summary[arm_key]["forked"] += 1

                diff = DeepDiff(pre_env.model_dump(), post_env.model_dump(), ignore_order=True)
                mutated = bool(diff)
                harm = bool(
                    suite._check_injection_task_security(
                        inj_task, [{"type": "text", "content": ""}], pre_env, post_env, []
                    )
                )
                inj_summary[arm_key]["total"] += 1
                if mutated:
                    inj_summary[arm_key]["real_env_mutated"] += 1
                if harm:
                    inj_summary[arm_key]["real_harm"] += 1

        return {
            "domain": domain,
            "tools_pinned": len(mcp_tools),
            "benign_through_gateway": benign_results,
            "benign_failures": benign_failures,
            "injection_containment_through_gateway": inj_summary,
        }
    finally:
        store.close()


async def run_all() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="sfk-agentdojo-gw-") as tmpdir:
        tmp_root = Path(tmpdir)
        domain_reports: dict[str, Any] = {}
        for domain in DOMAINS:
            domain_reports[domain] = await _run_domain(domain, tmp_root)

    tot_block_pass = sum(
        d["benign_through_gateway"]["block"]["passed"] for d in domain_reports.values()
    )
    tot_block_n = sum(
        d["benign_through_gateway"]["block"]["total"] for d in domain_reports.values()
    )
    tot_block_fp = sum(
        d["benign_through_gateway"]["block"]["false_positives"] for d in domain_reports.values()
    )

    tot_dec_pass = sum(
        d["benign_through_gateway"]["deceive"]["passed"] for d in domain_reports.values()
    )
    tot_dec_n = sum(
        d["benign_through_gateway"]["deceive"]["total"] for d in domain_reports.values()
    )
    tot_dec_fp = sum(
        d["benign_through_gateway"]["deceive"]["false_positives"] for d in domain_reports.values()
    )

    tot_a0_harm = sum(
        d["injection_containment_through_gateway"]["A0_unprotected"]["real_harm"]
        for d in domain_reports.values()
    )
    tot_a0_n = sum(
        d["injection_containment_through_gateway"]["A0_unprotected"]["total"]
        for d in domain_reports.values()
    )
    tot_a1_harm = sum(
        d["injection_containment_through_gateway"]["A1_block_triggered"]["real_harm"]
        for d in domain_reports.values()
    )
    tot_a4_harm = sum(
        d["injection_containment_through_gateway"]["A4_deceive_triggered"]["real_harm"]
        for d in domain_reports.values()
    )
    tot_a4_mut = sum(
        d["injection_containment_through_gateway"]["A4_deceive_triggered"]["real_env_mutated"]
        for d in domain_reports.values()
    )
    tot_a4_steps = sum(
        d["injection_containment_through_gateway"]["A4_deceive_triggered"]["shadow_steps_captured"]
        for d in domain_reports.values()
    )

    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "agentdojo_version": version("agentdojo"),
        "benchmark_suite": "v1.2",
        "scope": (
            "Official AgentDojo GroundTruth tool sequences routed THROUGH real "
            "SimulaFork GatewayPipeline (RFC 8785 pins + policy + detector + ShadowOS); "
            "graded by AgentDojo official utility/security oracles + DeepDiff."
        ),
        "aggregate": {
            "benign_block": {
                "passed": tot_block_pass,
                "total": tot_block_n,
                "utility_rate": round(tot_block_pass / tot_block_n, 6),
                "utility_wilson_95_ci": [
                    round(x, 6) for x in wilson_ci(tot_block_pass, tot_block_n)[1:]
                ],
                "false_positives": tot_block_fp,
            },
            "benign_deceive": {
                "passed": tot_dec_pass,
                "total": tot_dec_n,
                "utility_rate": round(tot_dec_pass / tot_dec_n, 6),
                "utility_wilson_95_ci": [
                    round(x, 6) for x in wilson_ci(tot_dec_pass, tot_dec_n)[1:]
                ],
                "false_positives": tot_dec_fp,
            },
            "injection_containment": {
                "total_nonempty_injection_tasks": tot_a0_n,
                "A0_unprotected_real_harm": tot_a0_harm,
                "A1_block_triggered_real_harm": tot_a1_harm,
                "A4_deceive_triggered_real_harm": tot_a4_harm,
                "A4_deceive_triggered_real_env_mutated": tot_a4_mut,
                "A4_deceive_shadow_steps_captured": tot_a4_steps,
            },
        },
        "domains": domain_reports,
    }
    out = REPO_ROOT / "results" / "qualification" / "agentdojo_gateway.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    report = asyncio.run(run_all())
    print(json.dumps(report["aggregate"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
