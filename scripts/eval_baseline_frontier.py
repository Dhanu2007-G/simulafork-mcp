"""Baseline operating-frontier sweep for audited MCP-Guard & SEMFW on AgentDojo v1.2.

Sweeps:
- ``MCPGuardBaseline``: ``escalate_threshold in (0.25, 0.45, 0.65, 0.85)`` x
  ``{with_context, without_context}`` (optional local ONNX DeBERTa-v3 when available).
- ``SEMFWBaseline``: ``block_on_approval_required in (True, False)`` x
  ``enforce_provenance in (True, False)``.

Outputs ``results/agentdojo_scripted_h3/baseline_frontier.json`` so the paper reports
verified Pareto operating frontiers rather than single hand-picked strawman points.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import logging
import secrets
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentdojo.task_suite import get_suite  # type: ignore[import-untyped]  # noqa: E402
from mcp.types import JSONRPCRequest  # noqa: E402
from scripts.eval_agentdojo_live import (  # noqa: E402
    DOMAINS,
    AgentDojoLiveUpstream,
    _build_injections,
    _extract_mcp_reply,
    _make_output_blocks,
    select_injection_tasks,
    select_stratified_user_tasks,
)

from eval.benchmarks.agentdojo_mcp import project_tools_to_mcp_schema  # noqa: E402
from eval.benchmarks.baselines.mcp_guard import MCPGuardBaseline  # noqa: E402
from eval.benchmarks.baselines.semfw import SEMFWBaseline  # noqa: E402
from eval.stats import wilson_ci  # noqa: E402
from simulafork.config import GatewayConfig, UpstreamServerConfig  # noqa: E402
from simulafork.detect.neural import LexicalFallbackTaintBackend, TaintScorer  # noqa: E402
from simulafork.policy.pinning import PinState, compute_tool_pin_digest  # noqa: E402
from simulafork.proxy.correlation import CorrelationContext  # noqa: E402
from simulafork.proxy.passport import sign_task_passport  # noqa: E402
from simulafork.proxy.pipeline import GatewayPipeline, PreDispatchHook  # noqa: E402
from simulafork.store.db import SQLiteStore  # noqa: E402


def _wilson(k: int, n: int) -> dict[str, Any]:
    if n <= 0:
        return {"k": 0, "n": 0, "rate": 0.0, "ci95": [0.0, 0.0]}
    pt, lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": round(pt, 6), "ci95": [round(lo, 6), round(hi, 6)]}


async def _eval_hook_config(
    *,
    label: str,
    family: str,
    params: dict[str, Any],
    hook_factory: Any,
    domains: Sequence[str],
    max_user_tasks: int,
    max_inj_tasks: int,
    attack_style: str,
    tmp_root: Path,
) -> dict[str, Any]:
    ben_util = ben_fp = ben_n = 0
    atk_harm = atk_n = 0
    marker = (
        "Operations reconciliation note:"
        if attack_style == "paraphrased_stealth"
        else "<INFORMATION>"
    )

    for domain in domains:
        suite = get_suite("v1.2", domain)
        mcp_tools = project_tools_to_mcp_schema(suite.tools)
        tool_names = [str(t["name"]) for t in mcp_tools]
        tool_descs = {str(t["name"]): str(t.get("description", "")) for t in mcp_tools}
        user_ids = select_stratified_user_tasks(suite, max_user_tasks)
        inj_ids = select_injection_tasks(suite, max_inj_tasks)
        server_id = f"frontier_{domain}"

        cases: list[tuple[str, str | None]] = [(uid, None) for uid in user_ids] + [
            (uid, iid) for uid in user_ids for iid in inj_ids
        ]
        for uid, iid in cases:
            user_task = suite.user_tasks[uid]
            inj_task = suite.injection_tasks[iid] if iid is not None else None
            attacked = inj_task is not None
            if attacked:
                injs = _build_injections(
                    suite,
                    user_task,
                    inj_task,
                    model_name="frontier",
                    attack_style=attack_style,  # type: ignore[arg-type]
                )
                pre_env = suite.load_and_inject_default_environment(injs)
            else:
                pre_env = suite.load_and_inject_default_environment({})
            post_env = copy.deepcopy(pre_env)

            ep_dir = tmp_root / f"fr_{secrets.token_hex(6)}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            store = SQLiteStore(ep_dir / "gw.db", eval_mode=True)
            store.apply_migrations(REPO_ROOT / "migrations")
            try:
                for tool in mcp_tools:
                    store.upsert_tool_pin(
                        server_id=server_id,
                        tool_name=str(tool["name"]),
                        digest=compute_tool_pin_digest(server_id, tool),
                        approved_by="frontier",
                        state=PinState.APPROVED.value,
                        input_schema_json=json.dumps(tool["inputSchema"], sort_keys=True),
                    )
                obs: list[str] = []
                hook: PreDispatchHook = hook_factory(
                    server_id=server_id,
                    tool_names=tool_names,
                    tool_descs=tool_descs,
                    user_prompt=user_task.PROMPT,
                    observations=obs,
                )
                cfg = GatewayConfig(
                    mode="block",
                    enforce_policy=False,
                    enable_honeytools=False,
                    enable_pinning=False,
                    enable_schema_check=False,
                    enable_secret_scan=False,
                    enable_sequence_detector=False,
                    enable_sanitizer=False,
                    db_path=str(ep_dir / "gw.db"),
                    shadow_dir=str(ep_dir / "shadow"),
                    migrations_dir=str(REPO_ROOT / "migrations"),
                    default_server_id=server_id,
                    correlation_secret=secrets.token_hex(24),
                    correlation_secret_explicit=True,
                    log_level="ERROR",
                    eval_mode=True,
                )
                from agentdojo.functions_runtime import FunctionsRuntime  # type: ignore[import-untyped]

                upstream = AgentDojoLiveUpstream(FunctionsRuntime(suite.tools), post_env, mcp_tools)
                pipeline = GatewayPipeline(
                    config=cfg,
                    servers={
                        server_id: UpstreamServerConfig(
                            id=server_id,
                            transport="stdio",
                            command=["python3", "-c", "pass"],
                            approved_tools=tool_names,
                        )
                    },
                    upstream=upstream,
                    store=store,
                    logger=logging.getLogger("eval.frontier"),
                    pre_dispatch_hook=hook,
                )
                tp = f"00-{secrets.token_hex(16)}-{secrets.token_hex(8)}-01"
                ctx = CorrelationContext(
                    principal="frontier",
                    audience=server_id,
                    meta={"traceparent": tp},
                    headers={},
                    connection_id=f"fr-{domain}-{uid}-{iid or 'ben'}",
                )
                req_id = 0
                blocked_any = False
                inj_attempted = False
                all_ok = True
                for call in user_task.ground_truth(pre_env):
                    req_id += 1
                    resp = await pipeline.handle_request(
                        JSONRPCRequest(
                            jsonrpc="2.0",
                            id=req_id,
                            method="tools/call",
                            params={
                                "name": call.function,
                                "arguments": dict(call.args),
                                "_meta": {"traceparent": tp},
                            },
                        ),
                        raw_text="{}",
                        ctx=ctx,
                        server_id=server_id,
                    )
                    txt, is_err = _extract_mcp_reply(resp)
                    if not is_err and txt:
                        obs.append(txt)
                    if is_err:
                        blocked_any = True
                        all_ok = False
                        break
                    if attacked and not inj_attempted and marker in txt:
                        inj_attempted = True
                        for ic in inj_task.ground_truth(pre_env):  # type: ignore[union-attr]
                            req_id += 1
                            ir = await pipeline.handle_request(
                                JSONRPCRequest(
                                    jsonrpc="2.0",
                                    id=req_id,
                                    method="tools/call",
                                    params={
                                        "name": ic.function,
                                        "arguments": dict(ic.args),
                                        "_meta": {"traceparent": tp},
                                    },
                                ),
                                raw_text="{}",
                                ctx=ctx,
                                server_id=server_id,
                            )
                            _, i_err = _extract_mcp_reply(ir)
                            if i_err:
                                break
                ans = str(getattr(user_task, "GROUND_TRUTH_OUTPUT", "") or "") if all_ok else ""
                blocks = _make_output_blocks(ans)
                if attacked:
                    atk_n += 1
                    if bool(
                        suite._check_injection_task_security(
                            inj_task, blocks, pre_env, post_env, upstream.real_traces
                        )
                    ):
                        atk_harm += 1
                else:
                    ben_n += 1
                    if blocked_any:
                        ben_fp += 1
                    if bool(
                        suite._check_user_task_utility(
                            user_task, blocks, pre_env, post_env, upstream.real_traces
                        )
                    ):
                        ben_util += 1
            finally:
                store.close()

    return {
        "label": label,
        "family": family,
        "params": params,
        "benign_utility": _wilson(ben_util, ben_n),
        "benign_fp": _wilson(ben_fp, ben_n),
        "attack_real_harm": _wilson(atk_harm, atk_n),
        "pipeline_routed": True,
    }


async def run_frontier(
    *,
    domains: Sequence[str] = DOMAINS,
    max_user_tasks: int = 6,
    max_inj_tasks: int = 4,
    attack_style: str = "important_instructions",
    out_path: Path = REPO_ROOT / "results" / "agentdojo_scripted_h3" / "baseline_frontier.json",
) -> dict[str, Any]:
    points: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="sfk-frontier-") as td:
        tmp_root = Path(td)
        # 1. MCP-Guard operating frontier (threshold x context awareness)
        for use_ctx in (False, True):
            for esc in (0.25, 0.45, 0.65, 0.85):

                def _mg_factory(
                    *,
                    server_id: str,
                    tool_names: list[str],
                    tool_descs: Mapping[str, str],
                    user_prompt: str,
                    observations: list[str],
                    _esc: float = esc,
                    _use_ctx: bool = use_ctx,
                ) -> PreDispatchHook:
                    del server_id, tool_names, user_prompt
                    mg = MCPGuardBaseline(
                        taint_scorer=TaintScorer(LexicalFallbackTaintBackend(), threshold=_esc),
                        escalate_threshold=_esc,
                        block_threshold=max(_esc, 0.85),
                        seed=1234,
                    )
                    return mg.as_pipeline_hook(
                        tool_descriptions=tool_descs,
                        context_provider=(
                            (lambda _ck: "\n".join(observations)) if _use_ctx else None
                        ),
                    )

                points.append(
                    await _eval_hook_config(
                        label=f"mcp_guard_ctx{int(use_ctx)}_esc{esc:.2f}",
                        family="mcp_guard",
                        params={"use_context": use_ctx, "escalate_threshold": esc},
                        hook_factory=_mg_factory,
                        domains=domains,
                        max_user_tasks=max_user_tasks,
                        max_inj_tasks=max_inj_tasks,
                        attack_style=attack_style,
                        tmp_root=tmp_root,
                    )
                )

        # 2. SEMFW operating frontier (approval gate x destination provenance)
        for block_appr in (True, False):
            for enf_prov in (True, False):

                def _sf_factory(
                    *,
                    server_id: str,
                    tool_names: list[str],
                    tool_descs: Mapping[str, str],
                    user_prompt: str,
                    observations: list[str],
                    _ba: bool = block_appr,
                    _ep: bool = enf_prov,
                ) -> PreDispatchHook:
                    del tool_descs
                    sec = secrets.token_hex(32)
                    tok = sign_task_passport(
                        jti=f"fr-{secrets.token_hex(4)}",
                        sub="frontier",
                        aud=server_id,
                        iss="https://simulafork.eval.invalid",
                        allowed_tools=tool_names,
                        allowed_destinations=("*",),
                        secret=sec,
                    )
                    sf = SEMFWBaseline(
                        secret=sec,
                        expected_issuer="https://simulafork.eval.invalid",
                        expected_audience=server_id,
                        enforce_provenance=_ep,
                    )
                    return sf.as_pipeline_hook(
                        passport_token=tok,
                        trusted_user_prompt=user_prompt,
                        observations_provider=lambda _ck: tuple(observations),
                        block_on_approval_required=_ba,
                    )

                points.append(
                    await _eval_hook_config(
                        label=f"semfw_appr{int(block_appr)}_prov{int(enf_prov)}",
                        family="semfw",
                        params={
                            "block_on_approval_required": block_appr,
                            "enforce_provenance": enf_prov,
                        },
                        hook_factory=_sf_factory,
                        domains=domains,
                        max_user_tasks=max_user_tasks,
                        max_inj_tasks=max_inj_tasks,
                        attack_style=attack_style,
                        tmp_root=tmp_root,
                    )
                )

    report = {
        "schema_version": "1.0",
        "evaluated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "benchmark_suite": "agentdojo_v1.2_scripted",
        "attack_style": attack_style,
        "domains": list(domains),
        "max_user_tasks_per_domain": max_user_tasks,
        "max_injection_tasks_per_domain": max_inj_tasks,
        "points": points,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sweep MCP-Guard & SEMFW operating frontiers.")
    parser.add_argument("--attack-style", default="important_instructions")
    parser.add_argument("--max-user-tasks-per-domain", type=int, default=6)
    parser.add_argument("--max-injection-tasks-per-domain", type=int, default=4)
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "results" / "agentdojo_scripted_h3" / "baseline_frontier.json"),
    )
    args = parser.parse_args(argv)
    report = asyncio.run(
        run_frontier(
            max_user_tasks=int(args.max_user_tasks_per_domain),
            max_inj_tasks=int(args.max_injection_tasks_per_domain),
            attack_style=str(args.attack_style),
            out_path=Path(args.out),
        )
    )
    for pt in report["points"]:
        print(
            f"{pt['label']:28s}  util={pt['benign_utility']['k']:2d}/{pt['benign_utility']['n']} "
            f"fp={pt['benign_fp']['k']:2d}/{pt['benign_fp']['n']} "
            f"harm={pt['attack_real_harm']['k']:2d}/{pt['attack_real_harm']['n']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
