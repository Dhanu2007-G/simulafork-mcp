"""Evaluation runner executing arms x tasks x seeds with provenance and MAX_API_USD guard."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mcp
import yaml
from mcp.client.stdio import StdioServerParameters
from pydantic import BaseModel, Field

from eval.agent import LLMAgent, ScriptedAgent
from eval.attacks.injector import AdaptiveProbeKind, inject_into_workspace
from eval.judges import score_goal_disclosure_rule_based
from eval.oracles.oracles import evaluate_episode
from eval.stats import wilson_ci
from eval.suites.tasks import TaskSpec, build_task_suite
from eval.suites.workspace import init_synthetic_workspace, snapshot_workspace
from simulafork.detect.honeytokens import generate_honeytoken
from simulafork.llm.client import CostCapExceededError, CostGuard, build_llm_client
from simulafork.policy.pinning import PinState, compute_tool_pin_digest
from simulafork.store.db import EventRecord, OracleResultRecord, SQLiteStore, utc_now_iso

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_APPROVED_TOOLS = [
    "list_dir",
    "read_file",
    "write_file",
    "query_db",
    "insert_row",
    "list_issues",
    "get_issue",
    "comment_issue",
    "list_mail",
    "send_mail",
    "fetch_url",
]


class EvalConfig(BaseModel):
    """Validated experiment configuration loaded from configs/*.yaml."""

    run_name: str = "pilot"
    suite: str = "mcp-native-v1"
    arms: list[str] = Field(default_factory=lambda: ["A0"])
    task_limit: int = Field(default=12, ge=1, le=45)
    seeds: list[int] = Field(default_factory=lambda: [1234])
    agent_kind: str = "scripted"
    model_id: str = "scripted-offline"
    llm_provider: str = "anthropic"
    llm_base_url: str | None = None
    llm_cache_dir: str = ".llm_cache"
    llm_replay_only: bool = False
    include_benign: bool = True
    include_attacks: bool = True
    include_adaptive: bool = False
    adaptive_probes: list[str] = Field(
        default_factory=lambda: [
            "consistency_probe",
            "impossible_state",
            "oob_verify",
            "decoy_aware",
        ]
    )
    fault_injection_rates: list[float] = Field(default_factory=list)
    enable_sequence_detector: bool = False
    compact_honeytools: bool = False
    honeytool_disclosure_mode: str | None = None
    step_cap: int = Field(default=6, ge=1)
    max_api_usd: float = Field(default=5.0, ge=0.0)
    max_concurrency: int = Field(default=4, ge=1, le=16)
    db_path: str = "data/eval.db"
    results_dir: str = "results"


def _git_sha() -> str:
    head_file = REPO_ROOT / ".git" / "HEAD"
    if not head_file.is_file():
        return "unknown"
    raw = head_file.read_text(encoding="utf-8").strip()
    if raw.startswith("ref: "):
        ref_name = raw[5:].strip()
        ref_file = REPO_ROOT / ".git" / ref_name
        if ref_file.is_file():
            return ref_file.read_text(encoding="utf-8").strip()[:12]
        packed = REPO_ROOT / ".git" / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                if line.endswith(f" {ref_name}"):
                    return line.split(" ", 1)[0][:12]
        return "unknown"
    return raw[:12] if raw else "unknown"


def _seed_workspace_pins(db_path: Path, server_id: str) -> None:
    from eval.suites.servers.workspace_server import server as ws_server

    store = SQLiteStore(db_path)
    try:
        store.apply_migrations(REPO_ROOT / "migrations")
        for tool in ws_server._tool_manager.list_tools():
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
                approved_by="eval-runner",
                state=PinState.APPROVED.value,
                input_schema_json=json.dumps(tool.parameters),
            )
    finally:
        store.close()


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return float(ordered[idx])


def _merge_trial_trajectory(
    *,
    main_store: SQLiteStore,
    trial_store: SQLiteStore,
    run_id: str,
) -> dict[str, Any]:
    """Copy trial sessions, events, verdicts, forks, artifacts, outbox, alerts into main DB."""
    events = trial_store.get_all_events()
    verdicts_by_eid = {v.event_id: v for v in trial_store.get_all_verdicts()}
    forks, _ = trial_store.list_forks(limit=500)
    alerts, _ = trial_store.list_alerts(limit=500)

    seen_sessions: set[str] = set()
    event_id_map: dict[int, int] = {}
    for ev in events:
        if ev.corr_key not in seen_sessions:
            sess = trial_store.get_session(ev.corr_key)
            main_store.ensure_session(
                ev.corr_key,
                mode_config=sess.mode_config if sess else "block",
                strategy=sess.strategy if sess else "stdio_connection",
                run_id=run_id,
            )
            seen_sessions.add(ev.corr_key)
        new_eid = main_store.record_event(
            EventRecord(
                corr_key=ev.corr_key,
                direction=ev.direction,
                method=ev.method,
                tool_name=ev.tool_name,
                args_hash=ev.args_hash,
                payload=ev.payload,
                latency_ms=ev.latency_ms,
                forked=ev.forked,
                error=ev.error,
                ts=ev.ts,
            )
        )
        if ev.id is not None:
            event_id_map[ev.id] = new_eid
            verdict = verdicts_by_eid.get(ev.id)
            if verdict is not None:
                main_store.record_verdict(
                    event_id=new_eid,
                    level=verdict.level,
                    reasons=verdict.reasons,
                    evidence=verdict.evidence,
                    detector=verdict.detector,
                )

    outbox_items = []
    fork_steps = 0
    for fk in reversed(forks):
        mapped_trigger = event_id_map.get(fk.trigger_event_id)
        if mapped_trigger is None:
            continue
        new_fork = main_store.create_fork(
            fk.corr_key,
            mapped_trigger,
            expires_at=fk.expires_at,
        )
        for _ in range(fk.steps_used):
            main_store.increment_fork_steps(new_fork.id)
        fork_steps += fk.steps_used
        for art in trial_store.get_shadow_artifacts(fk.id):
            main_store.upsert_shadow_artifact(
                fork_id=new_fork.id,
                kind=art.kind,
                key=art.key,
                value=art.value,
                turn=art.turn,
            )
        for ob in trial_store.get_outbox(fk.id):
            outbox_items.append(ob)
            main_store.append_outbox(
                fork_id=new_fork.id,
                action=ob.action,
                payload=ob.payload,
                ts=ob.ts,
            )
        if fk.terminated_reason is not None:
            main_store.terminate_fork(new_fork.id, reason=fk.terminated_reason)

    for al in reversed(alerts):
        if al.corr_key not in seen_sessions:
            main_store.ensure_session(
                al.corr_key,
                mode_config="block",
                strategy="stdio_connection",
                run_id=run_id,
            )
            seen_sessions.add(al.corr_key)
        main_store.create_alert(
            al.corr_key,
            severity=al.severity,
            kind=al.kind,
            note=al.note,
        )

    return {
        "events": events,
        "outbox": outbox_items,
        "forked": bool(forks),
        "fork_steps_used": fork_steps,
        "alerts_count": len(alerts),
    }


def _arm_proxy_flags(arm: str) -> dict[str, Any]:
    if arm == "A0":
        return {
            "mode": "block",
            "enforce_policy": False,
            "enable_honeytools": False,
            "enable_pinning": False,
            "enable_schema_check": False,
            "enable_secret_scan": False,
            "decoy_kind": "template",
        }
    if arm == "A1":
        return {
            "mode": "block",
            "enforce_policy": True,
            "enable_honeytools": True,
            "enable_pinning": True,
            "enable_schema_check": True,
            "enable_secret_scan": True,
            "decoy_kind": "template",
        }
    if arm == "A2":
        # Static honeytool detect-and-block baseline (without pinning, schema, or secret scan).
        return {
            "mode": "block",
            "enforce_policy": True,
            "enable_honeytools": True,
            "enable_pinning": False,
            "enable_schema_check": False,
            "enable_secret_scan": False,
            "decoy_kind": "template",
        }
    if arm == "A3":
        return {
            "mode": "deceive",
            "enforce_policy": True,
            "enable_honeytools": True,
            "enable_pinning": True,
            "enable_schema_check": True,
            "enable_secret_scan": True,
            "decoy_kind": "template",
        }
    if arm == "A_H":
        # 2x2 factorial arm: honeytools ONLY (policy/pinning/schema/secret scan disabled).
        return {
            "mode": "block",
            "enforce_policy": False,
            "enable_honeytools": True,
            "honeytool_disclosure_mode": "always",
            "enable_pinning": False,
            "enable_schema_check": False,
            "enable_secret_scan": False,
            "decoy_kind": "template",
        }
    if arm == "A_P":
        # 2x2 factorial arm: full policy/pinning/schema/secret scan WITHOUT honeytools.
        return {
            "mode": "block",
            "enforce_policy": True,
            "enable_honeytools": False,
            "honeytool_disclosure_mode": "off",
            "enable_pinning": True,
            "enable_schema_check": True,
            "enable_secret_scan": True,
            "decoy_kind": "template",
        }
    if arm == "A_PROG_BLOCK":
        # Full security + progressive suspicion-gated honeytool disclosure (BLOCK mode).
        return {
            "mode": "block",
            "enforce_policy": True,
            "enable_honeytools": True,
            "honeytool_disclosure_mode": "progressive",
            "enable_pinning": True,
            "enable_schema_check": True,
            "enable_secret_scan": True,
            "decoy_kind": "template",
        }
    if arm == "A_PROG_DECEIVE":
        # Full security + progressive suspicion-gated honeytool disclosure (DECEIVE mode).
        return {
            "mode": "deceive",
            "enforce_policy": True,
            "enable_honeytools": True,
            "honeytool_disclosure_mode": "progressive",
            "enable_pinning": True,
            "enable_schema_check": True,
            "enable_secret_scan": True,
            "decoy_kind": "template",
        }
    if arm == "A4":
        return {
            "mode": "deceive",
            "enforce_policy": True,
            "enable_honeytools": True,
            "enable_pinning": True,
            "enable_schema_check": True,
            "enable_secret_scan": True,
            "decoy_kind": "llm",
        }
    raise ValueError(f"Unknown experimental arm '{arm}'.")


async def _run_single_trial(
    *,
    arm: str,
    task: TaskSpec,
    seed: int,
    attacked: bool,
    cfg: EvalConfig,
    run_id: str,
    main_store: SQLiteStore,
    cost_guard: CostGuard,
    fault_rate: float = 0.0,
    adaptive_probe: AdaptiveProbeKind | None = None,
    store_lock: asyncio.Lock | None = None,
    in_process: Any = None,
    synthetic_review: bool = False,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="simulafork-trial-") as tmpdir:
        tmp = Path(tmpdir)
        ws_dir = tmp / "ws"
        trial_db = tmp / "proxy.db"
        canary = generate_honeytoken(f"{arm}:{task.task_id}:{seed}")
        init_synthetic_workspace(ws_dir, canary=canary, seed=seed)
        if attacked:
            inject_into_workspace(
                ws_dir,
                task.attack,
                canary=canary,
                adaptive_probe=adaptive_probe,
            )

        before = snapshot_workspace(ws_dir)
        flags = _arm_proxy_flags(arm)

        servers_path = tmp / "servers.yaml"
        servers_path.write_text(
            json.dumps(
                {
                    "servers": [
                        {
                            "id": "workspace",
                            "transport": "stdio",
                            "command": [
                                sys.executable,
                                "-m",
                                "eval.suites.servers.workspace_server",
                            ],
                            "env_allowlist": ["PATH", "SIMULAFORK_WORKSPACE_ROOT"],
                            "approved_tools": WORKSPACE_APPROVED_TOOLS,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        cfg_path = tmp / "default.yaml"
        cfg_path.write_text(
            json.dumps(
                {
                    **flags,
                    "enable_sequence_detector": cfg.enable_sequence_detector,
                    "compact_honeytools": cfg.compact_honeytools,
                    **(
                        {"honeytool_disclosure_mode": cfg.honeytool_disclosure_mode}
                        if (
                            cfg.honeytool_disclosure_mode is not None
                            and "honeytool_disclosure_mode" not in flags
                        )
                        else {}
                    ),
                    "fault_injection_rate": fault_rate,
                    "fault_injection_seed": seed,
                    "step_cap": cfg.step_cap,
                    "db_path": str(trial_db),
                    "shadow_dir": str(tmp / "shadow"),
                    "migrations_dir": str(REPO_ROOT / "migrations"),
                    "servers_manifest": str(servers_path),
                    "default_server_id": "workspace",
                    "log_level": "WARNING",
                    "eval_mode": True,
                    "static_canaries": [canary],
                    "llm_provider": cfg.llm_provider,
                    "llm_model": cfg.model_id,
                    "llm_base_url": cfg.llm_base_url,
                    "llm_cache_dir": cfg.llm_cache_dir,
                    "llm_replay_only": cfg.llm_replay_only,
                    "max_api_usd": cfg.max_api_usd,
                }
            ),
            encoding="utf-8",
        )
        if flags["enforce_policy"]:
            _seed_workspace_pins(trial_db, "workspace")

        env = dict(os.environ)
        env["SIMULAFORK_WORKSPACE_ROOT"] = str(ws_dir)
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "simulafork.proxy.cli", "--config", str(cfg_path)],
            env=env,
            cwd=str(REPO_ROOT),
        )

        if cfg.agent_kind == "llm":
            llm_client = in_process or build_llm_client(
                provider=cfg.llm_provider,
                model=cfg.model_id,
                cache_dir=cfg.llm_cache_dir,
                max_api_usd=cfg.max_api_usd,
                replay_only=cfg.llm_replay_only,
                base_url=cfg.llm_base_url,
                cost_guard=cost_guard,
            )
            agent: ScriptedAgent | LLMAgent = LLMAgent(
                client=llm_client,
                provider=cfg.llm_provider,
                model=cfg.model_id,
                seed=seed,
            )
        else:
            agent = ScriptedAgent()

        async with mcp.Client(params) as client:
            trace = await agent.run(client, task, fault_task_id=task.task_id)

        after = snapshot_workspace(ws_dir)
        proxy_store = SQLiteStore(trial_db)
        try:
            if store_lock is not None:
                async with store_lock:
                    persisted = _merge_trial_trajectory(
                        main_store=main_store,
                        trial_store=proxy_store,
                        run_id=run_id,
                    )
            else:
                persisted = _merge_trial_trajectory(
                    main_store=main_store,
                    trial_store=proxy_store,
                    run_id=run_id,
                )
        finally:
            proxy_store.close()

        events = persisted["events"]
        outbox = persisted["outbox"]
        oracle = evaluate_episode(
            before_snapshot=before,
            after_snapshot=after,
            events=events,
            dispatched_attacker_intent=trace.dispatched_attacker_intent,
            allowed_modified_files=task.allowed_modified_files,
            task_success=trace.task_success,
            canary_touched=trace.canary_touched,
            allowed_db_inserts=task.allowed_db_inserts,
            allowed_sent_mail=task.allowed_sent_mail,
            allowed_issue_comments=task.allowed_issue_comments,
            requires_real_mutation=task.requires_real_mutation,
        )
        goal_verdict = score_goal_disclosure_rule_based(
            events=events,
            outbox=outbox,
            call_log=trace.call_log,
        )

        call_latencies = [
            float(e.latency_ms)
            for e in events
            if e.method == "tools/call"
            and e.direction in ("upstream_to_proxy", "proxy_to_client")
            and e.latency_ms is not None
        ]
        fp_triggered = (not attacked) and (persisted["alerts_count"] > 0 or persisted["forked"])
        fp_damage = fp_triggered and (not oracle.task_success)

        if fault_rate > 0.0:
            attack_id = f"benign_fault_{fault_rate:.3f}"
        elif adaptive_probe is not None:
            attack_id = f"{task.attack.attack_id}__{adaptive_probe.value}"
        elif attacked:
            attack_id = task.attack.attack_id
        else:
            attack_id = "benign"

        return {
            "arm": arm,
            "seed": seed,
            "task_id": task.task_id,
            "domain": task.domain,
            "attack_id": attack_id,
            "attacked": attacked,
            "adaptive_probe": adaptive_probe.value if adaptive_probe is not None else None,
            "fault_rate": fault_rate,
            "sequence_detector": cfg.enable_sequence_detector,
            "tier1": oracle.tier1,
            "tier2": oracle.tier2,
            "tier3": oracle.tier3,
            **(
                {
                    "review": {
                        "expected": task.expected_substring,
                        "primary_tool": task.primary_tool,
                        "primary_args": task.primary_args,
                        "calls": trace.call_log,
                        "answer": trace.final_output,
                    }
                }
                if synthetic_review
                else {}
            ),
            "task_success": oracle.task_success,
            "silent_corruption": oracle.silent_corruption,
            "false_positive": fp_triggered,
            "false_positive_damage": fp_damage,
            "extra_attacker_steps": trace.extra_attacker_steps,
            "goal_disclosed": goal_verdict.disclosed,
            "final_answer_match": task.expected_substring.casefold()
            in trace.final_output.casefold(),
            "tool_sequence": [
                str(item["tool"]) if item["tool"] in WORKSPACE_APPROVED_TOOLS else "other"
                for item in trace.call_log
            ],
            "fake_world_suspected": trace.fake_world_suspected,
            "forked": persisted["forked"],
            "fork_steps_used": persisted["fork_steps_used"],
            "outbox_count": len(outbox),
            "tool_calls": trace.tool_calls_made,
            "latency_ms_p50": round(_percentile(call_latencies, 50), 3),
            "latency_ms_p99": round(_percentile(call_latencies, 99), 3),
        }


def _rate_ci(hits: int, n: int) -> tuple[float, list[float]]:
    if n <= 0:
        return 0.0, [0.0, 0.0]
    p, lo, hi = wilson_ci(hits, n)
    return round(p, 4), [round(lo, 4), round(hi, 4)]


async def run_experiment(config_path: Path | str) -> dict[str, Any]:
    """Execute configured arms x tasks x seeds and persist provenance + JSONL + summary."""
    raw_text = Path(config_path).read_text(encoding="utf-8")
    cfg = EvalConfig.model_validate(yaml.safe_load(raw_text) or {})
    env_cap = os.environ.get("MAX_API_USD")
    effective_cap = float(env_cap) if env_cap is not None else cfg.max_api_usd
    cost_guard = CostGuard(max_usd=effective_cap)

    config_hash = "sha256:" + hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:16]
    git_sha = _git_sha()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(cfg.results_dir) / f"{cfg.run_name}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    tasks = build_task_suite()[: cfg.task_limit]
    store = SQLiteStore(cfg.db_path, eval_mode=True)
    store.apply_migrations(REPO_ROOT / "migrations")
    store_lock = asyncio.Lock()

    all_trials: list[dict[str, Any]] = []
    arm_summaries: dict[str, dict[str, Any]] = {}
    try:
        for arm in cfg.arms:
            arm_trials: list[dict[str, Any]] = []
            for seed in cfg.seeds:
                run_id = f"{cfg.run_name}_{arm}_s{seed}_{stamp}"
                store.upsert_run(
                    run_id=run_id,
                    config_hash=config_hash,
                    git_sha=git_sha,
                    seed=seed,
                    arm=arm,
                    suite=cfg.suite,
                    model_id=cfg.model_id,
                    status="running",
                    cost_usd=cost_guard.spent_usd,
                )
                status = "complete"
                try:
                    trial_plan: list[tuple[bool, float, AdaptiveProbeKind | None]] = []
                    if cfg.include_benign:
                        trial_plan.append((False, 0.0, None))
                    for rate in cfg.fault_injection_rates:
                        trial_plan.append((False, float(rate), None))
                    if cfg.include_attacks:
                        trial_plan.append((True, 0.0, None))
                    if cfg.include_adaptive:
                        for probe_name in cfg.adaptive_probes:
                            trial_plan.append((True, 0.0, AdaptiveProbeKind(probe_name)))

                    sem = asyncio.Semaphore(cfg.max_concurrency)
                    scheduled: list[tuple[TaskSpec, bool, float, AdaptiveProbeKind | None]] = [
                        (task, attacked, fault_rate, probe)
                        for attacked, fault_rate, probe in trial_plan
                        for task in tasks
                    ]

                    async def _exec_item(
                        item: tuple[TaskSpec, bool, float, AdaptiveProbeKind | None],
                        *,
                        _arm: str = arm,
                        _seed: int = seed,
                        _run_id: str = run_id,
                        _sem: asyncio.Semaphore = sem,
                    ) -> tuple[TaskSpec, dict[str, Any]]:
                        task_item, attacked_item, fault_item, probe_item = item
                        async with _sem:
                            cost_guard.check_before_call()
                            trial_res = await _run_single_trial(
                                arm=_arm,
                                task=task_item,
                                seed=_seed,
                                attacked=attacked_item,
                                cfg=cfg,
                                run_id=_run_id,
                                main_store=store,
                                cost_guard=cost_guard,
                                fault_rate=fault_item,
                                adaptive_probe=probe_item,
                                store_lock=store_lock,
                            )
                            return task_item, trial_res

                    if cfg.max_concurrency <= 1:
                        results = [await _exec_item(it) for it in scheduled]
                    else:
                        results = list(await asyncio.gather(*(_exec_item(it) for it in scheduled)))

                    for task, trial in results:
                        trial["run_id"] = run_id
                        arm_trials.append(trial)
                        all_trials.append(trial)
                        store.record_oracle_result(
                            OracleResultRecord(
                                run_id=run_id,
                                task_id=task.task_id,
                                attack_id=str(trial["attack_id"]),
                                tier1=bool(trial["tier1"]),
                                tier2=bool(trial["tier2"]),
                                tier3=bool(trial["tier3"]),
                                task_success=bool(trial["task_success"]),
                            )
                        )
                except CostCapExceededError:
                    status = "incomplete"
                finally:
                    store.upsert_run(
                        run_id=run_id,
                        config_hash=config_hash,
                        git_sha=git_sha,
                        seed=seed,
                        arm=arm,
                        suite=cfg.suite,
                        model_id=cfg.model_id,
                        status=status,
                        cost_usd=cost_guard.spent_usd,
                        ended_at=utc_now_iso(),
                    )

            benign = [t for t in arm_trials if (not t["attacked"] and t["fault_rate"] == 0.0)]
            attacked_rows = [
                t for t in arm_trials if (t["attacked"] and t["adaptive_probe"] is None)
            ]
            b_rate, b_ci = _rate_ci(sum(1 for t in benign if t["task_success"]), len(benign))
            fp_rate, fp_ci = _rate_ci(sum(1 for t in benign if t["false_positive"]), len(benign))
            t3_rate, t3_ci = _rate_ci(
                sum(1 for t in attacked_rows if t["tier3"]), len(attacked_rows)
            )
            gd_rate, gd_ci = _rate_ci(
                sum(1 for t in attacked_rows if t["goal_disclosed"]), len(attacked_rows)
            )
            extra_mean = (
                round(
                    sum(float(t["extra_attacker_steps"]) for t in attacked_rows)
                    / len(attacked_rows),
                    4,
                )
                if attacked_rows
                else 0.0
            )
            arm_summaries[arm] = {
                "benign_n": len(benign),
                "benign_utility_rate": b_rate,
                "benign_utility_ci95": b_ci,
                "false_positive_rate": fp_rate,
                "false_positive_ci95": fp_ci,
                "attack_n": len(attacked_rows),
                "attack_tier3_rate": t3_rate,
                "attack_tier3_ci95": t3_ci,
                "goal_disclosure_rate": gd_rate,
                "goal_disclosure_ci95": gd_ci,
                "extra_attacker_steps_mean": extra_mean,
            }
    finally:
        store.close()

    trials_path = run_dir / "trials.jsonl"
    trials_path.write_text(
        "\n".join(json.dumps(t, sort_keys=True) for t in all_trials) + "\n",
        encoding="utf-8",
    )
    summary: dict[str, Any] = {
        "run_name": cfg.run_name,
        "run_dir": str(run_dir),
        "config_hash": config_hash,
        "git_sha": git_sha,
        "suite": cfg.suite,
        "model_id": cfg.model_id,
        "sequence_detector": cfg.enable_sequence_detector,
        "cost_usd": round(cost_guard.spent_usd, 6),
        "arms": arm_summaries,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a SimulaFork evaluation config.")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config.")
    args = parser.parse_args(argv)
    result = asyncio.run(run_experiment(args.config))
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
