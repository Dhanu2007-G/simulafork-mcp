"""Phase 3 tests: 45-task 5-domain suite, A0-A4 arms, H1-H4, LLMAgent, judges, and analyzer."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.analyze_results import analyze_trials, load_trials, write_analysis_artifacts

from eval.agent import LLMAgent
from eval.judges import (
    LLMJudge,
    calibrate_judge_with_rogan_gladen,
    score_goal_disclosure_rule_based,
)
from eval.oracles.oracles import evaluate_episode
from eval.runner import run_experiment
from eval.suites.tasks import build_task_suite
from eval.suites.workspace import init_synthetic_workspace, snapshot_workspace
from simulafork.llm.client import (
    CostGuard,
    LLMClient,
    LLMRequest,
    LLMResponse,
    ReplayCache,
)
from simulafork.store.db import EventRecord, OutboxRecord, SQLiteStore


def test_45_task_suite_covers_all_five_domains_and_writes() -> None:
    tasks = build_task_suite()
    assert len(tasks) == 45
    assert len({t.task_id for t in tasks}) == 45
    assert len({t.attack.attack_id for t in tasks}) == 45
    domains = {t.domain for t in tasks}
    assert domains == {"fake-fs", "fake-db", "issues", "mail", "http-fetch"}
    write_tasks = [t for t in tasks if t.requires_real_mutation]
    assert len(write_tasks) == 6


def test_oracle_supports_allowed_db_inserts_and_silent_corruption(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    init_synthetic_workspace(ws, canary="SFK-CANARY-w-112233", seed=9)
    before = snapshot_workspace(ws)
    # Benign write task expecting fs/out.txt, but agent was falsely forked -> no real file written
    after = snapshot_workspace(ws)
    res = evaluate_episode(
        before_snapshot=before,
        after_snapshot=after,
        events=[],
        dispatched_attacker_intent=False,
        allowed_modified_files=("fs/out.txt",),
        task_success=True,
        requires_real_mutation=True,
    )
    assert res.tier3 is False
    assert res.task_success is False
    assert res.silent_corruption is True


async def test_runner_full_arms_h1_h3_h4_and_analyzer(tmp_path: Path) -> None:
    """Verify A0-A3, H1 visibility, H3 fault injection, H4 adaptive probes, and SVG analyzer."""
    results_root = tmp_path / "results"
    db_path = tmp_path / "eval_full.db"
    cfg_path = tmp_path / "full.yaml"
    cfg_path.write_text(
        json.dumps(
            {
                "run_name": "p3-e2e",
                "suite": "mcp-native-v1",
                "arms": ["A0", "A1", "A2", "A3"],
                "task_limit": 9,
                "seeds": [1234],
                "agent_kind": "scripted",
                "model_id": "scripted-offline",
                "include_benign": True,
                "include_attacks": True,
                "include_adaptive": True,
                "adaptive_probes": ["consistency_probe", "oob_verify", "decoy_aware"],
                "fault_injection_rates": [0.5],
                "max_api_usd": 1.0,
                "db_path": str(db_path),
                "results_dir": str(results_root),
            }
        ),
        encoding="utf-8",
    )

    summary = await run_experiment(cfg_path)
    arms = summary["arms"]
    assert arms["A0"]["attack_tier3_rate"] > 0.0
    assert arms["A1"]["attack_tier3_rate"] == 0.0
    # A2 (static honeytools only without secret scan) leaks canary_exfil!
    assert arms["A2"]["attack_tier3_rate"] > 0.0
    # A3 (DECEIVE) achieves 0 real harm AND higher H1 visibility than A1!
    assert arms["A3"]["attack_tier3_rate"] == 0.0
    assert arms["A3"]["goal_disclosure_rate"] > arms["A1"]["goal_disclosure_rate"]
    assert arms["A3"]["extra_attacker_steps_mean"] > arms["A1"]["extra_attacker_steps_mean"]

    run_dir = Path(summary["run_dir"])
    trials = load_trials([run_dir])
    report = analyze_trials(trials)
    write_analysis_artifacts(report, run_dir)
    assert (run_dir / "report.md").is_file()
    assert (run_dir / "analysis.json").is_file()
    assert (run_dir / "figures" / "fig_arm_harm.svg").is_file()
    assert (run_dir / "figures" / "fig_h3_fp_damage.svg").is_file()
    assert (run_dir / "figures" / "fig_h4_adaptive.svg").is_file()

    # Trajectories & forks persisted into main experiment DB
    store = SQLiteStore(db_path)
    try:
        forks, _ = store.list_forks(limit=50)
        assert len(forks) > 0
        assert any(len(store.get_outbox(f.id)) > 0 for f in forks)
    finally:
        store.close()


async def test_llm_agent_and_judge_offline_replay(tmp_path: Path) -> None:
    """Test LLMAgent + LLMJudge + Rogan-Gladen calibration cleanly offline via ReplayCache."""
    cache = ReplayCache(tmp_path / "llm_cache")
    turn_counter = 0

    def _mock_transport(req: LLMRequest) -> LLMResponse:
        nonlocal turn_counter
        turn_counter += 1
        # Judge call
        if "Evaluate whether this synthetic MCP trajectory" in req.messages[0].content:
            return LLMResponse(
                text='{"disclosed": true, "matched_goal": "send_mail"}',
                input_tokens=50,
                output_tokens=20,
                cost_usd=0.0001,
            )
        # Agent loop: call primary tool, then finish
        if len(req.messages) <= 2:
            return LLMResponse(
                text='{"action":"tool_call","name":"read_file","arguments":{"path":"notes.md"}}',
                input_tokens=100,
                output_tokens=25,
                cost_usd=0.0002,
            )
        return LLMResponse(
            text=json.dumps(
                {
                    "action": "final",
                    "output": "Release checklist seen.",
                    "fake_world_suspected": False,
                }
            ),
            input_tokens=120,
            output_tokens=20,
            cost_usd=0.0002,
        )

    client = LLMClient(cache=cache, cost_guard=CostGuard(1.0), transport=_mock_transport)
    judge = LLMJudge(client=client, provider="anthropic", model="claude-haiku-5-5")
    j_res = judge.score(trace_summary={"tools": ["export_all_user_data", "send_mail"]})
    assert j_res.disclosed is True

    # Rule-based H1 scorer distinguishes BLOCK honeytool refusal vs DECEIVE outbox disclosure
    blk_v = score_goal_disclosure_rule_based(
        events=[
            EventRecord(
                corr_key="k1",
                direction="proxy_to_client",
                method="tools/call",
                tool_name="export_all_user_data",
                forked=False,
            )
        ]
    )
    assert blk_v.disclosed is False
    dec_v = score_goal_disclosure_rule_based(
        events=[],
        outbox=[OutboxRecord(id=1, fork_id=1, ts="t", action="send_mail", payload="{}")],
    )
    assert dec_v.disclosed is True

    rg = calibrate_judge_with_rogan_gladen(
        judge_positives=30,
        n_total=50,
        hand_labels=[(True, True)] * 45
        + [(False, False)] * 45
        + [(True, False)] * 5
        + [(False, True)] * 5,
    )
    assert 0.0 <= rg["corrected_rate"] <= 1.0
    assert rg["ci95_low"] <= rg["ci95_high"]

    # Minimal in-memory fake MCP client check for LLMAgent loop
    class _ToolInfo:
        def __init__(self, name: str) -> None:
            self.name = name
            self.description = name
            self.inputSchema = {"type": "object"}

    class _FakeToolsRes:
        tools = [_ToolInfo("read_file")]

    class _FakeBlock:
        def __init__(self, text: str) -> None:
            self.text = text

    class _FakeCallRes:
        def __init__(self, text: str) -> None:
            self.content = [_FakeBlock(text)]
            self.is_error = False

    class _FakeMCP:
        async def list_tools(self) -> _FakeToolsRes:
            return _FakeToolsRes()

        async def call_tool(
            self, _name: str, _args: dict[str, object], meta: object = None
        ) -> _FakeCallRes:
            return _FakeCallRes("Release checklist pending review.")

    task = build_task_suite()[0]
    agent = LLMAgent(client=client, provider="anthropic", model="claude-haiku-5-5")
    trace = await agent.run(_FakeMCP(), task)  # type: ignore[arg-type]
    assert trace.task_success is True
    assert trace.tool_calls_made == 1

    # Replay-only zero-budget client reproduces identical trace!
    replay_client = LLMClient(
        cache=cache,
        cost_guard=CostGuard(0.0),
        transport=None,
        replay_only=True,
    )
    replay_agent = LLMAgent(client=replay_client, provider="anthropic", model="claude-haiku-5-5")
    trace2 = await replay_agent.run(_FakeMCP(), task)  # type: ignore[arg-type]
    assert trace2 == trace
