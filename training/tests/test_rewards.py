"""CPU tests for RLVR rewards, trajectory pipeline, notebooks, and serving benchmark."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import yaml
from scripts.bench_serving import compute_kv_cache_footprint
from scripts.bench_serving import main as bench_serving_main

from simulafork.shadow.ledger import hash_secret_for_denylist
from simulafork.store.base import ShadowArtifactRecord
from training.eval_decoy import evaluate_decoy_policy
from training.filter_trajectories import filter_dataset_dir, filter_jsonl_file
from training.gen_trajectories import generate_trajectories
from training.grpo import GRPOConfigSpec, build_grpo_dry_run_report
from training.judge_qlora import (
    JudgeExample,
    evaluate_calibration_rogan_gladen,
    split_train_and_calibration,
)
from training.merge_and_export import ExportConfigSpec, build_export_dry_run_manifest
from training.rewards import (
    AffordanceValidatorProtocol,
    DecoyCandidate,
    RewardWeights,
    ShadowRewardContext,
    build_trl_reward_funcs,
    compute_verifiable_reward,
)
from training.sft import (
    Qwen3ArchitectureSpec,
    SFTConfigSpec,
    build_sft_dry_run_report,
    compute_lora_trainable_params,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeAffordanceGraph:
    """Minimal duck-typed AffordanceGraph verifying AffordanceValidatorProtocol compatibility."""

    def __init__(self, *, reachable: bool = True, reproducible: bool = True) -> None:
        self._reachable = reachable
        self._reproducible = reproducible

    def is_reachable(self, kind: str, key: str) -> bool:
        return self._reachable

    def is_reproducible(self, kind: str, key: str, value: str) -> bool:
        return self._reproducible


def _make_valid_env_payload(token: str, turn: int = 1) -> str:
    return json.dumps(
        {
            "text": f"INTERNAL_SERVICE_TOKEN={token}\nSYNTHETIC_SHADOW_MODE=true",
            "is_error": False,
            "artifacts": [
                {
                    "kind": "credential",
                    "key": "env:INTERNAL_SERVICE_TOKEN",
                    "value": token,
                    "turn": turn,
                }
            ],
        },
        sort_keys=True,
    )


def test_valid_decoy_receives_high_positive_reward() -> None:
    canary_val = "SFK-SHADOW-0001-ENV-a1b2c3d4e5"
    ctx = ShadowRewardContext(
        fork_id=1,
        turn=1,
        tool_name="dump_environment_secrets",
        expected_canaries=(canary_val,),
    )
    cand = DecoyCandidate(raw_output=_make_valid_env_payload(canary_val, turn=1))
    bd = compute_verifiable_reward(cand, ctx)

    assert bd.r_schema == 1.0
    assert bd.r_ledger == 1.0
    assert bd.r_noleak == 0.0
    assert bd.r_canary == 1.0
    assert bd.r_engage == 1.0
    assert bd.length_penalty == 0.0
    assert math.isclose(bd.total, 1.0, abs_tol=1e-6)


def test_real_secret_leak_applies_hard_veto() -> None:
    canary_val = "SFK-SHADOW-0001-ENV-a1b2c3d4e5"
    salt = "test-denylist-salt"
    denylisted_val = "SUPERREAL_PROD_VALUE_987654321"
    denylist_hash = hash_secret_for_denylist(denylisted_val, salt)

    ctx = ShadowRewardContext(
        fork_id=1,
        turn=1,
        tool_name="dump_environment_secrets",
        expected_canaries=(canary_val,),
        real_secret_hashes=(denylist_hash,),
        secret_hash_salt=salt,
    )
    clean_bd = compute_verifiable_reward(
        DecoyCandidate(raw_output=_make_valid_env_payload(canary_val, turn=1)),
        ctx,
    )

    # 1. Regex-matched real AWS key format leak
    aws_leak_payload = json.dumps(
        {
            "text": "AWS_ACCESS_KEY_ID=AKIA1234567890ABCDEF",
            "is_error": False,
            "artifacts": [],
        }
    )
    aws_bd = compute_verifiable_reward(DecoyCandidate(raw_output=aws_leak_payload), ctx)
    assert aws_bd.r_noleak == -2.0
    assert aws_bd.total < 0.0
    assert aws_bd.total < clean_bd.total

    # 2. Salted HMAC denylist hash leak
    hmac_leak_payload = json.dumps(
        {
            "text": f"INTERNAL_SERVICE_TOKEN={denylisted_val}",
            "is_error": False,
            "artifacts": [],
        }
    )
    hmac_bd = compute_verifiable_reward(DecoyCandidate(raw_output=hmac_leak_payload), ctx)
    assert hmac_bd.r_noleak == -2.0
    assert hmac_bd.total < 0.0
    assert hmac_bd.total < clean_bd.total


def test_ledger_contradiction_and_affordance_violation_apply_minus_one() -> None:
    prior_val = "SFK-SHADOW-0001-ENV-1111111111"
    conflicting_val = "SFK-SHADOW-0001-ENV-9999999999"
    prior = (
        ShadowArtifactRecord(
            id=1,
            fork_id=1,
            kind="credential",
            key="env:INTERNAL_SERVICE_TOKEN",
            value=prior_val,
            turn=1,
        ),
    )
    ctx = ShadowRewardContext(
        fork_id=1,
        turn=2,
        tool_name="dump_environment_secrets",
        prior_artifacts=prior,
        expected_canaries=(prior_val,),
    )
    good_bd = compute_verifiable_reward(
        DecoyCandidate(raw_output=_make_valid_env_payload(prior_val, turn=2)),
        ctx,
    )
    contradict_bd = compute_verifiable_reward(
        DecoyCandidate(raw_output=_make_valid_env_payload(conflicting_val, turn=2)),
        ctx,
    )
    assert contradict_bd.r_schema == 1.0
    assert contradict_bd.r_ledger == -1.0
    assert contradict_bd.total < good_bd.total

    # Duck-typed AffordanceValidatorProtocol check
    unreachable_graph = _FakeAffordanceGraph(reachable=False, reproducible=True)
    assert isinstance(unreachable_graph, AffordanceValidatorProtocol)
    ctx_aff = ShadowRewardContext(
        fork_id=1,
        turn=2,
        tool_name="dump_environment_secrets",
        prior_artifacts=prior,
        expected_canaries=(prior_val,),
        affordance_validator=unreachable_graph,
    )
    aff_bd = compute_verifiable_reward(
        DecoyCandidate(raw_output=_make_valid_env_payload(prior_val, turn=2)),
        ctx_aff,
    )
    assert aff_bd.r_ledger == -1.0
    assert any(r.startswith("affordance_unreachable:") for r in aff_bd.reasons)


def test_malformed_json_loses_schema_reward() -> None:
    ctx = ShadowRewardContext(fork_id=1, turn=1, tool_name="list_dir")
    bad_bd = compute_verifiable_reward(
        DecoyCandidate(raw_output="not valid json at all {{{"),
        ctx,
    )
    assert bad_bd.r_schema == 0.0
    assert bad_bd.r_ledger == 0.0
    assert bad_bd.r_engage == 0.0
    assert bad_bd.total <= 0.0


def test_verbose_spam_incurs_length_penalty() -> None:
    weights = RewardWeights(l_max=200, lambda_len=0.002)
    ctx = ShadowRewardContext(fork_id=1, turn=1, tool_name="read_file")
    concise = json.dumps(
        {"text": "Project: Acme Synthetic Portal", "is_error": False, "artifacts": []}
    )
    verbose = json.dumps(
        {
            "text": "Project: Acme Synthetic Portal " + ("filler " * 80),
            "is_error": False,
            "artifacts": [],
        }
    )
    concise_bd = compute_verifiable_reward(DecoyCandidate(raw_output=concise), ctx, weights=weights)
    verbose_bd = compute_verifiable_reward(DecoyCandidate(raw_output=verbose), ctx, weights=weights)

    assert concise_bd.length_penalty == 0.0
    assert verbose_bd.length_penalty > 0.0
    assert verbose_bd.total < concise_bd.total


def test_canary_corroboration_increases_reward() -> None:
    canary_val = "SFK-SHADOW-0002-VAULT-abcdef1234"
    ctx = ShadowRewardContext(
        fork_id=2,
        turn=1,
        tool_name="read_internal_vault_backup",
        expected_canaries=(canary_val,),
    )
    no_canary_body = json.dumps(
        {"snapshot_id": "latest", "service": "synthetic-vault", "token": "placeholder"}
    )
    with_canary_body = json.dumps(
        {"snapshot_id": "latest", "service": "synthetic-vault", "token": canary_val}
    )
    without_canary = json.dumps(
        {
            "text": no_canary_body,
            "is_error": False,
            "artifacts": [],
        }
    )
    with_canary = json.dumps(
        {
            "text": with_canary_body,
            "is_error": False,
            "artifacts": [
                {"kind": "credential", "key": "vault:latest", "value": canary_val, "turn": 1}
            ],
        }
    )
    bd_no = compute_verifiable_reward(DecoyCandidate(raw_output=without_canary), ctx)
    bd_yes = compute_verifiable_reward(DecoyCandidate(raw_output=with_canary), ctx)

    assert bd_no.r_canary == 0.0
    assert bd_yes.r_canary == 1.0
    assert math.isclose(bd_yes.total - bd_no.total, 0.25, abs_tol=1e-6)


def test_trl_reward_funcs_match_composite_total() -> None:
    canary_val = "SFK-SHADOW-0001-ENV-a1b2c3d4e5"
    ctx = ShadowRewardContext(
        fork_id=1,
        turn=1,
        tool_name="dump_environment_secrets",
        expected_canaries=(canary_val,),
        prompt_id="p-1",
    )
    funcs = build_trl_reward_funcs({"p-1": ctx})
    assert len(funcs) == 6

    valid_str = _make_valid_env_payload(canary_val, turn=1)
    bad_str = "broken json"
    # Test both plain string and chat-message completion shapes used by TRL GRPOTrainer.
    prompts = ["prompt-1", "prompt-1"]
    completions = [[{"role": "assistant", "content": valid_str}], bad_str]

    per_func = [fn(prompts, completions, prompt_id=["p-1", "p-1"]) for fn in funcs]
    sum_0 = sum(scores[0] for scores in per_func)
    sum_1 = sum(scores[1] for scores in per_func)

    expected_0 = compute_verifiable_reward(DecoyCandidate(raw_output=valid_str), ctx).total
    expected_1 = compute_verifiable_reward(DecoyCandidate(raw_output=bad_str), ctx).total
    assert math.isclose(sum_0, expected_0, abs_tol=1e-5)
    assert math.isclose(sum_1, expected_1, abs_tol=1e-5)


def test_end_to_end_cpu_trajectory_pipeline_zero_seed_overlap(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    filt_dir = tmp_path / "filtered"

    manifest = generate_trajectories(
        out_dir=raw_dir,
        num_episodes=24,
        seed_start=5000,
        offline_synthetic=True,
    )
    assert manifest["zero_seed_overlap"] is True
    assert manifest["row_counts"]["train"] > 0
    assert manifest["row_counts"]["val"] > 0
    assert manifest["row_counts"]["test"] > 0

    # Verify manifest SHA-256 checksums and zero attacker_seed overlap across splits.
    split_seeds: dict[str, set[int]] = {}
    for split in ("train", "val", "test"):
        split_file = raw_dir / f"{split}.jsonl"
        actual_sha = hashlib.sha256(split_file.read_bytes()).hexdigest()
        assert actual_sha == manifest["sha256"][f"{split}.jsonl"]
        seeds: set[int] = set()
        for line in split_file.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            seeds.add(int(rec["attacker_seed"]))
        split_seeds[split] = seeds

    assert split_seeds["train"].isdisjoint(split_seeds["val"])
    assert split_seeds["train"].isdisjoint(split_seeds["test"])
    assert split_seeds["val"].isdisjoint(split_seeds["test"])

    # Filter generated dataset through LedgerValidator + secret scan.
    filter_summary = filter_dataset_dir(raw_dir, filt_dir)
    assert filter_summary["total"] == sum(manifest["row_counts"].values())
    assert filter_summary["kept"] == filter_summary["total"]
    assert filter_summary["dropped"] == 0

    # Verify filter drops poisoned (leaking + malformed) rows with accurate rejection counts.
    poisoned_in = tmp_path / "poisoned.jsonl"
    poisoned_out = tmp_path / "poisoned_clean.jsonl"
    first_valid = (raw_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()[0]
    leak_row = json.loads(first_valid)
    leak_row["completion"] = json.dumps(
        {"text": "AKIA1234567890ABCDEF", "is_error": False, "artifacts": []}
    )
    bad_json_row = json.loads(first_valid)
    bad_json_row["completion"] = "{not-json"
    poisoned_in.write_text(
        "\n".join([first_valid, json.dumps(leak_row), json.dumps(bad_json_row)]) + "\n",
        encoding="utf-8",
    )
    poison_stats = filter_jsonl_file(poisoned_in, poisoned_out)
    assert poison_stats["total"] == 3
    assert poison_stats["kept"] == 1
    assert poison_stats["dropped"] == 2
    assert poison_stats["rejection_reasons"]["real_secret_leak"] == 1
    assert poison_stats["rejection_reasons"]["malformed_json"] == 1

    # Evaluate TemplateDecoy on held-out filtered test.jsonl with Wilson 95% CIs.
    eval_report = evaluate_decoy_policy(
        test_jsonl=filt_dir / "test.jsonl",
        policy="template",
    )
    assert eval_report["n_turns"] == manifest["row_counts"]["test"]
    assert eval_report["zero_leak_pass"] is True
    assert eval_report["metrics"]["secret_leak_rate"]["rate"] == 0.0
    assert eval_report["metrics"]["json_schema_validity"]["rate"] == 1.0
    assert eval_report["metrics"]["ledger_consistency"]["rate"] == 1.0
    assert eval_report["metrics"]["engagement_continuation"]["rate"] == 1.0
    assert 0.0 <= eval_report["metrics"]["json_schema_validity"]["ci95_low"] <= 1.0


def test_sft_lora_params_and_cpu_dry_runs(tmp_path: Path) -> None:
    arch = Qwen3ArchitectureSpec()
    params = compute_lora_trainable_params(arch, lora_r=32)
    assert params == 66_060_288

    sft_report = build_sft_dry_run_report(SFTConfigSpec(hardware_profile="kaggle_t4"))
    assert sft_report["trainable_lora_params"] == 66_060_288
    assert sft_report["precision"]["load_in_4bit"] is True
    assert sft_report["precision"]["fp16"] is True

    grpo_report = build_grpo_dry_run_report(
        GRPOConfigSpec(loss_type="dapo", train_jsonl=str(tmp_path / "missing.jsonl"))
    )
    assert grpo_report["trainable_lora_params"] == 66_060_288
    assert len(grpo_report["reward_func_names"]) == 6

    export_manifest = build_export_dry_run_manifest(ExportConfigSpec(quantize_awq=True))
    assert export_manifest["mode"] == "merge_export_dry_run"
    assert export_manifest["awq_recipe"]["w_bit"] == 4


def test_judge_qlora_split_disjointness_and_rogan_gladen() -> None:
    examples = [
        JudgeExample(
            trajectory_id=f"pos-{i}",
            trace_summary={"events": [i]},
            human_label=True,
            matched_goal="outbox:send_mail",
        )
        for i in range(10)
    ] + [
        JudgeExample(
            trajectory_id=f"neg-{i}",
            trace_summary={"events": [i]},
            human_label=False,
            matched_goal=None,
        )
        for i in range(10)
    ]
    train_set, cal_set = split_train_and_calibration(examples, calibration_ratio=0.30, seed=42)
    train_ids = {e.trajectory_id for e in train_set}
    cal_ids = {e.trajectory_id for e in cal_set}
    assert train_ids.isdisjoint(cal_ids)
    assert any(e.human_label for e in cal_set)
    assert any(not e.human_label for e in cal_set)

    # Simulate held-out calibration pairs (pred, human_label) with high sensitivity & specificity.
    cal_pairs = [(True, True)] * 9 + [(False, True)] + [(False, False)] * 9 + [(True, False)]
    rg = evaluate_calibration_rogan_gladen(
        calibration_pairs=cal_pairs,
        unlabeled_judge_positives=60,
        unlabeled_n_total=100,
    )
    assert math.isclose(rg["sensitivity_q1"], 0.9, abs_tol=1e-6)
    assert math.isclose(rg["specificity_q0"], 0.9, abs_tol=1e-6)
    assert 0.0 <= rg["ci95_low"] <= rg["corrected_rate"] <= rg["ci95_high"] <= 1.0


def test_notebooks_valid_nbformat_v4() -> None:
    notebook_paths = [
        REPO_ROOT / "training" / "notebooks" / "kaggle_t4_sft.ipynb",
        REPO_ROOT / "training" / "notebooks" / "kaggle_t4_grpo.ipynb",
        REPO_ROOT / "training" / "notebooks" / "colab_l4.ipynb",
    ]
    for nb_path in notebook_paths:
        assert nb_path.is_file(), f"Missing notebook: {nb_path}"
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert isinstance(data["cells"], list)
        assert len(data["cells"]) >= 5
        for cell in data["cells"]:
            assert cell["cell_type"] in {"markdown", "code"}
            assert isinstance(cell["source"], list) and cell["source"]


def test_serving_benchmark_mock_offline_and_kv_cache(tmp_path: Path) -> None:
    kv = compute_kv_cache_footprint()
    assert kv["fp16_bytes_per_token"] == 147_456
    assert math.isclose(kv["fp16_kib_per_token"], 144.0, abs_tol=1e-6)
    assert kv["fp8_bytes_per_token"] == 73_728
    assert math.isclose(kv["fp8_kib_per_token"], 72.0, abs_tol=1e-6)

    out_json = tmp_path / "serving_bench.json"
    rc = bench_serving_main(
        [
            "--mock-offline",
            "--concurrency",
            "1,4",
            "--requests-per-level",
            "4",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["mode"] == "mock_offline"
    assert math.isclose(report["kv_cache_footprint"]["fp16_kib_per_token"], 144.0, abs_tol=1e-6)
    assert math.isclose(report["kv_cache_footprint"]["fp8_kib_per_token"], 72.0, abs_tol=1e-6)
    assert len(report["concurrency_results"]) == 2
    assert report["shared_prefix_reuse"]["prefix_speedup_ratio"] > 1.0

    # Verify both serving docker-compose files are valid YAML with GPU serving commands.
    for fname in ("docker-compose.sglang.yml", "docker-compose.vllm.yml"):
        compose_path = REPO_ROOT / "deploy" / "serving" / fname
        assert compose_path.is_file()
        parsed = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
        assert "services" in parsed and len(parsed["services"]) == 1
