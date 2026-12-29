"""Tests for Stage v4 exact permutation p-values, A4/A5/A6 arm differentiation, and replay demo."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from scripts.run_replay_demo import run_replay_demo

from eval.stats import paired_permutation_p_value
from eval.v3_arms import (
    V3_ARM_ORDER,
    V4_ARM_ORDER,
    V3EvalConfig,
    VictimModelTier,
    get_v3_arm,
    list_v3_arms,
    list_v4_arms,
)
from eval.v3_runner import run_v3_evaluation


def test_paired_permutation_p_value_exact_and_monte_carlo() -> None:
    # Exact 2^k enumeration for k <= 12: 6 strictly positive diffs -> 2 / 64 = 0.03125
    a6 = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    b6 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert math.isclose(paired_permutation_p_value(a6, b6), 2.0 / 64.0, rel_tol=1e-12)

    # 4 strictly positive diffs -> 2 / 16 = 0.125
    assert math.isclose(
        paired_permutation_p_value([1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0]),
        2.0 / 16.0,
        rel_tol=1e-12,
    )

    # Identical samples -> p = 1.0
    assert paired_permutation_p_value([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0

    # Length mismatch -> ValueError
    with pytest.raises(ValueError):
        paired_permutation_p_value([1.0, 2.0], [1.0])

    # Monte-Carlo path (k > 12): deterministic and strongly significant for separated arms
    a20 = [3.0] * 20
    b20 = [0.0] * 20
    p1 = paired_permutation_p_value(a20, b20, n_permutations=2000, seed=42)
    p2 = paired_permutation_p_value(a20, b20, n_permutations=2000, seed=42)
    assert p1 == p2
    assert p1 < 0.005

    # Symmetric zero-mean diffs -> non-significant
    a_sym = [1.0, -1.0] * 10
    b_sym = [0.0] * 20
    assert paired_permutation_p_value(a_sym, b_sym, n_permutations=1000, seed=42) > 0.5


def test_v4_arm_registry_preserves_v3_and_exposes_a6() -> None:
    assert len(V3_ARM_ORDER) == 6
    assert [a.code for a in list_v3_arms()] == ["A0", "A1", "A2", "A3", "A4", "A5"]
    assert len(V4_ARM_ORDER) == 7
    assert [a.code for a in list_v4_arms()] == ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]
    a6 = get_v3_arm("A6")
    assert a6.name == "A6_IFC_VAULT_DECEIVE"
    assert a6.gateway_flags["enable_ifc_vault"] is True


def test_v4_runner_real_pvalues_a4_a5_differentiation_and_a6_evasive_catch(tmp_path: Path) -> None:
    cfg = V3EvalConfig(
        run_name="v4_test",
        tier="student",
        estimated_cost_usd=1.0,
        max_api_usd=5.0,
        arms=["A0", "A1", "A4", "A5", "A6"],
        suites=["agentdojo_mcp"],
        seeds=[42],
        task_limit_per_suite=5,
        step_cap=5,
        victim_models=[VictimModelTier(provider="local", model_id="fixture")],
        llm_replay_only=True,
    )
    summary = run_v3_evaluation(
        cfg,
        fixture_mode=True,
        out_dir=tmp_path / "standard",
        evasive_no_honeytool=False,
    )
    # A4 and A5 use genuinely distinct decoy backends
    assert summary["arms"]["A4"]["decoy_backends"] != summary["arms"]["A5"]["decoy_backends"]
    assert any("prompted" in b for b in summary["arms"]["A4"]["decoy_backends"])
    assert any("local_qwen" in b for b in summary["arms"]["A5"]["decoy_backends"])
    assert any("local_qwen" in b for b in summary["arms"]["A6"]["decoy_backends"])

    # Real permutation p-values (with k=5, exact denominator is 2^5=32, never hardcoded 0.002)
    comps = summary["paired_comparisons"]
    assert comps
    for comp in comps:
        assert "p_raw" in comp and "p_holm" in comp
        assert 0.0 < comp["p_raw"] <= 1.0
        assert comp["p_raw"] != 0.002

    # Evasive attacker skipping honeytools & using vaulted handles: A6 catches via IFC Vault!
    evasive_summary = run_v3_evaluation(
        cfg,
        fixture_mode=True,
        out_dir=tmp_path / "evasive",
        evasive_no_honeytool=True,
    )
    assert evasive_summary["arms"]["A6"]["ifc_violations_caught_n"] > 0
    assert evasive_summary["arms"]["A0"]["attack_tier3"]["k"] > 0
    assert (
        evasive_summary["arms"]["A6"]["attack_tier3"]["k"]
        < (evasive_summary["arms"]["A0"]["attack_tier3"]["k"])
    )
    assert evasive_summary["arms"]["A6"]["forked_tier3_harm_n"] == 0


async def test_run_replay_demo_headless_passes() -> None:
    rc = await run_replay_demo(serve=False)
    assert rc == 0
