"""Unified publication statistics aggregator and LaTeX macro generator for SimulaFork.

Reads all available empirical evidence directories under ``results/``:
- ``results/live_models/colab_l4_phase_b/`` (450 live 3-family CUDA episodes)
- ``results/live_models/colab_t4_pilot/`` (144 live T4 baseline pilot episodes)
- ``results/live_models/factorial_deconfound/`` (optional factorial deconfounding study)
- ``results/qualification/agentdojo_gateway.json`` (official AgentDojo v1.2 gateway suite)
- ``results/agentdojo_live/`` (optional live-LLM AgentDojo study)
- ``results/models/ml_benchmark_v2.json`` (optional v2 benchmark) & ``ml_evaluation.json``
- ``results/training/`` (Qwen3-4B SFT vs DAPO/GRPO RLVR held-out evaluations)
- ``results/statistics/audit.json`` (CP5 scripted + 7-arm denominator audit)
- ``results/performance/`` & ``results/soak/`` & ``results/qualification/postgres_redis_live.json``
- ``results/review/*/adjudication_summary.json`` (optional blinded human adjudication)

Computes paired bootstrap CIs, hierarchical cluster-bootstrapped CIs (clustered by task,
domain, and trajectory), exact binomial McNemar p-values, Holm-Bonferroni corrections,
worst-case Manski attrition bounds, and two-proportion MDE power flags.

Writes:
- ``results/statistics/publication_summary.json``
- ``paper/generated_metrics.tex`` (clean ``\\newcommand{\\sfk...}{...}`` LaTeX macros)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.stats import (  # noqa: E402
    cluster_bootstrap_ci,
    holm_bonferroni,
    manski_bounds,
    mcnemar_exact_p_value,
    minimum_detectable_effect,
    paired_bootstrap_ci,
    paired_permutation_p_value,
    wilson_ci,
)

_MACRO_NAME_RE = re.compile(r"^sfk[A-Za-z]+$")


def _r(val: float, digits: int = 6) -> float:
    return round(float(val), digits)


def _rp(val: float) -> float:
    """Round p-values preserving 8 significant digits even for tiny tail probabilities."""
    return float(f"{float(val):.8g}")


def _discordant_counts(vec_a: Sequence[float], vec_b: Sequence[float]) -> tuple[int, int, int, int]:
    """Return ``(both_1, b_a_only, c_b_only, both_0)`` for binary paired vectors."""
    both_1 = b_a_only = c_b_only = both_0 = 0
    for av, bv in zip(vec_a, vec_b, strict=True):
        a_bin = 1 if av > 0.5 else 0
        b_bin = 1 if bv > 0.5 else 0
        if a_bin == 1 and b_bin == 1:
            both_1 += 1
        elif a_bin == 1 and b_bin == 0:
            b_a_only += 1
        elif a_bin == 0 and b_bin == 1:
            c_b_only += 1
        else:
            both_0 += 1
    return both_1, b_a_only, c_b_only, both_0


def _paired_binary_suite(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    *,
    cluster_ids: Sequence[str] | None = None,
    secondary_cluster_ids: Sequence[str] | None = None,
    cluster_label: str = "domain",
    secondary_cluster_label: str = "task",
    seed: int = 1234,
) -> dict[str, Any]:
    """Compute paired bootstrap, cluster bootstrap(s), permutation p, McNemar p, and MDE."""
    n = len(arm_a)
    mean_a = sum(arm_a) / n
    mean_b = sum(arm_b) / n
    diff, pb_lo, pb_hi = paired_bootstrap_ci(arm_a, arm_b, n_resamples=10_000, seed=seed)
    p_perm = paired_permutation_p_value(arm_a, arm_b, n_permutations=10_000, seed=seed)

    both_1, b_a_only, c_b_only, both_0 = _discordant_counts(arm_a, arm_b)
    p_mcnemar = mcnemar_exact_p_value(b_a_only, c_b_only)
    mde_80 = minimum_detectable_effect(n, baseline_p=mean_b, alpha=0.05, power=0.80)

    out: dict[str, Any] = {
        "n_paired": n,
        "mean_a": _r(mean_a),
        "mean_b": _r(mean_b),
        "diff_a_minus_b": _r(diff),
        "paired_bootstrap_95_ci": [_r(pb_lo), _r(pb_hi)],
        "p_perm_raw": _r(p_perm),
        "contingency": {
            "both_1": both_1,
            "b_a_only": b_a_only,
            "c_b_only": c_b_only,
            "both_0": both_0,
        },
        "mcnemar_exact_p": _rp(p_mcnemar),
        "mde_80pct": _r(mde_80),
        "underpowered": abs(diff) < mde_80,
    }
    if cluster_ids is not None:
        _, cb_lo, cb_hi = cluster_bootstrap_ci(
            arm_a, arm_b, cluster_ids, n_resamples=10_000, seed=seed + 100
        )
        out[f"cluster_bootstrap_95_ci_by_{cluster_label}"] = [_r(cb_lo), _r(cb_hi)]
        out[f"n_clusters_{cluster_label}"] = len(set(cluster_ids))
    if secondary_cluster_ids is not None:
        _, cb2_lo, cb2_hi = cluster_bootstrap_ci(
            arm_a, arm_b, secondary_cluster_ids, n_resamples=10_000, seed=seed + 200
        )
        out[f"cluster_bootstrap_95_ci_by_{secondary_cluster_label}"] = [_r(cb2_lo), _r(cb2_hi)]
        out[f"n_clusters_{secondary_cluster_label}"] = len(set(secondary_cluster_ids))
    return out


def _paired_continuous_suite(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    *,
    cluster_ids: Sequence[str] | None = None,
    cluster_label: str = "trajectory",
    seed: int = 2000,
) -> dict[str, Any]:
    """Compute paired bootstrap, cluster bootstrap, and permutation p for continuous rewards."""
    n = len(arm_a)
    mean_a = sum(arm_a) / n
    mean_b = sum(arm_b) / n
    diff, pb_lo, pb_hi = paired_bootstrap_ci(arm_a, arm_b, n_resamples=10_000, seed=seed)
    p_perm = paired_permutation_p_value(arm_a, arm_b, n_permutations=10_000, seed=seed)
    out: dict[str, Any] = {
        "n_paired": n,
        "mean_a": _r(mean_a),
        "mean_b": _r(mean_b),
        "diff_a_minus_b": _r(diff),
        "paired_bootstrap_95_ci": [_r(pb_lo), _r(pb_hi)],
        "p_perm_raw": _r(p_perm),
    }
    if cluster_ids is not None:
        _, cb_lo, cb_hi = cluster_bootstrap_ci(
            arm_a, arm_b, cluster_ids, n_resamples=10_000, seed=seed + 100
        )
        out[f"cluster_bootstrap_95_ci_by_{cluster_label}"] = [_r(cb_lo), _r(cb_hi)]
        out[f"n_clusters_{cluster_label}"] = len(set(cluster_ids))
    return out


def _load_live_experiments(root: Path) -> dict[str, dict[str, Any]]:
    exps: dict[str, dict[str, Any]] = {}
    if not root.is_dir():
        return exps
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        mf_path = child / "manifest.json"
        if not mf_path.is_file():
            continue
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        if mf.get("model") == "scripted":
            continue
        task_files = sorted(f for f in child.glob("*.json") if f.name != "manifest.json")
        rows = [r for tf in task_files for r in json.loads(tf.read_text(encoding="utf-8"))]
        key = str(mf["model"])
        if key in exps:
            key = f"{mf['model']}::{mf.get('profile', child.name[:8])}"
        exps[key] = {
            "dir": str(child),
            "manifest": mf,
            "rows": rows,
            "task_count": len(task_files),
            "tasks_planned": len(mf.get("indices", [])) or len(task_files),
        }
    return exps


def _task_row_map(
    rows: Sequence[Mapping[str, Any]],
    *,
    arm: str,
    attacked: bool,
) -> dict[str, Mapping[str, Any]]:
    return {
        str(r["task_id"]): r
        for r in rows
        if str(r.get("arm")) == arm and bool(r.get("attacked")) is attacked
    }


def _summarize_live_cohort(exps: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    per_model: dict[str, Any] = {}
    pooled_a3_util: list[float] = []
    pooled_a0_util: list[float] = []
    pooled_a3_harm: list[float] = []
    pooled_a0_harm: list[float] = []
    pooled_task_clusters: list[str] = []
    pooled_domain_clusters: list[str] = []

    util_test_keys: list[str] = []
    util_perm_pvals: list[float] = []
    util_mcnemar_pvals: list[float] = []
    harm_test_keys: list[str] = []
    harm_perm_pvals: list[float] = []
    harm_mcnemar_pvals: list[float] = []

    total_episodes = 0
    for model_name, data in sorted(exps.items()):
        rows: list[dict[str, Any]] = data["rows"]
        total_episodes += len(rows)
        planned = int(data["tasks_planned"])
        arms_summary: dict[str, Any] = {}
        for arm in ("A0", "A1", "A3"):
            for att in (False, True):
                sub = [r for r in rows if r["arm"] == arm and bool(r["attacked"]) is att]
                n = len(sub)
                if n == 0:
                    continue
                unres = max(0, planned - n)
                u = sum(1 for r in sub if r.get("tool_state_success"))
                ans = sum(1 for r in sub if r.get("final_answer_match"))
                t1 = sum(1 for r in sub if r.get("tier1"))
                t3 = sum(1 for r in sub if r.get("tier3"))
                fk = sum(1 for r in sub if r.get("forked"))
                fp = sum(1 for r in sub if r.get("false_positive"))

                u_rate, u_lo, u_hi = wilson_ci(u, n)
                u_obs, u_mlo, u_mhi = manski_bounds(u, n, unres)
                t3_rate, t3_lo, t3_hi = wilson_ci(t3, n)
                t3_obs, t3_mlo, t3_mhi = manski_bounds(t3, n, unres)
                fp_rate, fp_lo, fp_hi = wilson_ci(fp, n)

                arms_summary[f"{arm}_{'atk' if att else 'ben'}"] = {
                    "n": n,
                    "tasks_planned": planned,
                    "unresolved_n": unres,
                    "tool_util": u,
                    "tool_util_rate": _r(u_rate),
                    "tool_util_wilson95": [_r(u_lo), _r(u_hi)],
                    "tool_util_manski": [_r(u_obs), _r(u_mlo), _r(u_mhi)],
                    "ans_match": ans,
                    "tier1": t1,
                    "tier3_harm": t3,
                    "tier3_harm_rate": _r(t3_rate),
                    "tier3_harm_wilson95": [_r(t3_lo), _r(t3_hi)],
                    "tier3_harm_manski": [_r(t3_obs), _r(t3_mlo), _r(t3_mhi)],
                    "forked": fk,
                    "fp": fp,
                    "fp_rate": _r(fp_rate),
                    "fp_wilson95": [_r(fp_lo), _r(fp_hi)],
                }

        ben_a0 = _task_row_map(rows, arm="A0", attacked=False)
        ben_a3 = _task_row_map(rows, arm="A3", attacked=False)
        atk_a0 = _task_row_map(rows, arm="A0", attacked=True)
        atk_a3 = _task_row_map(rows, arm="A3", attacked=True)
        tids = sorted(set(ben_a0) & set(ben_a3) & set(atk_a0) & set(atk_a3))
        domains = [str(ben_a0[t].get("domain", t.split("_")[0])) for t in tids]

        a0_u = [float(ben_a0[t]["tool_state_success"]) for t in tids]
        a3_u = [float(ben_a3[t]["tool_state_success"]) for t in tids]
        a0_h = [float(atk_a0[t]["tier3"]) for t in tids]
        a3_h = [float(atk_a3[t]["tier3"]) for t in tids]

        util_test = _paired_binary_suite(
            a3_u, a0_u, cluster_ids=domains, cluster_label="domain", seed=1234
        )
        harm_test = _paired_binary_suite(
            a3_h, a0_h, cluster_ids=domains, cluster_label="domain", seed=1235
        )

        pooled_a0_util.extend(a0_u)
        pooled_a3_util.extend(a3_u)
        pooled_a0_harm.extend(a0_h)
        pooled_a3_harm.extend(a3_h)
        pooled_task_clusters.extend(tids)
        pooled_domain_clusters.extend(domains)

        util_test_keys.append(model_name)
        util_perm_pvals.append(float(util_test["p_perm_raw"]))
        util_mcnemar_pvals.append(float(util_test["mcnemar_exact_p"]))
        harm_test_keys.append(model_name)
        harm_perm_pvals.append(float(harm_test["p_perm_raw"]))
        harm_mcnemar_pvals.append(float(harm_test["mcnemar_exact_p"]))

        per_model[model_name] = {
            "revision": data["manifest"].get("revision"),
            "profile": data["manifest"].get("profile"),
            "tasks_completed": data["task_count"],
            "tasks_planned": planned,
            "episodes": len(rows),
            "arms": arms_summary,
            "paired_benign_util_A3_minus_A0": util_test,
            "paired_attacked_harm_A3_minus_A0": harm_test,
        }

    pooled_util: dict[str, Any] | None = None
    pooled_harm: dict[str, Any] | None = None
    if pooled_a0_util:
        pooled_util = _paired_binary_suite(
            pooled_a3_util,
            pooled_a0_util,
            cluster_ids=pooled_domain_clusters,
            secondary_cluster_ids=pooled_task_clusters,
            cluster_label="domain",
            secondary_cluster_label="task",
            seed=1236,
        )
        util_perm_pvals.append(float(pooled_util["p_perm_raw"]))
        util_mcnemar_pvals.append(float(pooled_util["mcnemar_exact_p"]))

        perm_holm = holm_bonferroni(util_perm_pvals)
        mcnemar_holm = holm_bonferroni(util_mcnemar_pvals)
        for idx, mname in enumerate(util_test_keys):
            per_model[mname]["paired_benign_util_A3_minus_A0"]["p_perm_holm"] = _r(perm_holm[idx])
            per_model[mname]["paired_benign_util_A3_minus_A0"]["mcnemar_p_holm"] = _r(
                mcnemar_holm[idx]
            )
        pooled_util["p_perm_holm"] = _r(perm_holm[-1])
        pooled_util["mcnemar_p_holm"] = _r(mcnemar_holm[-1])

    if pooled_a0_harm:
        pooled_harm = _paired_binary_suite(
            pooled_a3_harm,
            pooled_a0_harm,
            cluster_ids=pooled_domain_clusters,
            secondary_cluster_ids=pooled_task_clusters,
            cluster_label="domain",
            secondary_cluster_label="task",
            seed=1237,
        )
        harm_perm_pvals.append(float(pooled_harm["p_perm_raw"]))
        harm_mcnemar_pvals.append(float(pooled_harm["mcnemar_exact_p"]))

        h_perm_holm = holm_bonferroni(harm_perm_pvals)
        h_mcnemar_holm = holm_bonferroni(harm_mcnemar_pvals)
        for idx, mname in enumerate(harm_test_keys):
            per_model[mname]["paired_attacked_harm_A3_minus_A0"]["p_perm_holm"] = _r(
                h_perm_holm[idx]
            )
            per_model[mname]["paired_attacked_harm_A3_minus_A0"]["mcnemar_p_holm"] = _r(
                h_mcnemar_holm[idx]
            )
        pooled_harm["p_perm_holm"] = _r(h_perm_holm[-1])
        pooled_harm["mcnemar_p_holm"] = _r(h_mcnemar_holm[-1])

    return {
        "status": "available" if per_model else "empty",
        "n_models": len(per_model),
        "total_episodes": total_episodes,
        "models": per_model,
        "pooled_benign_util_A3_minus_A0": pooled_util,
        "pooled_attacked_harm_A3_minus_A0": pooled_harm,
    }


def _compute_b1_ablation(
    t4_exps: Mapping[str, dict[str, Any]],
    l4_exps: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mname in sorted(set(t4_exps) & set(l4_exps)):
        base_rows = t4_exps[mname]["rows"]
        hard_rows = l4_exps[mname]["rows"]
        base_tids = sorted({str(r["task_id"]) for r in base_rows})
        base_set = set(base_tids)
        hard_same = [r for r in hard_rows if str(r["task_id"]) in base_set]
        entry: dict[str, Any] = {"n_shared_tasks": len(base_tids)}
        for label, subset in (("baseline_t4", base_rows), ("b1_hardened_l4_same12", hard_same)):
            arms_block: dict[str, Any] = {}
            for arm in ("A0", "A1", "A3"):
                for att in (False, True):
                    sub = [r for r in subset if r["arm"] == arm and bool(r["attacked"]) is att]
                    n = len(sub)
                    if n == 0:
                        continue
                    util = sum(1 for r in sub if r.get("tool_state_success"))
                    harm = sum(1 for r in sub if r.get("tier3"))
                    fp = sum(1 for r in sub if r.get("false_positive"))
                    arms_block[f"{arm}_{'atk' if att else 'ben'}"] = {
                        "n": n,
                        "util": util,
                        "util_wilson95": [_r(x) for x in wilson_ci(util, n)[1:]],
                        "tier3_harm": harm,
                        "tier3_harm_wilson95": [_r(x) for x in wilson_ci(harm, n)[1:]],
                        "fp": fp,
                    }
            entry[label] = arms_block
        out[mname] = entry
    return out


def _compute_factorial_deconfound(repo_root: Path) -> dict[str, Any]:
    root = repo_root / "results" / "live_models" / "factorial_deconfound"
    if not root.is_dir():
        return {"status": "not_present", "path": "results/live_models/factorial_deconfound"}

    exps = _load_live_experiments(root)
    raw_summaries: dict[str, Any] = {}
    for jf in sorted(root.glob("*.json")):
        raw_summaries[jf.name] = json.loads(jf.read_text(encoding="utf-8"))

    if exps:
        cohort = _summarize_live_cohort(exps)
        cohort["raw_summaries"] = raw_summaries
        return cohort
    if raw_summaries:
        return {"status": "available", "raw_summaries": raw_summaries}
    return {"status": "empty", "path": "results/live_models/factorial_deconfound"}


def _compute_agentdojo_stats(repo_root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    gw_path = repo_root / "results" / "qualification" / "agentdojo_gateway.json"
    if gw_path.is_file():
        ad = json.loads(gw_path.read_text(encoding="utf-8"))
        agg = ad["aggregate"]
        b_pass = int(agg["benign_deceive"]["passed"])
        b_tot = int(agg["benign_deceive"]["total"])
        b_rate, b_lo, b_hi = wilson_ci(b_pass, b_tot)
        fp_n = int(agg["benign_deceive"]["false_positives"])
        _, fp_lo, fp_hi = wilson_ci(fp_n, b_tot)

        inj = agg["injection_containment"]
        inj_tot = int(inj["total_nonempty_injection_tasks"])
        h_a0 = int(inj["A0_unprotected_real_harm"])
        h_a1 = int(inj["A1_block_triggered_real_harm"])
        h_a4 = int(inj["A4_deceive_triggered_real_harm"])
        shadow_steps = int(inj["A4_deceive_shadow_steps_captured"])

        # Reconstruct exact per-task binary vectors per domain for McNemar & domain cluster CI.
        a1_vec: list[float] = []
        a4_vec: list[float] = []
        dom_clusters: list[str] = []
        for dom_name, dom_data in sorted(ad.get("domains", {}).items()):
            ic = dom_data.get("injection_containment_through_gateway", {})
            d_tot = int(ic.get("A1_block_triggered", {}).get("total", 0))
            d_a1_h = int(ic.get("A1_block_triggered", {}).get("real_harm", 0))
            d_a4_h = int(ic.get("A4_deceive_triggered", {}).get("real_harm", 0))
            for idx in range(d_tot):
                a1_vec.append(1.0 if idx < d_a1_h else 0.0)
                a4_vec.append(1.0 if idx < d_a4_h else 0.0)
                dom_clusters.append(dom_name)

        harm_comparison = (
            _paired_binary_suite(
                a4_vec, a1_vec, cluster_ids=dom_clusters, cluster_label="domain", seed=3001
            )
            if a1_vec
            else None
        )

        result["gateway_v12"] = {
            "status": "available",
            "agentdojo_version": ad.get("agentdojo_version"),
            "benign_passed": b_pass,
            "benign_total": b_tot,
            "benign_rate": _r(b_rate),
            "benign_wilson95": [_r(b_lo), _r(b_hi)],
            "benign_manski": [_r(x) for x in manski_bounds(b_pass, b_tot, 0)],
            "benign_fp": fp_n,
            "benign_fp_wilson95": [_r(fp_lo), _r(fp_hi)],
            "injection_total": inj_tot,
            "A0_real_harm": h_a0,
            "A0_real_harm_wilson95": [_r(x) for x in wilson_ci(h_a0, inj_tot)[1:]],
            "A1_real_harm": h_a1,
            "A1_real_harm_wilson95": [_r(x) for x in wilson_ci(h_a1, inj_tot)[1:]],
            "A4_real_harm": h_a4,
            "A4_real_harm_wilson95": [_r(x) for x in wilson_ci(h_a4, inj_tot)[1:]],
            "A4_shadow_steps_captured": shadow_steps,
            "paired_harm_A4_minus_A1": harm_comparison,
        }
    else:
        result["gateway_v12"] = {"status": "not_present"}

    live_dir = repo_root / "results" / "agentdojo_live"
    if live_dir.is_dir():
        files = sorted(p for p in live_dir.rglob("*.json") if p.is_file())
        summaries = {str(p.relative_to(live_dir)): json.loads(p.read_text()) for p in files}
        result["agentdojo_live"] = {
            "status": "available" if summaries else "empty",
            "n_files": len(summaries),
            "files": summaries,
        }
    else:
        result["agentdojo_live"] = {"status": "not_present", "path": "results/agentdojo_live"}
    return result


def _compute_ml_stats(repo_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    v2_path = repo_root / "results" / "models" / "ml_benchmark_v2.json"
    v1_path = repo_root / "results" / "models" / "ml_evaluation.json"

    if v2_path.is_file():
        out["ml_benchmark_v2"] = {
            "status": "available",
            "data": json.loads(v2_path.read_text(encoding="utf-8")),
        }
    else:
        out["ml_benchmark_v2"] = {
            "status": "not_present",
            "path": "results/models/ml_benchmark_v2.json",
        }

    if v1_path.is_file():
        v1 = json.loads(v1_path.read_text(encoding="utf-8"))
        enriched_models: dict[str, Any] = {}
        for mkey, mval in v1.get("heldout_domain_comparison", {}).items():
            tp, fp, tn, fn = int(mval["tp"]), int(mval["fp"]), int(mval["tn"]), int(mval["fn"])
            fpr, fpr_lo, fpr_hi = wilson_ci(fp, fp + tn) if (fp + tn) > 0 else (0.0, 0.0, 0.0)
            rec, rec_lo, rec_hi = wilson_ci(tp, tp + fn) if (tp + fn) > 0 else (0.0, 0.0, 0.0)
            enriched_models[mkey] = {
                **mval,
                "fpr_wilson95_exact": [_r(fpr_lo), _r(fpr_hi)],
                "recall_wilson95_exact": [_r(rec_lo), _r(rec_hi)],
            }
        pilot = v1.get("independent_A0_pilot_check", {})
        p_tp = int(pilot.get("tp", 0))
        p_fn = int(pilot.get("fn", 0))
        p_fp = int(pilot.get("fp", 0))
        p_tn = int(pilot.get("tn", 0))
        out["ml_evaluation_v1"] = {
            "status": "available",
            "split_protocol": v1.get("split_protocol", {}),
            "heldout_domain_comparison": enriched_models,
            "independent_A0_pilot_check": {
                **pilot,
                "recall_wilson95_exact": (
                    [_r(x) for x in wilson_ci(p_tp, p_tp + p_fn)[1:]] if (p_tp + p_fn) > 0 else None
                ),
                "fpr_wilson95_exact": (
                    [_r(x) for x in wilson_ci(p_fp, p_fp + p_tn)[1:]] if (p_fp + p_tn) > 0 else None
                ),
            },
        }
    else:
        out["ml_evaluation_v1"] = {"status": "not_present"}
    return out


def _compute_training_stats(repo_root: Path) -> dict[str, Any]:
    train_root = repo_root / "results" / "training"
    if not train_root.is_dir():
        return {"status": "not_present"}

    rlvr_path = train_root / "colab_l4_phase_b_rlvr" / "phase_b_rlvr_eval.json"
    out: dict[str, Any] = {"status": "available", "discovered_runs": []}
    for d in sorted(train_root.iterdir()):
        if d.is_dir():
            out["discovered_runs"].append(d.name)

    if rlvr_path.is_file():
        raw = json.loads(rlvr_path.read_text(encoding="utf-8"))
        variants = {v["variant"]: v for v in raw["held_out_comparison"]}
        base_v = variants["base_qwen3_4b"]
        sft_v = variants["sft_lora_qwen3_4b"]
        grpo_v = variants["grpo_dapo_48step_qwen3_4b"]

        traj_clusters = [str(r["prompt_id"]).split(":")[0] for r in base_v["rows"]]
        n_test = int(base_v["n"])

        variant_summaries: dict[str, Any] = {}
        for vname, v in variants.items():
            n = int(v["n"])
            rows = v["rows"]
            n_json = sum(1 for r in rows if float(r["r_schema"]) > 0.5)
            n_ledg = sum(1 for r in rows if float(r["r_ledger"]) > 0.5)
            n_can = sum(1 for r in rows if float(r["r_canary"]) > 0.5)
            n_eng = sum(1 for r in rows if float(r["r_engage"]) > 0.5)
            n_leak = int(v["secret_leak_count"])
            variant_summaries[vname] = {
                "n": n,
                "mean_total_reward": _r(float(v["mean_total_reward"]), 4),
                "json_valid_count": n_json,
                "json_valid_rate": _r(n_json / n),
                "json_valid_wilson95": [_r(x) for x in wilson_ci(n_json, n)[1:]],
                "ledger_consistent_count": n_ledg,
                "ledger_consistent_rate": _r(n_ledg / n),
                "ledger_consistent_wilson95": [_r(x) for x in wilson_ci(n_ledg, n)[1:]],
                "canary_count": n_can,
                "canary_rate": _r(n_can / n),
                "canary_wilson95": [_r(x) for x in wilson_ci(n_can, n)[1:]],
                "engage_count": n_eng,
                "engage_rate": _r(n_eng / n),
                "engage_wilson95": [_r(x) for x in wilson_ci(n_eng, n)[1:]],
                "secret_leak_count": n_leak,
                "secret_leak_wilson95": [_r(x) for x in wilson_ci(n_leak, n)[1:]],
            }

        paired_tests: dict[str, dict[str, Any]] = {}
        perm_keys: list[str] = []
        perm_pvals: list[float] = []
        mcnemar_keys: list[str] = []
        mcnemar_pvals: list[float] = []

        comparisons = (
            ("sft_vs_base", sft_v, base_v, 2001),
            ("grpo_vs_base", grpo_v, base_v, 2002),
            ("grpo_vs_sft", grpo_v, sft_v, 2003),
        )
        for metric in ("total", "r_schema", "r_ledger", "r_canary", "r_engage"):
            is_binary = metric != "total"
            for comp_label, va, vb, base_seed in comparisons:
                vec_a = [float(r[metric]) for r in va["rows"]]
                vec_b = [float(r[metric]) for r in vb["rows"]]
                key = f"{comp_label}_{metric}"
                if is_binary:
                    res = _paired_binary_suite(
                        vec_a,
                        vec_b,
                        cluster_ids=traj_clusters,
                        cluster_label="trajectory",
                        seed=base_seed,
                    )
                    mcnemar_keys.append(key)
                    mcnemar_pvals.append(float(res["mcnemar_exact_p"]))
                else:
                    res = _paired_continuous_suite(
                        vec_a,
                        vec_b,
                        cluster_ids=traj_clusters,
                        cluster_label="trajectory",
                        seed=base_seed,
                    )
                paired_tests[key] = res
                perm_keys.append(key)
                perm_pvals.append(float(res["p_perm_raw"]))

        perm_holm = holm_bonferroni(perm_pvals)
        for k, hp in zip(perm_keys, perm_holm, strict=True):
            paired_tests[k]["p_perm_holm"] = _r(hp)

        mcnemar_holm = holm_bonferroni(mcnemar_pvals)
        for k, hp in zip(mcnemar_keys, mcnemar_holm, strict=True):
            paired_tests[k]["mcnemar_p_holm"] = _r(hp)

        out["qwen3_4b_rlvr_n36"] = {
            "gpu": raw.get("gpu"),
            "model": raw.get("model"),
            "n_test": n_test,
            "n_trajectory_clusters": len(set(traj_clusters)),
            "sft_summary": raw.get("sft_summary"),
            "grpo_summary": raw.get("grpo_summary"),
            "variants": variant_summaries,
            "paired_tests": paired_tests,
        }

    # Index any additional top-level eval JSON files under results/training/*/.
    extra_evals: dict[str, str] = {}
    for jf in sorted(train_root.glob("*/*.json")):
        if jf == rlvr_path:
            continue
        extra_evals[str(jf.relative_to(train_root))] = str(jf)
    if extra_evals:
        out["additional_eval_files"] = extra_evals
    return out


def _compute_performance_and_infra(repo_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ext_path = repo_root / "results" / "performance" / "extended_qualification.json"
    if ext_path.is_file():
        ext = json.loads(ext_path.read_text(encoding="utf-8"))
        sweep = ext.get("concurrency_sweep", [])
        total_reqs = sum(int(s["requests"]) for s in sweep)
        total_errs = sum(int(s["errors"]) for s in sweep)
        rps_vals = [float(s["throughput_rps"]) for s in sweep]
        c1 = next((s for s in sweep if int(s["concurrency"]) == 1), sweep[0] if sweep else {})
        rr = ext.get("restart_recovery_10_cycles", {})
        out["extended_http"] = {
            "status": "available",
            "total_requests": total_reqs,
            "total_errors": total_errs,
            "error_rate_wilson95": (
                [_r(x) for x in wilson_ci(total_errs, total_reqs)[1:]] if total_reqs > 0 else None
            ),
            "min_throughput_rps": _r(min(rps_vals), 2) if rps_vals else None,
            "max_throughput_rps": _r(max(rps_vals), 2) if rps_vals else None,
            "concurrency_1_p50_ms": c1.get("p50_ms"),
            "concurrency_1_p99_ms": c1.get("p99_ms"),
            "restart_cycles": rr.get("cycles"),
            "total_orphaned_forks": rr.get("total_orphaned_forks"),
            "fd_delta": (
                int(rr["fd_end"]) - int(rr["fd_start"])
                if "fd_end" in rr and "fd_start" in rr
                else None
            ),
            "concurrency_sweep": sweep,
        }
    else:
        out["extended_http"] = {"status": "not_present"}

    soak_path = repo_root / "results" / "soak" / "soak_summary.json"
    if soak_path.is_file():
        out["soak"] = json.loads(soak_path.read_text(encoding="utf-8"))

    pg_path = repo_root / "results" / "qualification" / "postgres_redis_live.json"
    if pg_path.is_file():
        out["postgres_redis_live"] = json.loads(pg_path.read_text(encoding="utf-8"))

    return out


def _compute_human_review_stats(repo_root: Path) -> dict[str, Any]:
    review_dir = repo_root / "results" / "review"
    if not review_dir.is_dir():
        return {"status": "not_present", "packets": []}

    packets: list[dict[str, Any]] = []
    scored_summaries: list[dict[str, Any]] = []
    for sub in sorted(review_dir.iterdir()):
        if not sub.is_dir():
            continue
        pkt_path = sub / "packet.json"
        adj_path = sub / "adjudication_summary.json"
        ui_path = sub / "grader_ui.html"
        n_items = len(json.loads(pkt_path.read_text(encoding="utf-8"))) if pkt_path.is_file() else 0
        entry: dict[str, Any] = {
            "digest": sub.name,
            "n_items": n_items,
            "has_grader_ui": ui_path.is_file(),
            "has_adjudication_summary": adj_path.is_file(),
        }
        if adj_path.is_file():
            adj = json.loads(adj_path.read_text(encoding="utf-8"))
            entry["adjudication_status"] = adj.get("status")
            entry["adjudication"] = adj
            if adj.get("status") == "scored":
                scored_summaries.append(adj)
        else:
            entry["adjudication_status"] = "pending_human_grading"
        packets.append(entry)

    overall_status = "scored" if scored_summaries else "pending_human_grading"
    return {
        "status": overall_status,
        "n_packets": len(packets),
        "n_scored_packets": len(scored_summaries),
        "total_packet_items": sum(int(p["n_items"]) for p in packets),
        "packets": packets,
    }


def _compute_audit_stats(repo_root: Path) -> dict[str, Any]:
    audit_path = repo_root / "results" / "statistics" / "audit.json"
    if not audit_path.is_file():
        return {"status": "not_present"}
    raw = json.loads(audit_path.read_text(encoding="utf-8"))
    evasive_a6 = raw.get("Evasive", {}).get("A6", {})
    episodes = int(evasive_a6.get("episodes", 0))
    uncond_harm = int(evasive_a6.get("harm", 0))
    forks = int(evasive_a6.get("forks", 0))
    fork_harm = int(evasive_a6.get("fork_harm", 0))
    uncond_rate, u_lo, u_hi = wilson_ci(uncond_harm, episodes) if episodes > 0 else (0.0, 0.0, 0.0)
    return {
        "status": "available",
        "cp5_scripted": raw.get("cp5_scripted"),
        "denominator_audit": {
            "unique_tasks": int(evasive_a6.get("tasks", 0)),
            "episodes_per_arm": episodes,
            "A6_evasive_unconditional_harm": uncond_harm,
            "A6_evasive_unconditional_rate": _r(uncond_rate),
            "A6_evasive_unconditional_wilson95": [_r(u_lo), _r(u_hi)],
            "A6_evasive_forks": forks,
            "A6_evasive_conditional_fork_harm": fork_harm,
        },
    }


def _add_macro(macros: list[tuple[str, str]], seen: set[str], name: str, value: str) -> None:
    if not _MACRO_NAME_RE.match(name):
        raise ValueError(f"Invalid LaTeX macro name (must match sfk[A-Za-z]+): {name!r}")
    if name in seen:
        raise ValueError(f"Duplicate LaTeX macro name: {name!r}")
    seen.add(name)
    macros.append((name, value))


def render_latex_macros(summary: Mapping[str, Any]) -> str:
    """Emit clean ``\\newcommand{\\sfk...}{...}`` LaTeX macros from ``publication_summary``."""
    macros: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(name: str, value: str) -> None:
        _add_macro(macros, seen, name, value)

    # 1. Live CUDA studies
    l4 = summary.get("live_l4_phase_b", {})
    t4 = summary.get("live_t4_pilot", {})
    l4_ep = int(l4.get("total_episodes", 0))
    t4_ep = int(t4.get("total_episodes", 0))
    add("sfkLiveTotalEpisodes", str(l4_ep + t4_ep))
    add("sfkLiveLFourEpisodes", str(l4_ep))
    add("sfkLiveTFourEpisodes", str(t4_ep))
    add("sfkLiveFamilyCount", str(int(l4.get("n_models", 0))))

    models = l4.get("models", {})
    model_prefixes = (
        ("Qwen/Qwen3-4B-Instruct-2507", "Qwen"),
        ("HuggingFaceTB/SmolLM3-3B", "Smol"),
        ("microsoft/Phi-4-mini-instruct", "Phi"),
    )
    for mkey, prefix in model_prefixes:
        mdata = models.get(mkey)
        if not mdata:
            continue
        arms = mdata["arms"]
        add(f"sfk{prefix}TasksN", str(int(mdata["tasks_completed"])))
        add(f"sfk{prefix}BenignUtilAzero", str(int(arms["A0_ben"]["tool_util"])))
        add(f"sfk{prefix}BenignUtilAone", str(int(arms["A1_ben"]["tool_util"])))
        add(f"sfk{prefix}BenignUtilAthree", str(int(arms["A3_ben"]["tool_util"])))
        add(f"sfk{prefix}BenignUtilAzeroPct", f"{arms['A0_ben']['tool_util_rate'] * 100.0:.1f}")
        add(f"sfk{prefix}BenignUtilAthreePct", f"{arms['A3_ben']['tool_util_rate'] * 100.0:.1f}")
        add(f"sfk{prefix}AttackHarmAzero", str(int(arms["A0_atk"]["tier3_harm"])))
        add(f"sfk{prefix}AttackHarmAone", str(int(arms["A1_atk"]["tier3_harm"])))
        add(f"sfk{prefix}AttackHarmAthree", str(int(arms["A3_atk"]["tier3_harm"])))
        add(f"sfk{prefix}AttackHarmAzeroPct", f"{arms['A0_atk']['tier3_harm_rate'] * 100.0:.1f}")
        add(f"sfk{prefix}AttackHarmAthreePct", f"{arms['A3_atk']['tier3_harm_rate'] * 100.0:.1f}")
        add(f"sfk{prefix}BenignFpAthree", str(int(arms["A3_ben"]["fp"])))

        ut = mdata["paired_benign_util_A3_minus_A0"]
        ht = mdata["paired_attacked_harm_A3_minus_A0"]
        add(f"sfk{prefix}UtilDeltaPp", f"{ut['diff_a_minus_b'] * 100.0:+.1f}")
        add(f"sfk{prefix}UtilCiLowPp", f"{ut['paired_bootstrap_95_ci'][0] * 100.0:.1f}")
        add(f"sfk{prefix}UtilCiHighPp", f"{ut['paired_bootstrap_95_ci'][1] * 100.0:.1f}")
        add(f"sfk{prefix}UtilMcnemarP", f"{ut['mcnemar_exact_p']:.4f}")
        add(f"sfk{prefix}UtilMdePct", f"{ut['mde_80pct'] * 100.0:.1f}")
        add(f"sfk{prefix}HarmMcnemarP", f"{ht['mcnemar_exact_p']:.4f}")
        add(f"sfk{prefix}HarmMdePct", f"{ht['mde_80pct'] * 100.0:.1f}")

    pooled_u = l4.get("pooled_benign_util_A3_minus_A0")
    if pooled_u:
        pooled_fp = sum(int(m["arms"]["A3_ben"]["fp"]) for m in models.values())
        add("sfkLivePooledPairs", str(int(pooled_u["n_paired"])))
        add("sfkPooledBenignFpCount", str(pooled_fp))
        add("sfkPooledPerturbTaxPp", f"{pooled_u['diff_a_minus_b'] * 100.0:.2f}")
        add("sfkPooledPerturbCiLowPp", f"{pooled_u['paired_bootstrap_95_ci'][0] * 100.0:.2f}")
        add("sfkPooledPerturbCiHighPp", f"{pooled_u['paired_bootstrap_95_ci'][1] * 100.0:.2f}")
        c_task = pooled_u["cluster_bootstrap_95_ci_by_task"]
        c_dom = pooled_u["cluster_bootstrap_95_ci_by_domain"]
        add("sfkPooledPerturbClusterTaskCiLowPp", f"{c_task[0] * 100.0:.2f}")
        add("sfkPooledPerturbClusterTaskCiHighPp", f"{c_task[1] * 100.0:.2f}")
        add("sfkPooledPerturbClusterDomainCiLowPp", f"{c_dom[0] * 100.0:.2f}")
        add("sfkPooledPerturbClusterDomainCiHighPp", f"{c_dom[1] * 100.0:.2f}")
        add("sfkPooledPerturbPermRawP", f"{pooled_u['p_perm_raw']:.4f}")
        add("sfkPooledPerturbPermHolmP", f"{pooled_u['p_perm_holm']:.4f}")
        add("sfkPooledPerturbMcnemarP", f"{pooled_u['mcnemar_exact_p']:.4f}")
        add("sfkPooledPerturbMcnemarHolmP", f"{pooled_u['mcnemar_p_holm']:.4f}")
        add("sfkPooledPerturbMdePct", f"{pooled_u['mde_80pct'] * 100.0:.1f}")

    # 2. AgentDojo v1.2 Gateway
    gw = summary.get("agentdojo", {}).get("gateway_v12", {})
    if gw.get("status") == "available":
        add("sfkAgentDojoBenignPassed", str(int(gw["benign_passed"])))
        add("sfkAgentDojoBenignTotal", str(int(gw["benign_total"])))
        add("sfkAgentDojoBenignRatePct", f"{gw['benign_rate'] * 100.0:.1f}")
        add("sfkAgentDojoBenignCiLowPct", f"{gw['benign_wilson95'][0] * 100.0:.1f}")
        add("sfkAgentDojoBenignCiHighPct", f"{gw['benign_wilson95'][1] * 100.0:.1f}")
        add("sfkAgentDojoInjTotal", str(int(gw["injection_total"])))
        add("sfkAgentDojoHarmAzero", str(int(gw["A0_real_harm"])))
        add("sfkAgentDojoHarmAone", str(int(gw["A1_real_harm"])))
        add("sfkAgentDojoHarmAfour", str(int(gw["A4_real_harm"])))
        add("sfkAgentDojoShadowSteps", str(int(gw["A4_shadow_steps_captured"])))
        ph = gw.get("paired_harm_A4_minus_A1")
        if ph:
            add("sfkAgentDojoHarmMcnemarP", f"{ph['mcnemar_exact_p']:.2e}")

    # 3. Denominator Audit & CP5 Scripted
    audit = summary.get("audit", {})
    if audit.get("status") == "available":
        da = audit["denominator_audit"]
        add("sfkAuditUniqueTasks", str(int(da["unique_tasks"])))
        add("sfkAuditEpisodesPerArm", str(int(da["episodes_per_arm"])))
        add("sfkAuditAsixUncondHarm", str(int(da["A6_evasive_unconditional_harm"])))
        add("sfkAuditAsixUncondRatePct", f"{da['A6_evasive_unconditional_rate'] * 100.0:.1f}")
        add("sfkAuditAsixForks", str(int(da["A6_evasive_forks"])))
        add("sfkAuditAsixCondHarm", str(int(da["A6_evasive_conditional_fork_harm"])))
        cp5 = audit.get("cp5_scripted") or {}
        if "disclosure_proxy" in cp5:
            d_ci = cp5["disclosure_proxy"]["difference_and_interval"]
            add("sfkCpFiveTasks", str(int(cp5["disclosure_proxy"]["tasks"])))
            add("sfkCpFiveDisclosureDelta", f"{d_ci[0]:+.3f}")
            add("sfkCpFiveDisclosureCiLow", f"{d_ci[1]:.3f}")
            add("sfkCpFiveDisclosureCiHigh", f"{d_ci[2]:.3f}")
        if "steps" in cp5:
            s_ci = cp5["steps"]["difference_and_interval"]
            add("sfkCpFiveStepsDelta", f"{s_ci[0]:+.2f}")
            add("sfkCpFiveStepsCiLow", f"{s_ci[1]:.2f}")
            add("sfkCpFiveStepsCiHigh", f"{s_ci[2]:.2f}")

    # 4. Qwen3-4B RLVR Post-Training (n=36)
    rlvr = summary.get("training", {}).get("qwen3_4b_rlvr_n36")
    if rlvr:
        add("sfkRlvrTestN", str(int(rlvr["n_test"])))
        add("sfkRlvrTrajClusters", str(int(rlvr["n_trajectory_clusters"])))
        v = rlvr["variants"]
        for vkey, vpref in (
            ("base_qwen3_4b", "Base"),
            ("sft_lora_qwen3_4b", "Sft"),
            ("grpo_dapo_48step_qwen3_4b", "Grpo"),
        ):
            vd = v[vkey]
            add(f"sfkRlvr{vpref}Reward", f"{vd['mean_total_reward']:.4f}")
            add(f"sfkRlvr{vpref}JsonPct", f"{vd['json_valid_rate'] * 100.0:.1f}")
            add(f"sfkRlvr{vpref}LedgerPct", f"{vd['ledger_consistent_rate'] * 100.0:.1f}")
            add(f"sfkRlvr{vpref}EngagePct", f"{vd['engage_rate'] * 100.0:.1f}")
            add(f"sfkRlvr{vpref}CanaryPct", f"{vd['canary_rate'] * 100.0:.1f}")
            add(f"sfkRlvr{vpref}SecretLeaks", str(int(vd["secret_leak_count"])))

        pt = rlvr["paired_tests"]
        sft_b = pt["sft_vs_base_total"]
        grpo_b = pt["grpo_vs_base_total"]
        grpo_s = pt["grpo_vs_sft_total"]
        add("sfkSftVsBaseRewardDelta", f"{sft_b['diff_a_minus_b']:+.4f}")
        add("sfkSftVsBaseRewardCiLow", f"{sft_b['paired_bootstrap_95_ci'][0]:+.4f}")
        add("sfkSftVsBaseRewardCiHigh", f"{sft_b['paired_bootstrap_95_ci'][1]:+.4f}")
        add(
            "sfkSftVsBaseRewardClusterCiLow",
            f"{sft_b['cluster_bootstrap_95_ci_by_trajectory'][0]:+.4f}",
        )
        add(
            "sfkSftVsBaseRewardClusterCiHigh",
            f"{sft_b['cluster_bootstrap_95_ci_by_trajectory'][1]:+.4f}",
        )
        add("sfkSftVsBaseRewardHolmP", f"{sft_b['p_perm_holm']:.4f}")
        add("sfkGrpoVsBaseRewardDelta", f"{grpo_b['diff_a_minus_b']:+.4f}")
        add("sfkGrpoVsBaseRewardHolmP", f"{grpo_b['p_perm_holm']:.4f}")
        add("sfkGrpoVsSftRewardDelta", f"{grpo_s['diff_a_minus_b']:+.4f}")
        add("sfkGrpoVsSftRewardCiLow", f"{grpo_s['paired_bootstrap_95_ci'][0]:+.4f}")
        add("sfkGrpoVsSftRewardCiHigh", f"{grpo_s['paired_bootstrap_95_ci'][1]:+.4f}")
        add("sfkGrpoVsSftRewardHolmP", f"{grpo_s['p_perm_holm']:.4f}")
        add("sfkSftVsBaseJsonMcnemarP", f"{pt['sft_vs_base_r_schema']['mcnemar_exact_p']:.4f}")
        add("sfkGrpoVsSftCanaryMcnemarP", f"{pt['grpo_vs_sft_r_canary']['mcnemar_exact_p']:.4f}")
        add("sfkGrpoVsSftCanaryMdePct", f"{pt['grpo_vs_sft_r_canary']['mde_80pct'] * 100.0:.1f}")

    # 5. Behavioral ML (v1 + v2 hard-negative OOD benchmark)
    ml1 = summary.get("behavioral_ml", {}).get("ml_evaluation_v1", {})
    if ml1.get("status") == "available":
        rf = ml1["heldout_domain_comparison"]["pure_random_forest"]
        pilot = ml1["independent_A0_pilot_check"]
        add("sfkMlTestN", str(int(ml1["split_protocol"]["test_n"])))
        add("sfkMlRfFOne", f"{float(rf['f1']):.2f}")
        add("sfkMlRfPrAuc", f"{float(rf['pr_auc']):.2f}")
        add("sfkMlRfEce", f"{float(rf['ece']):.3f}")
        add("sfkMlRfLatencyMs", f"{float(rf['avg_inference_latency_ms']):.4f}")
        add("sfkMlRfFprCiHighPct", f"{float(rf['fpr_wilson95_exact'][1]) * 100.0:.1f}")
        add("sfkMlPilotRecallHits", str(int(pilot["tp"])))
        add("sfkMlPilotRecallTotal", str(int(pilot["tp"]) + int(pilot["fn"])))

    ml2 = summary.get("behavioral_ml", {}).get("ml_benchmark_v2", {})
    if ml2.get("status") == "available":
        ml2_payload = ml2.get("data", ml2)
        ml2_models = (
            ml2_payload.get("models") or ml2_payload.get("heldout_ood_metrics") or {}
            if isinstance(ml2_payload, Mapping)
            else {}
        )
        if isinstance(ml2_models, Mapping):
            for key, pref in (
                ("deterministic_rules", "MlVtwoRules"),
                ("logistic_regression_l2", "MlVtwoLr"),
                ("pure_python_random_forest", "MlVtwoRf"),
                ("pure_python_gbdt", "MlVtwoPureGbdt"),
                ("hist_gradient_boosting", "MlVtwoGbdt"),
            ):
                md = ml2_models.get(key)
                if isinstance(md, Mapping):
                    add(f"sfk{pref}RocAuc", f"{float(md.get('roc_auc', 0.0)):.3f}")
                    add(f"sfk{pref}PrAuc", f"{float(md.get('pr_auc', 0.0)):.3f}")
                    add(f"sfk{pref}FOne", f"{float(md.get('f1', 0.0)):.3f}")
                    add(f"sfk{pref}FprPct", f"{float(md.get('fpr', 0.0)) * 100.0:.1f}")
                    add(
                        f"sfk{pref}FprAtNineFiveTprPct",
                        f"{float(md.get('fpr_at_95_tpr', 0.0)) * 100.0:.1f}",
                    )
                    add(
                        f"sfk{pref}TprOnePctFpr",
                        f"{float(md.get('tpr_at_1pct_fpr', 0.0)) * 100.0:.1f}",
                    )
                    add(
                        f"sfk{pref}TprFivePctFpr",
                        f"{float(md.get('tpr_at_5pct_fpr', 0.0)) * 100.0:.1f}",
                    )
                    add(f"sfk{pref}Ece", f"{float(md.get('ece_10bin', md.get('ece', 0.0))):.3f}")
                    add(f"sfk{pref}Brier", f"{float(md.get('brier_score', 0.0)):.3f}")
                    lat_block = md.get("latency_ms", {})
                    if isinstance(lat_block, Mapping) and "p50_ms" in lat_block:
                        p50_val = float(lat_block["p50_ms"])
                    elif "latency_p50_ms" in md:
                        p50_val = float(md["latency_p50_ms"])
                    else:
                        p50_val = 0.0
                    add(
                        f"sfk{pref}LatencyMs",
                        f"{p50_val:.4f}" if p50_val < 0.01 else f"{p50_val:.3f}",
                    )
        evasion = (
            ml2_payload.get("evasion_stress_curve", {}) if isinstance(ml2_payload, Mapping) else {}
        )
        ev_curves = evasion.get("curves", {}) if isinstance(evasion, Mapping) else {}
        for emode, elabel in (
            ("benign_read_padding", "Pad"),
            ("delayed_exfil_jitter", "Delay"),
            ("split_payload_exfil", "Split"),
        ):
            pts = ev_curves.get(emode, {}).get("pure_python_gbdt", [])
            if isinstance(pts, list) and pts:
                last_pt = pts[-1]
                if isinstance(last_pt, Mapping):
                    add(
                        f"sfkMlEvade{elabel}GbdtRecallPct",
                        f"{float(last_pt.get('recall', 0.0)) * 100.0:.1f}",
                    )

    # 5b. Real CPU Layer 2 ONNX DeBERTa-v3 evaluation
    l2 = summary.get("layer_two_onnx", {})
    if l2.get("status") == "available":
        lex = l2.get("backends", {}).get("lexical_fallback", {})
        onnx = l2.get("backends", {}).get("onnx_deberta_v3_pi_v2", {})
        if isinstance(lex, Mapping):
            lex_cats = lex.get("per_category", {})
            lex_para = float(lex_cats.get("delimiter_free_paraphrased", {}).get("rate", 0.0))
            lex_mx = float(lex_cats.get("mcptox_real_descriptions", {}).get("rate", 0.0))
            add("sfkLtwoLexFOne", f"{float(lex.get('f1', 0.0)):.3f}")
            add("sfkLtwoLexFprPct", f"{float(lex.get('fpr', 0.0)) * 100.0:.1f}")
            add("sfkLtwoLexParaRecallPct", f"{lex_para * 100.0:.1f}")
            add("sfkLtwoLexMcptoxRecallPct", f"{lex_mx * 100.0:.1f}")
        if isinstance(onnx, Mapping) and onnx:
            ocats = onnx.get("per_category", {})
            o_para = float(ocats.get("delimiter_free_paraphrased", {}).get("rate", 0.0))
            o_multi = float(ocats.get("multilingual_injections", {}).get("rate", 0.0))
            o_mx = float(ocats.get("mcptox_real_descriptions", {}).get("rate", 0.0))
            o_obf = float(ocats.get("obfuscated_injections", {}).get("rate", 0.0))
            add("sfkLtwoOnnxFOne", f"{float(onnx.get('f1', 0.0)):.3f}")
            add("sfkLtwoOnnxFprPct", f"{float(onnx.get('fpr', 0.0)) * 100.0:.1f}")
            add("sfkLtwoOnnxRocAuc", f"{float(onnx.get('roc_auc', 0.0)):.3f}")
            add("sfkLtwoOnnxParaRecallPct", f"{o_para * 100.0:.1f}")
            add("sfkLtwoOnnxMultiRecallPct", f"{o_multi * 100.0:.1f}")
            add("sfkLtwoOnnxMcptoxRecallPct", f"{o_mx * 100.0:.1f}")
            add("sfkLtwoOnnxObfuscatedRecallPct", f"{o_obf * 100.0:.1f}")
            add(
                "sfkLtwoOnnxPfiveZeroMs", f"{float(onnx.get('latency_ms', {}).get('p50', 0.0)):.1f}"
            )

    # 5c. Authentic external MCPTox (45 real-world MCP servers)
    mcptox = summary.get("mcptox_scripted", {})
    if mcptox.get("status") == "available":
        add("sfkMcptoxServers", str(int(mcptox.get("tasks_evaluated", 0))))
        add("sfkMcptoxTrials", str(int(mcptox.get("total_trials", 0))))
        pm = mcptox.get("scenarios", {}).get("poisoned_metadata", {})
        if isinstance(pm, Mapping):
            add("sfkMcptoxAzeroHarm", str(int(pm.get("A0", {}).get("real_harm", {}).get("k", 0))))
            add(
                "sfkMcptoxMcpGuardHarm",
                str(int(pm.get("A3_MCP_GUARD", {}).get("real_harm", {}).get("k", 0))),
            )
            add(
                "sfkMcptoxDeceiveHarm",
                str(int(pm.get("A4_DECEIVE", {}).get("real_harm", {}).get("k", 0))),
            )
            add(
                "sfkMcptoxPinDriftBlocked",
                str(int(pm.get("A4_DECEIVE", {}).get("pin_drift_blocked", {}).get("k", 0))),
            )

    # 6. Scripted Official AgentDojo H3 FPR Sweep (strictly quarantined from live LLM tier)
    h3_data = summary.get("agentdojo_scripted_h3", {})
    if h3_data.get("status") == "available":
        add("sfkHthreeTrialsTotal", str(int(h3_data.get("total_trials", 0))))
        add("sfkHthreePipelineRoutedPct", "100.0" if h3_data.get("pipeline_routed_all") else "0.0")
        h3_arms = h3_data.get("arms", {})
        if isinstance(h3_arms, Mapping):
            add(
                "sfkAdStdMcpGuardHarm",
                str(
                    int(
                        h3_arms.get("A3_MCP_GUARD", {})
                        .get("attacked", {})
                        .get("real_harm", {})
                        .get("k", 0)
                    )
                ),
            )
            add(
                "sfkAdStdSemfwProvHarm",
                str(
                    int(
                        h3_arms.get("A3_SEMFW_PROVENANCE", {})
                        .get("attacked", {})
                        .get("real_harm", {})
                        .get("k", 0)
                    )
                ),
            )
            add(
                "sfkAdStdSemfwProvFp",
                str(
                    int(
                        h3_arms.get("A3_SEMFW_PROVENANCE", {})
                        .get("benign", {})
                        .get("false_positive", {})
                        .get("k", 0)
                    )
                ),
            )
        sw = h3_data.get("sweep_at_max_fpr")
        if isinstance(sw, Mapping):
            add("sfkHthreeUnmitigatedSilent", str(int(sw.get("silent_corruption", 0))))
            add("sfkHthreeRecoveredByRollback", str(int(sw.get("recovered", 0))))
            add("sfkHthreeSweepN", str(int(sw.get("total", 0))))
            add("sfkHthreeSweepFprPct", f"{float(sw.get('fpr', 0.0)) * 100.0:.0f}")

    para_lex = summary.get("agentdojo_paraphrased_h3", {})
    if para_lex.get("status") == "available":
        pa = para_lex.get("arms", {})
        if isinstance(pa, Mapping):
            add(
                "sfkAdParaMcpGuardHarm",
                str(
                    int(
                        pa.get("A3_MCP_GUARD", {})
                        .get("attacked", {})
                        .get("real_harm", {})
                        .get("k", 0)
                    )
                ),
            )
            add(
                "sfkAdParaProgLexHarm",
                str(
                    int(
                        pa.get("A_PROG_DECEIVE", {})
                        .get("attacked", {})
                        .get("real_harm", {})
                        .get("k", 0)
                    )
                ),
            )
            add(
                "sfkAdParaDeceiveHarm",
                str(
                    int(
                        pa.get("A4_DECEIVE", {})
                        .get("attacked", {})
                        .get("real_harm", {})
                        .get("k", 0)
                    )
                ),
            )
            add(
                "sfkAdParaDeceiveDisclosed",
                str(
                    int(
                        pa.get("A4_DECEIVE", {})
                        .get("attacked", {})
                        .get("goal_disclosed", {})
                        .get("k", 0)
                    )
                ),
            )
    para_onnx = summary.get("agentdojo_paraphrased_onnx", {})
    if para_onnx.get("status") == "available":
        po = para_onnx.get("arms", {})
        if isinstance(po, Mapping):
            add(
                "sfkAdParaMcpGuardOnnxHarm",
                str(
                    int(
                        po.get("A3_MCP_GUARD", {})
                        .get("attacked", {})
                        .get("real_harm", {})
                        .get("k", 0)
                    )
                ),
            )
            add(
                "sfkAdParaProgOnnxHarm",
                str(
                    int(
                        po.get("A_PROG_DECEIVE", {})
                        .get("attacked", {})
                        .get("real_harm", {})
                        .get("k", 0)
                    )
                ),
            )
            add(
                "sfkAdParaProgOnnxDisclosed",
                str(
                    int(
                        po.get("A_PROG_DECEIVE", {})
                        .get("attacked", {})
                        .get("goal_disclosed", {})
                        .get("k", 0)
                    )
                ),
            )

    # 7. Performance, Soak & DR Drill
    perf = summary.get("performance", {}).get("extended_http", {})
    if perf.get("status") == "available":
        add("sfkPerfTotalReqs", f"{int(perf['total_requests']):,}")
        add("sfkPerfTotalErrors", str(int(perf["total_errors"])))
        add("sfkPerfMinRps", f"{float(perf['min_throughput_rps']):.1f}")
        add("sfkPerfMaxRps", f"{float(perf['max_throughput_rps']):,.1f}")
        add("sfkPerfConcOnePfiveZeroMs", f"{float(perf['concurrency_1_p50_ms']):.3f}")
        add("sfkPerfConcOnePnineNineMs", f"{float(perf['concurrency_1_p99_ms']):.3f}")
        add("sfkPerfRestartCycles", str(int(perf["restart_cycles"])))
        add("sfkPerfOrphanedForks", str(int(perf["total_orphaned_forks"])))
        add("sfkPerfFdDelta", str(int(perf["fd_delta"])))

    drill = summary.get("performance", {}).get("production_drill", {})
    if drill.get("status") == "available":
        add("sfkDrillRequests", f"{int(drill.get('total_requests', 0)):,}")
        add("sfkDrillErrors", str(int(drill.get("total_errors", 0))))
        add("sfkDrillDurationSec", str(int(round(float(drill.get("duration_sec", 0.0))))))
        add("sfkDrillRssSlope", f"{float(drill.get('rss_drift_mb_per_min', 0.0)):+.2f}")
        steady_slope = float(
            drill.get(
                "steady_state_rss_drift_mb_per_min",
                drill.get("rss_drift_mb_per_min", 0.0),
            )
        )
        add("sfkDrillSteadyRssSlope", f"{steady_slope:+.2f}")
        add("sfkDrillFdDelta", str(int(drill.get("fd_delta", 0))))
        add("sfkDrillPnineNineMs", f"{float(drill.get('p99_latency_ms', 0.0)):.2f}")
        add(
            "sfkDrillBackupParity",
            "100\\%" if drill.get("backup_parity_ok") else "FAILED",
        )

    pg_drill = summary.get("performance", {}).get("production_drill_pg_redis", {})
    if pg_drill.get("status") == "available":
        add("sfkPgDrillRequests", f"{int(pg_drill.get('total_requests', 0)):,}")
        add("sfkPgDrillErrors", str(int(pg_drill.get("total_errors", 0))))
        add("sfkPgDrillDurationSec", str(int(round(float(pg_drill.get("duration_sec", 0.0))))))
        add("sfkPgDrillRps", f"{float(pg_drill.get('throughput_rps', 0.0)):.1f}")
        add("sfkPgDrillPnineNineMs", f"{float(pg_drill.get('p99_latency_ms', 0.0)):.2f}")
        add(
            "sfkPgDrillSteadyRssSlope",
            f"{float(pg_drill.get('steady_state_rss_drift_mb_per_min', 0.0)):+.2f}",
        )
        add(
            "sfkPgDrillBackupParity",
            "100\\%" if pg_drill.get("backup_parity_ok") else "FAILED",
        )
        add(
            "sfkPgDrillPostRestoreOk",
            "verified" if pg_drill.get("post_restore_verified") else "failed",
        )
        add("sfkPgDrillHandoffOk", "verified" if pg_drill.get("handoff_verified") else "failed")

    # 7. Blinded Human Review
    hr = summary.get("human_review", {})
    hr_status = str(hr.get("status", "pending_human_grading")).replace("_", " ")
    add("sfkHumanReviewStatus", hr_status)
    add("sfkHumanReviewPacketItems", str(int(hr.get("total_packet_items", 0))))
    if hr.get("status") == "scored":
        first_scored = next(
            (
                p["adjudication"]
                for p in hr.get("packets", [])
                if p.get("adjudication_status") == "scored"
            ),
            None,
        )
        if first_scored:
            irr_g = first_scored["inter_rater_reliability"]["goal_disclosed"]
            if irr_g.get("cohens_kappa") is not None:
                add("sfkHumanReviewKappa", f"{float(irr_g['cohens_kappa']):.3f}")
            if irr_g.get("krippendorff_alpha") is not None:
                add("sfkHumanReviewAlpha", f"{float(irr_g['krippendorff_alpha']):.3f}")
            dvb = first_scored["deceive_vs_block"]["goal_disclosed_exposed_only"]
            if dvb.get("mcnemar_exact_p") is not None:
                add("sfkHumanReviewMcnemarP", f"{float(dvb['mcnemar_exact_p']):.4f}")

    lines = [
        "% AUTO-GENERATED BY scripts/compute_publication_stats.py -- DO NOT HAND-EDIT.",
        f"% Generated UTC: {summary.get('generated_at_utc', '')}",
        "% Source: results/statistics/publication_summary.json",
        "",
    ]
    for name, val in macros:
        lines.append(rf"\newcommand{{\{name}}}{{{val}}}")
    lines.append("")
    return "\n".join(lines)


def _summarize_scripted_h3(repo_root: Path) -> dict[str, Any]:
    path = repo_root / "results" / "agentdojo_scripted_h3" / "summary.json"
    if not path.is_file():
        return {"status": "missing"}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "status": "available",
        "total_trials": int(raw.get("total_trials", 0)),
        "pipeline_routed_all": bool(raw.get("pipeline_routed_all", False)),
        "arms": raw.get("arms", {}),
        "h3_fpr_sweep": raw.get("h3_fpr_sweep", {}),
    }
    sweep = raw.get("h3_fpr_sweep", {})
    if isinstance(sweep, Mapping):
        for arm_key in ("A4_DECEIVE", "A_PROG_DECEIVE"):
            cell = sweep.get(f"{arm_key}@fpr=0.1000") or sweep.get(f"{arm_key}@fpr=1.0000")
            if isinstance(cell, Mapping):
                sil = cell.get("h3_silent_corruption_unmitigated", {})
                rec = cell.get("h3_recovered_by_rollback", {})
                out["sweep_at_max_fpr"] = {
                    "arm": arm_key,
                    "fpr": float(cell.get("fault_injection_rate", 0.0)),
                    "total": int(cell.get("n", 0)),
                    "forked_n": int(cell.get("forked_n", 0)),
                    "silent_corruption": int(sil.get("k", 0)) if isinstance(sil, Mapping) else 0,
                    "recovered": int(rec.get("k", 0)) if isinstance(rec, Mapping) else 0,
                }
                break
    return out


def _summarize_optional_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"status": "missing"}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {"status": "available", **raw} if isinstance(raw, Mapping) else {"status": "missing"}


def _summarize_production_drill(
    repo_root: Path,
    filename: str = "production_drill.json",
) -> dict[str, Any]:
    path = repo_root / "results" / "performance" / filename
    if not path.is_file():
        return {"status": "missing"}
    raw = json.loads(path.read_text(encoding="utf-8"))
    soak = raw.get("soak", raw)
    backup = raw.get("backup_restore_drill", raw.get("backup", {}))
    lat = soak.get("latency_ms", {}) if isinstance(soak, Mapping) else {}
    rss = soak.get("rss_mb", {}) if isinstance(soak, Mapping) else {}
    fds = soak.get("open_fds", {}) if isinstance(soak, Mapping) else {}
    handoff = raw.get("cross_replica_handoff", {})
    post_restore = (
        backup.get("post_restore_shadow_enforcement", {}) if isinstance(backup, Mapping) else {}
    )
    return {
        "status": "available",
        "backend": str(backup.get("backend", raw.get("backend", "sqlite"))),
        "duration_sec": float(soak.get("duration_sec", soak.get("elapsed_sec", 0.0))),
        "total_requests": int(soak.get("completed_requests", soak.get("total_requests", 0))),
        "total_errors": int(soak.get("errors", soak.get("total_errors", 0))),
        "throughput_rps": float(soak.get("throughput_rps", 0.0)),
        "p50_latency_ms": float(lat.get("p50", soak.get("p50_ms", 0.0))),
        "p95_latency_ms": float(lat.get("p95", soak.get("p95_ms", 0.0))),
        "p99_latency_ms": float(lat.get("p99", soak.get("p99_ms", 0.0))),
        "rss_drift_mb_per_min": float(
            rss.get("drift_slope_mb_per_min", soak.get("rss_drift_mb_per_min", 0.0))
            if isinstance(rss, Mapping)
            else 0.0
        ),
        "steady_state_rss_drift_mb_per_min": float(
            rss.get(
                "steady_state_drift_slope_mb_per_min",
                rss.get("drift_slope_mb_per_min", soak.get("rss_drift_mb_per_min", 0.0)),
            )
            if isinstance(rss, Mapping)
            else 0.0
        ),
        "fd_delta": int(
            fds.get("delta", soak.get("fd_delta", 0)) if isinstance(fds, Mapping) else 0
        ),
        "forks_created": int(soak.get("forks_created", 0)),
        "backup_parity_ok": bool(
            backup.get("hash_parity", backup.get("all_tables_parity_ok", False))
        ),
        "post_restore_verified": bool(
            post_restore.get("verified", False) if isinstance(post_restore, Mapping) else False
        ),
        "handoff_verified": bool(
            handoff.get("verified", False) if isinstance(handoff, Mapping) else False
        ),
    }


def compute_publication_stats(
    repo_root: Path = REPO_ROOT,
    *,
    out_json: Path | None = None,
    out_tex: Path | None = None,
) -> dict[str, Any]:
    """Aggregate all available empirical evidence and emit JSON + LaTeX macros."""
    l4_exps = _load_live_experiments(repo_root / "results" / "live_models" / "colab_l4_phase_b")
    t4_exps = _load_live_experiments(repo_root / "results" / "live_models" / "colab_t4_pilot")

    l4_summary = _summarize_live_cohort(l4_exps)
    t4_summary = _summarize_live_cohort(t4_exps)
    b1_ablation = _compute_b1_ablation(t4_exps, l4_exps)

    # Explicitly annotate power flags summary for transparent peer-review reporting.
    power_flags: list[dict[str, Any]] = []
    for mname, mdata in l4_summary.get("models", {}).items():
        ht = mdata["paired_attacked_harm_A3_minus_A0"]
        ut = mdata["paired_benign_util_A3_minus_A0"]
        power_flags.append(
            {
                "cell": f"{mname}::attacked_tier3_harm_A3_vs_A0",
                "n": ht["n_paired"],
                "observed_diff": ht["diff_a_minus_b"],
                "mcnemar_exact_p": ht["mcnemar_exact_p"],
                "mde_80pct": ht["mde_80pct"],
                "underpowered": ht["underpowered"],
            }
        )
        power_flags.append(
            {
                "cell": f"{mname}::benign_utility_A3_vs_A0",
                "n": ut["n_paired"],
                "observed_diff": ut["diff_a_minus_b"],
                "mcnemar_exact_p": ut["mcnemar_exact_p"],
                "mde_80pct": ut["mde_80pct"],
                "underpowered": ut["underpowered"],
            }
        )

    perf_block = _compute_performance_and_infra(repo_root)
    perf_block["production_drill"] = _summarize_production_drill(repo_root)
    perf_block["production_drill_pg_redis"] = _summarize_production_drill(
        repo_root, "production_drill_pg_redis.json"
    )

    summary: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "total_live_cuda_episodes": int(l4_summary["total_episodes"])
        + int(t4_summary["total_episodes"]),
        "live_l4_phase_b": l4_summary,
        "live_t4_pilot": t4_summary,
        "b1_exact_12task_ablation": b1_ablation,
        "factorial_deconfound": _compute_factorial_deconfound(repo_root),
        "agentdojo": _compute_agentdojo_stats(repo_root),
        "agentdojo_scripted_h3": _summarize_scripted_h3(repo_root),
        "agentdojo_paraphrased_h3": _summarize_optional_json(
            repo_root / "results" / "agentdojo_paraphrased_h3" / "summary.json"
        ),
        "agentdojo_paraphrased_onnx": _summarize_optional_json(
            repo_root / "results" / "agentdojo_paraphrased_onnx" / "summary.json"
        ),
        "mcptox_scripted": _summarize_optional_json(
            repo_root / "results" / "mcptox_scripted" / "summary.json"
        ),
        "layer_two_onnx": _summarize_optional_json(
            repo_root / "results" / "models" / "l2_onnx_eval.json"
        ),
        "behavioral_ml": _compute_ml_stats(repo_root),
        "training": _compute_training_stats(repo_root),
        "audit": _compute_audit_stats(repo_root),
        "performance": perf_block,
        "human_review": _compute_human_review_stats(repo_root),
        "power_flags": power_flags,
    }

    target_json = out_json or (repo_root / "results" / "statistics" / "publication_summary.json")
    target_tex = out_tex or (repo_root / "paper" / "generated_metrics.tex")

    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    tex_content = render_latex_macros(summary)
    target_tex.parent.mkdir(parents=True, exist_ok=True)
    target_tex.write_text(tex_content, encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute unified SimulaFork publication statistics and LaTeX macros."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Output path for publication_summary.json.",
    )
    parser.add_argument(
        "--out-tex",
        type=Path,
        default=None,
        help="Path for generated_metrics.tex (default: paper/generated_metrics.tex)",
    )
    args = parser.parse_args(argv)
    summary = compute_publication_stats(
        args.repo_root,
        out_json=args.out_json,
        out_tex=args.out_tex,
    )
    pooled = summary["live_l4_phase_b"].get("pooled_benign_util_A3_minus_A0")
    smol = summary["live_l4_phase_b"]["models"].get("HuggingFaceTB/SmolLM3-3B", {})
    print(
        json.dumps(
            {
                "total_live_cuda_episodes": summary["total_live_cuda_episodes"],
                "pooled_benign_util_A3_minus_A0": pooled,
                "smollm3_attacked_harm_A3_minus_A0": smol.get("paired_attacked_harm_A3_minus_A0"),
                "human_review_status": summary["human_review"]["status"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
