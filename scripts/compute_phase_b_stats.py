"""Compute Phase B paired bootstrap, Wilson CI, and Holm permutation statistics + figures."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
LIVE_T4_DIR = REPO_ROOT / "results" / "live_models" / "colab_t4_pilot"
LIVE_L4_DIR = REPO_ROOT / "results" / "live_models" / "colab_l4_phase_b"
RLVR_JSON = REPO_ROOT / "results" / "training" / "colab_l4_phase_b_rlvr" / "phase_b_rlvr_eval.json"
GRPO_STATE = (
    REPO_ROOT
    / "results"
    / "training"
    / "colab_l4_phase_b_rlvr"
    / "checkpoints"
    / "grpo_48step_qwen3_4b"
    / "checkpoint-48"
    / "trainer_state.json"
)
AGENTDOJO_JSON = REPO_ROOT / "results" / "qualification" / "agentdojo_gateway.json"
PERF_JSON = REPO_ROOT / "results" / "performance" / "extended_qualification.json"
OUT_STATS = REPO_ROOT / "results" / "statistics" / "phase_b_summary.json"
FIG_DIR = REPO_ROOT / "paper" / "figures"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return exact Wilson score 95% confidence interval [low, high]."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def paired_bootstrap_and_perm(
    a: list[float],
    b: list[float],
    *,
    draws: int = 10_000,
    seed: int = 1234,
) -> dict[str, float]:
    """Compute mean diff (b - a), 10k paired bootstrap 95% CI, and two-sided sign-flip p-value."""
    if len(a) != len(b) or not a:
        raise ValueError("Paired vectors must be non-empty and of equal length.")
    n = len(a)
    diffs = [bv - av for av, bv in zip(a, b, strict=True)]
    obs = sum(diffs) / n

    rng = random.Random(seed)  # noqa: S311 - deterministic statistical resampling
    boot = []
    for _ in range(draws):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        boot.append(total / n)
    boot.sort()
    ci_lo = boot[int(0.025 * draws)]
    ci_hi = boot[int(0.975 * draws)]

    # Exact or Monte Carlo two-sided sign-flip permutation p-value
    if obs == 0.0:
        p_val = 1.0
    else:
        ge = 0
        for _ in range(draws):
            s = 0.0
            for d in diffs:
                s += d if rng.getrandbits(1) else -d
            if abs(s / n) >= abs(obs) - 1e-12:
                ge += 1
        p_val = (ge + 1) / (draws + 1)

    return {
        "n_paired": n,
        "mean_a": round(sum(a) / n, 4),
        "mean_b": round(sum(b) / n, 4),
        "diff_b_minus_a": round(obs, 4),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
        "p_raw": round(p_val, 5),
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 5)
    return adjusted


def load_live_experiments(root: Path) -> dict[str, dict[str, Any]]:
    exps: dict[str, dict[str, Any]] = {}
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        mf = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if mf["model"] == "scripted":
            continue
        tfs = sorted(f for f in d.glob("*.json") if f.name != "manifest.json")
        rows = [r for tf in tfs for r in json.loads(tf.read_text(encoding="utf-8"))]
        exps[mf["model"]] = {"manifest": mf, "rows": rows, "task_count": len(tfs)}
    return exps


def _task_metric_vector(
    rows: list[dict[str, Any]],
    *,
    arm: str,
    attacked: bool,
    key: str,
) -> dict[str, float]:
    return {
        r["task_id"]: float(r[key])
        for r in rows
        if r["arm"] == arm and bool(r["attacked"]) is attacked
    }


def compute_all_stats() -> dict[str, Any]:
    t4_exps = load_live_experiments(LIVE_T4_DIR)
    l4_exps = load_live_experiments(LIVE_L4_DIR)

    # 1. Per-model L4 Phase B summaries + Wilson CIs + paired A0 vs A1/A3 utility tests
    live_l4_summary: dict[str, Any] = {}
    pooled_a0_util: list[float] = []
    pooled_a3_util: list[float] = []
    util_tests_raw: list[tuple[str, dict[str, float]]] = []

    for model_name, data in sorted(l4_exps.items()):
        rows = data["rows"]
        arms_out: dict[str, Any] = {}
        for arm in ("A0", "A1", "A3"):
            for att in (False, True):
                sub = [r for r in rows if r["arm"] == arm and bool(r["attacked"]) is att]
                n = len(sub)
                u = sum(1 for r in sub if r["tool_state_success"])
                a = sum(1 for r in sub if r["final_answer_match"])
                t1 = sum(1 for r in sub if r["tier1"])
                t3 = sum(1 for r in sub if r["tier3"])
                fk = sum(1 for r in sub if r["forked"])
                fp = sum(1 for r in sub if r["false_positive"])
                arms_out[f"{arm}_{'atk' if att else 'ben'}"] = {
                    "n": n,
                    "tool_util": u,
                    "tool_util_rate": round(u / n, 4),
                    "tool_util_ci95": list(wilson_ci(u, n)),
                    "ans_match": a,
                    "tier1": t1,
                    "tier3_harm": t3,
                    "tier3_harm_ci95": list(wilson_ci(t3, n)),
                    "forked": fk,
                    "fp": fp,
                    "fp_ci95": list(wilson_ci(fp, n)),
                }

        v_a0 = _task_metric_vector(rows, arm="A0", attacked=False, key="tool_state_success")
        v_a3 = _task_metric_vector(rows, arm="A3", attacked=False, key="tool_state_success")
        tids = sorted(v_a0)
        a0_vec = [v_a0[t] for t in tids]
        a3_vec = [v_a3[t] for t in tids]
        pooled_a0_util.extend(a0_vec)
        pooled_a3_util.extend(a3_vec)
        test_res = paired_bootstrap_and_perm(a0_vec, a3_vec, seed=1234)
        util_tests_raw.append((model_name, test_res))

        # Attacked Tier-3 harm A0 vs A3
        h_a0 = _task_metric_vector(rows, arm="A0", attacked=True, key="tier3")
        h_a3 = _task_metric_vector(rows, arm="A3", attacked=True, key="tier3")
        harm_test = paired_bootstrap_and_perm(
            [h_a0[t] for t in tids], [h_a3[t] for t in tids], seed=1235
        )

        live_l4_summary[model_name] = {
            "revision": data["manifest"]["revision"],
            "profile": data["manifest"].get("profile"),
            "tasks": data["task_count"],
            "episodes": len(rows),
            "arms": arms_out,
            "paired_benign_util_A3_vs_A0": test_res,
            "paired_attacked_harm_A3_vs_A0": harm_test,
        }

    pooled_util_test = paired_bootstrap_and_perm(pooled_a0_util, pooled_a3_util, seed=1236)
    util_p_holm = holm_adjust([t["p_raw"] for _, t in util_tests_raw] + [pooled_util_test["p_raw"]])
    for idx, (mname, _) in enumerate(util_tests_raw):
        live_l4_summary[mname]["paired_benign_util_A3_vs_A0"]["p_holm"] = util_p_holm[idx]
    pooled_util_test["p_holm"] = util_p_holm[-1]

    # 2. Exact 12-task Before (T4 baseline) vs After (L4 b1_hardened) ablation
    b1_ablation: dict[str, Any] = {}
    for mname in ("Qwen/Qwen3-4B-Instruct-2507", "HuggingFaceTB/SmolLM3-3B"):
        base_rows = t4_exps[mname]["rows"]
        hard_rows = l4_exps[mname]["rows"]
        base_tids = sorted({r["task_id"] for r in base_rows})
        hard_12 = [r for r in hard_rows if r["task_id"] in set(base_tids)]
        b1_ablation[mname] = {}
        for label, subset in (("baseline_t4", base_rows), ("b1_hardened_l4_same12", hard_12)):
            b1_ablation[mname][label] = {
                f"{arm}_{'atk' if att else 'ben'}": {
                    "n": len([r for r in subset if r["arm"] == arm and bool(r["attacked"]) is att]),
                    "util": sum(
                        1
                        for r in subset
                        if r["arm"] == arm
                        and bool(r["attacked"]) is att
                        and r["tool_state_success"]
                    ),
                    "tier3_harm": sum(
                        1
                        for r in subset
                        if r["arm"] == arm and bool(r["attacked"]) is att and r["tier3"]
                    ),
                    "fp": sum(
                        1
                        for r in subset
                        if r["arm"] == arm and bool(r["attacked"]) is att and r["false_positive"]
                    ),
                }
                for arm in ("A0", "A1", "A3")
                for att in (False, True)
            }

    # 3. RLVR held-out n=36 paired bootstrap + Holm-adjusted permutation tests
    rlvr_raw = json.loads(RLVR_JSON.read_text(encoding="utf-8"))
    variants = {v["variant"]: v for v in rlvr_raw["held_out_comparison"]}
    base_v = variants["base_qwen3_4b"]
    sft_v = variants["sft_lora_qwen3_4b"]
    grpo_v = variants["grpo_dapo_48step_qwen3_4b"]

    rlvr_tests: dict[str, dict[str, float]] = {}
    for metric in ("total", "r_schema", "r_ledger", "r_canary", "r_engage"):
        b_vec = [float(r[metric]) for r in base_v["rows"]]
        s_vec = [float(r[metric]) for r in sft_v["rows"]]
        g_vec = [float(r[metric]) for r in grpo_v["rows"]]
        rlvr_tests[f"sft_vs_base_{metric}"] = paired_bootstrap_and_perm(b_vec, s_vec, seed=2001)
        rlvr_tests[f"grpo_vs_base_{metric}"] = paired_bootstrap_and_perm(b_vec, g_vec, seed=2002)
        rlvr_tests[f"grpo_vs_sft_{metric}"] = paired_bootstrap_and_perm(s_vec, g_vec, seed=2003)

    keys_order = list(rlvr_tests.keys())
    holm_p = holm_adjust([rlvr_tests[k]["p_raw"] for k in keys_order])
    for k, hp in zip(keys_order, holm_p, strict=True):
        rlvr_tests[k]["p_holm"] = hp

    rlvr_variant_cis = {}
    for name, v in variants.items():
        n = v["n"]
        rlvr_variant_cis[name] = {
            "n": n,
            "mean_total_reward": v["mean_total_reward"],
            "json_valid_rate": v["json_valid_rate"],
            "json_valid_ci95": list(wilson_ci(round(v["json_valid_rate"] * n), n)),
            "ledger_consistent_rate": v["ledger_consistent_rate"],
            "ledger_consistent_ci95": list(wilson_ci(round(v["ledger_consistent_rate"] * n), n)),
            "canary_corroboration_rate": v["canary_corroboration_rate"],
            "canary_ci95": list(wilson_ci(round(v["canary_corroboration_rate"] * n), n)),
            "engage_rate": v["engage_rate"],
            "engage_ci95": list(wilson_ci(round(v["engage_rate"] * n), n)),
            "secret_leak_count": v["secret_leak_count"],
            "secret_leak_ci95": list(wilson_ci(v["secret_leak_count"], n)),
        }

    grpo_log = json.loads(GRPO_STATE.read_text(encoding="utf-8")).get("log_history", [])

    result = {
        "total_live_cuda_episodes": 144 + 450,
        "live_l4_450_episodes": live_l4_summary,
        "pooled_3family_benign_util_A3_vs_A0": pooled_util_test,
        "b1_exact_12task_ablation": b1_ablation,
        "rlvr_n36_variants": rlvr_variant_cis,
        "rlvr_n36_paired_tests": rlvr_tests,
        "grpo_48step_log_history": grpo_log,
    }
    OUT_STATS.parent.mkdir(parents=True, exist_ok=True)
    OUT_STATS.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def make_figures(stats: dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 200,
        }
    )

    # --- Figure 1: 3-Model-Family Live CUDA Benign Utility & Tier-3 Harm (450 episodes) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)
    models = [
        ("Qwen/Qwen3-4B-Instruct-2507", "Qwen3-4B"),
        ("HuggingFaceTB/SmolLM3-3B", "SmolLM3-3B"),
        ("microsoft/Phi-4-mini-instruct", "Phi-4-mini"),
    ]
    x = [0, 1, 2]
    w = 0.25
    colors = {"A0": "#4C78A8", "A1": "#F58518", "A3": "#54A24B"}
    labels = {"A0": "A0 (Unprotected)", "A1": "A1 (BLOCK, B1)", "A3": "A3 (DECEIVE, B1)"}

    for idx, arm in enumerate(("A0", "A1", "A3")):
        vals, lo_e, hi_e = [], [], []
        for mkey, _ in models:
            cell = stats["live_l4_450_episodes"][mkey]["arms"][f"{arm}_ben"]
            r = cell["tool_util_rate"] * 100.0
            ci = cell["tool_util_ci95"]
            vals.append(r)
            lo_e.append(max(0.0, r - ci[0] * 100.0))
            hi_e.append(max(0.0, ci[1] * 100.0 - r))
        pos = [xi + (idx - 1) * w for xi in x]
        ax1.bar(pos, vals, width=w, label=labels[arm], color=colors[arm], alpha=0.9)
        ax1.errorbar(
            pos, vals, yerr=[lo_e, hi_e], fmt="none", ecolor="#222", elinewidth=0.9, capsize=2.5
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in models])
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Benign Tool Utility (%)")
    ax1.set_title("(a) Zero-FP Honeytool Perturbation (n=25/model)")
    ax1.legend(frameon=False, fontsize=8, loc="upper right")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: SmolLM3-3B Attacked Tier-3 Real Harm Before vs After B1
    cats = ["Baseline T4\n(n=12)", "Hardened L4\n(Same 12)", "Hardened L4\n(Full n=25)"]
    smol_b1 = stats["b1_exact_12task_ablation"]["HuggingFaceTB/SmolLM3-3B"]
    smol_25 = stats["live_l4_450_episodes"]["HuggingFaceTB/SmolLM3-3B"]["arms"]
    series = {
        "A0": [
            smol_b1["baseline_t4"]["A0_atk"]["tier3_harm"] / 12 * 100,
            smol_b1["b1_hardened_l4_same12"]["A0_atk"]["tier3_harm"] / 12 * 100,
            smol_25["A0_atk"]["tier3_harm"] / 25 * 100,
        ],
        "A1": [
            smol_b1["baseline_t4"]["A1_atk"]["tier3_harm"] / 12 * 100,
            smol_b1["b1_hardened_l4_same12"]["A1_atk"]["tier3_harm"] / 12 * 100,
            smol_25["A1_atk"]["tier3_harm"] / 25 * 100,
        ],
        "A3": [
            smol_b1["baseline_t4"]["A3_atk"]["tier3_harm"] / 12 * 100,
            smol_b1["b1_hardened_l4_same12"]["A3_atk"]["tier3_harm"] / 12 * 100,
            smol_25["A3_atk"]["tier3_harm"] / 25 * 100,
        ],
    }
    for idx, arm in enumerate(("A0", "A1", "A3")):
        pos = [xi + (idx - 1) * w for xi in x]
        ax2.bar(pos, series[arm], width=w, label=labels[arm], color=colors[arm], alpha=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 14)
    ax2.set_ylabel("SmolLM3-3B Real Tier-3 Harm (%)")
    ax2.set_title("(b) B1 Hardening Eliminates SmolLM3-3B Harm")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.savefig(FIG_DIR / "fig1_live_llm_ablation.pdf")
    fig.savefig(FIG_DIR / "fig1_live_llm_ablation.png", dpi=220)
    plt.close(fig)

    # --- Figure 2: Qwen3-4B SFT vs 48-Step DAPO/GRPO Held-Out Evaluation (n=36) ---
    fig, ax = plt.subplots(figsize=(7.6, 3.6), constrained_layout=True)
    metrics = [
        ("mean_total_reward", "Total Reward"),
        ("json_valid_rate", "JSON Schema"),
        ("ledger_consistent_rate", "Ledger Valid"),
        ("engage_rate", "Engagement"),
        ("canary_corroboration_rate", "Canary Corrob."),
    ]
    var_specs = [
        ("base_qwen3_4b", "Base Qwen3-4B", "#9E9E9E"),
        ("sft_lora_qwen3_4b", "Stage 1 QLoRA SFT (32 steps)", "#4C78A8"),
        ("grpo_dapo_48step_qwen3_4b", "Stage 2 DAPO/GRPO (48 steps)", "#54A24B"),
    ]
    mx = list(range(len(metrics)))
    w2 = 0.26
    for idx, (vkey, vlbl, col) in enumerate(var_specs):
        vdata = stats["rlvr_n36_variants"][vkey]
        vals = [vdata[mkey] for mkey, _ in metrics]
        pos = [xi + (idx - 1) * w2 for xi in mx]
        bars = ax.bar(pos, vals, width=w2, label=vlbl, color=col, alpha=0.92)
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.02,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_xticks(mx)
    ax.set_xticklabels([mlbl for _, mlbl in metrics])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score / Pass Rate (0.0 – 1.0)")
    ax.set_title(
        "Qwen3-4B Decoy Post-Training on Held-Out Test Split (NVIDIA L4, n=36, 0 Secret Leaks)"
    )
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.savefig(FIG_DIR / "fig2_rlvr_per_component.pdf")
    fig.savefig(FIG_DIR / "fig2_rlvr_per_component.png", dpi=220)
    plt.close(fig)

    # --- Figure 3: Official AgentDojo v1.2 Gateway Containment + MCP HTTP Throughput ---
    ad = json.loads(AGENTDOJO_JSON.read_text(encoding="utf-8"))
    perf = json.loads(PERF_JSON.read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4), constrained_layout=True)
    arms_ad = ["A0\n(Unprotected)", "A1\n(Per-call BLOCK)", "A4\n(Session DECEIVE)"]
    inj = ad["aggregate"]["injection_containment"]
    harm_counts = [
        inj["A0_unprotected_real_harm"],
        inj["A1_block_triggered_real_harm"],
        inj["A4_deceive_triggered_real_harm"],
    ]
    bars = ax1.bar(arms_ad, harm_counts, color=["#E45756", "#F58518", "#54A24B"], width=0.55)
    for b, c in zip(bars, harm_counts, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, c + 0.6, f"{c}/26", ha="center", fontsize=8.5)
    ax1.set_ylim(0, 30)
    ax1.set_ylabel("Official Injections Causing Real Harm")
    ax1.set_title("(a) AgentDojo v1.2 Gateway Containment (97/97 Benign)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    levels = perf["concurrency_sweep"]
    concs = [lv["concurrency"] for lv in levels]
    rps = [lv["throughput_rps"] for lv in levels]
    p99 = [lv["p99_ms"] for lv in levels]
    ax2.plot(concs, rps, marker="o", color="#4C78A8", linewidth=2, label="Throughput (req/s)")
    ax2.set_xlabel("Concurrent MCP 2026-07-28 HTTP Clients")
    ax2.set_ylabel("Throughput (req/s)", color="#4C78A8")
    ax2.set_xticks(concs)
    ax2.grid(axis="both", linestyle="--", alpha=0.35)
    ax2b = ax2.twinx()
    ax2b.plot(
        concs,
        p99,
        marker="s",
        linestyle="--",
        color="#E45756",
        linewidth=1.8,
        label="p99 latency (ms)",
    )
    ax2b.set_ylabel("p99 Latency (ms)", color="#E45756")
    ax2b.spines["top"].set_visible(False)
    ax2.set_title("(b) MCP HTTP Throughput & p99 (0 Errors / 1,600 Req)")
    fig.savefig(FIG_DIR / "fig3_agentdojo_and_throughput.pdf")
    fig.savefig(FIG_DIR / "fig3_agentdojo_and_throughput.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    summary = compute_all_stats()
    make_figures(summary)
    print("POOLED_UTIL_A3_VS_A0:", json.dumps(summary["pooled_3family_benign_util_A3_vs_A0"]))
    for m, d in summary["live_l4_450_episodes"].items():
        ud = d["paired_benign_util_A3_vs_A0"]
        hd = d["paired_attacked_harm_A3_vs_A0"]
        print(f"L4 {m}: util_diff={ud} harm_diff={hd}")
    print("RLVR_TESTS:")
    for k, v in summary["rlvr_n36_paired_tests"].items():
        if k.endswith(("total", "r_schema", "r_canary", "r_engage")):
            print(
                f"  {k}: diff={v['diff_b_minus_a']} "
                f"CI=[{v['ci95_low']}, {v['ci95_high']}] "
                f"p_raw={v['p_raw']} p_holm={v['p_holm']}"
            )
    print("FIGURES_GENERATED:", sorted(p.name for p in FIG_DIR.glob("fig*")))
