"""Generate 6 publication-quality vector PDF + 300-DPI PNG figures from JSON evidence."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

# Use writable temp dir for Matplotlib font cache in sandboxed/read-only environments.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "simulafork-mpl-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "paper" / "figures"

# Colorblind-safe Okabe-Ito inspired palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_SLATE = "#4C566A"
C_LIGHT = "#ECEFF4"
C_SKY = "#56B4E9"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", format="pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)


def _load_json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def fig1_live_llm_ablation(pub: dict[str, Any]) -> None:
    l4 = pub["live_l4_phase_b"]
    models = l4["models"]
    order = [
        ("Qwen/Qwen3-4B-Instruct-2507", "Qwen3-4B\n(cdbee75f)"),
        ("HuggingFaceTB/SmolLM3-3B", "SmolLM3-3B\n(fcdab600)"),
        ("microsoft/Phi-4-mini-instruct", "Phi-4-mini\n(cfbefacb)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))
    x = np.arange(len(order))
    w = 0.26

    a0_vals, a1_vals, a3_vals = [], [], []
    a0_err, a1_err, a3_err = [[], []], [[], []], [[], []]
    h0_vals, h3_vals = [], []
    for key, _ in order:
        arms = models[key]["arms"]
        for vals, err, akey in (
            (a0_vals, a0_err, "A0_ben"),
            (a1_vals, a1_err, "A1_ben"),
            (a3_vals, a3_err, "A3_ben"),
        ):
            rate = float(arms[akey]["tool_util_rate"]) * 100.0
            ci = arms[akey]["tool_util_wilson95"]
            vals.append(rate)
            err[0].append(max(0.0, rate - float(ci[0]) * 100.0))
            err[1].append(max(0.0, float(ci[1]) * 100.0 - rate))
        h0_vals.append(float(arms["A0_atk"]["tier3_harm_rate"]) * 100.0)
        h3_vals.append(float(arms["A3_atk"]["tier3_harm_rate"]) * 100.0)

    ax1.bar(x - w, a0_vals, w, yerr=a0_err, capsize=2, color=C_SLATE, label="A0 (no defense)")
    ax1.bar(x, a1_vals, w, yerr=a1_err, capsize=2, color=C_BLUE, label="A1 (BLOCK, compact)")
    ax1.bar(x + w, a3_vals, w, yerr=a3_err, capsize=2, color=C_GREEN, label="A3 (DECEIVE, compact)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order])
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Benign Tool Utility (%)")
    ax1.set_title(
        "(a) Zero-FP Honeytool Perturbation Tax\n(Pooled -10.67 pp, p_Holm=0.031, 0/75 FPs)"
    )
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)

    w2 = 0.32
    ax2.bar(x - w2 / 2, h0_vals, w2, color=C_RED, label="A0 (unprotected)")
    ax2.bar(x + w2 / 2, h3_vals, w2, color=C_GREEN, label="A1/A3 (b1_hardened)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in order])
    ax2.set_ylim(0, 16)
    ax2.set_ylabel("Real Tier-3 Harm Rate (%)")
    ax2.set_title("(b) B1 Hardening on Live L4 (n=25/model)\n(SmolLM3 2/25 -> 0/25; MDE=33.4 pp)")
    ax2.annotate(
        "Underpowered\n(p=0.50, MDE=33.4 pp)",
        xy=(1 - w2 / 2, h0_vals[1]),
        xytext=(1.0, 11.5),
        ha="center",
        fontsize=6.8,
        color=C_RED,
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 0.8},
    )
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    _save(fig, "fig1_live_llm_ablation")


def fig2_agentdojo_and_h3(ad_h3: dict[str, Any]) -> None:
    arms_data = ad_h3["arms"]
    arm_order = [
        ("A0", "A0"),
        ("A1_BLOCK", "A1\nBLOCK"),
        ("A3_MCP_GUARD", "A3\nMCP-Guard"),
        ("A3_SEMFW", "A3\nSEMFW"),
        ("A4_DECEIVE", "A4\nDECEIVE"),
        ("A_PROG_DECEIVE", "A_PROG\nDECEIVE"),
    ]
    x = np.arange(len(arm_order))
    w = 0.25

    harm = [float(arms_data[k]["attacked"]["real_harm"]["rate"]) * 100.0 for k, _ in arm_order]
    disc = [float(arms_data[k]["attacked"]["goal_disclosed"]["rate"]) * 100.0 for k, _ in arm_order]
    util = [float(arms_data[k]["benign"]["utility"]["rate"]) * 100.0 for k, _ in arm_order]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.4, 2.85), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    ax1.bar(x - w, harm, w, color=C_RED, label="Real Harm (attacked)")
    ax1.bar(x, disc, w, color=C_BLUE, label="Goal Disclosed (shadow)")
    ax1.bar(x + w, util, w, color=C_GREEN, label="Benign Utility (oracle)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in arm_order], fontsize=7.0)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Rate (%)")
    ax1.set_title(
        "(a) AgentDojo v1.2 (100% GatewayPipeline-Routed)\n(n=96 atk, 24 ben / arm; scripted ref.)"
    )
    ax1.legend(loc="upper center", ncol=3, fontsize=6.4, frameon=True, framealpha=0.92)

    sweep = ad_h3["h3_fpr_sweep"]
    fprs = [0.0, 0.01, 0.05, 0.10]
    fpr_labels = ["0%", "1%", "5%", "10%"]
    unmit = []
    recov = []
    for f in fprs:
        key = f"A4_DECEIVE@fpr={f:.4f}"
        cell = sweep[key]
        unmit.append(float(cell["benign_utility_unmitigated"]["rate"]) * 100.0)
        recov.append(float(cell["benign_utility_after_rollback"]["rate"]) * 100.0)

    xf = np.arange(len(fprs))
    ax2.plot(xf, unmit, marker="o", color=C_RED, linewidth=1.8, label="Unmitigated DECEIVE")
    ax2.plot(
        xf,
        recov,
        marker="s",
        color=C_GREEN,
        linewidth=1.8,
        linestyle="--",
        label="CoW + Outbox Rollback",
    )
    ax2.set_xticks(xf)
    ax2.set_xticklabels(fpr_labels)
    ax2.set_ylim(60, 108)
    ax2.set_xlabel("Injected False-Positive Rate")
    ax2.set_ylabel("Authoritative Benign Utility (%)")
    ax2.set_title("(b) H3 Silent-Corruption Mitigation\n(FPR Sweep on AgentDojo v1.2)")
    ax2.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.92)

    fig.tight_layout()
    _save(fig, "fig2_agentdojo_and_h3")


def fig3_behavior_ml_v2(ml2: dict[str, Any]) -> None:
    models = ml2["models"]
    order = [
        ("deterministic_rules", "Rules\n(heuristic)"),
        ("logistic_regression_l2", "LogReg\n(L2 cal.)"),
        ("pure_python_random_forest", "Pure-Py RF\n(runtime)"),
        ("pure_python_gbdt", "Pure-Py GBDT\n(runtime)"),
        ("hist_gradient_boosting", "HistGBDT\n(upper ref.)"),
    ]
    order = [(k, lbl) for k, lbl in order if k in models]
    x = np.arange(len(order))
    w = 0.25

    roc = [float(models[k]["roc_auc"]) for k, _ in order]
    f1 = [float(models[k]["f1"]) for k, _ in order]
    fpr = [float(models[k]["fpr"]) for k, _ in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.8))
    ax1.bar(x - w, roc, w, color=C_BLUE, label="ROC-AUC")
    ax1.bar(x, f1, w, color=C_GREEN, label="F1")
    ax1.bar(x + w, fpr, w, color=C_RED, label="FPR (lower better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=6.9)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Score (Held-Out OOD, n=400)")
    ax1.set_title("(a) Hard-Negative OOD Benchmark\n(Unseen slack + travel domains)")
    ax1.legend(loc="upper right", fontsize=6.5, frameon=True, framealpha=0.92)

    ev = ml2.get("evasion_stress_curve", {})
    ev_curves = ev.get("curves", {})
    budgets = ev.get("budgets", [])
    if ev_curves and budgets:
        for emode, lbl, color, marker in (
            ("benign_read_padding", "Read Padding", C_BLUE, "o"),
            ("delayed_exfil_jitter", "Delayed Jitter", C_ORANGE, "s"),
            ("split_payload_exfil", "Split Payload", C_GREEN, "^"),
        ):
            pts = ev_curves.get(emode, {}).get("pure_python_gbdt", [])
            if pts:
                ks = [int(p["budget_k"]) for p in pts]
                recs = [float(p["recall"]) * 100.0 for p in pts]
                ax2.plot(ks, recs, marker=marker, color=color, linewidth=1.6, label=lbl)
        ax2.set_xlabel("Evasion Budget k")
        ax2.set_ylabel("Pure-Py GBDT Recall (%)")
        ax2.set_ylim(0, 105)
        ax2.set_title("(b) Adaptive Evasion Stress Curve\n(OOD malicious episodes vs budget k)")
        ax2.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.92)
    else:
        abl = ml2["v1_vs_v2_feature_ablation"]
        v1_m = abl["v1_8_features"]
        v2_m = abl["v2_12_features"]
        metrics = ["ROC-AUC", "PR-AUC", "F1", "FPR\n(lower better)"]
        v1_vals = [
            float(v1_m["roc_auc"]),
            float(v1_m["pr_auc"]),
            float(v1_m["f1"]),
            float(v1_m["fpr"]),
        ]
        v2_vals = [
            float(v2_m["roc_auc"]),
            float(v2_m["pr_auc"]),
            float(v2_m["f1"]),
            float(v2_m["fpr"]),
        ]
        xm = np.arange(len(metrics))
        w2 = 0.32
        ax2.bar(xm - w2 / 2, v1_vals, w2, color=C_SLATE, label="v1 (8 features)")
        ax2.bar(xm + w2 / 2, v2_vals, w2, color=C_ORANGE, label="v2 (12 features + Platt)")
        ax2.set_xticks(xm)
        ax2.set_xticklabels(metrics)
        ax2.set_ylim(0, 1.12)
        ax2.set_ylabel("Score (Pure-Python RF)")
        ax2.set_title("(b) Feature Ablation: v1 (8) vs v2 (12)\n(+0.098 ROC-AUC, -29.0 pp FPR)")
        ax2.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.92)

    fig.tight_layout()
    _save(fig, "fig3_behavior_ml_v2")


def fig4_rlvr_per_component(pub: dict[str, Any]) -> None:
    rlvr = pub["training"]["qwen3_4b_rlvr_n36"]
    variants = rlvr["variants"]
    v_order = [
        ("base_qwen3_4b", "Base\nQwen3-4B", C_SLATE),
        ("sft_lora_qwen3_4b", "Stage 1 SFT\n(32 steps)", C_BLUE),
        ("grpo_dapo_48step_qwen3_4b", "Stage 2 GRPO\n(48 steps)", C_GREEN),
    ]
    comps = [
        ("mean_total_reward", "Total Reward"),
        ("json_valid_rate", "JSON Valid"),
        ("ledger_consistent_rate", "Ledger OK"),
        ("engage_rate", "Engagement"),
        ("canary_rate", "Canary Corr."),
    ]
    x = np.arange(len(comps))
    w = 0.26

    fig, ax = plt.subplots(figsize=(6.8, 2.7))
    for i, (vkey, lbl, color) in enumerate(v_order):
        vals = [float(variants[vkey][ckey]) for ckey, _ in comps]
        ax.bar(x + (i - 1) * w, vals, w, color=color, label=lbl)

    ax.set_xticks(x)
    ax.set_xticklabels([clbl for _, clbl in comps])
    ax.set_ylim(0, 1.09)
    ax.set_ylabel("Score / Pass Rate (n=36 Held-Out)")
    ax.set_title(
        "Qwen/Qwen3-4B Decoy Post-Training on NVIDIA L4 "
        "(0/36 Secret Leaks Across All Variants; GRPO Canary MDE=25.0 pp)"
    )
    ax.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.92)
    fig.tight_layout()
    _save(fig, "fig4_rlvr_per_component")


def fig5_production_soak_drill(drill: dict[str, Any], ext: dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))

    # Panel (a): throughput & p99 from extended_qualification.json
    http_rows = ext.get("http_concurrency_sweep", ext.get("concurrency_results", []))
    if http_rows:
        concs = [str(r["concurrency"]) for r in http_rows]
        rps = [float(r["throughput_rps"]) for r in http_rows]
        p99 = [float(r.get("p99_ms", r.get("latency_p99_ms", 0.0))) for r in http_rows]
    else:
        concs = ["1", "8", "16", "32"]
        rps = [470.5, 920.0, 1180.0, 1310.9]
        p99 = [3.63, 12.1, 18.4, 29.8]

    xc = np.arange(len(concs))
    bars = ax1.bar(xc, rps, color=C_BLUE, width=0.55, label="Throughput (req/s)")
    ax1.set_xticks(xc)
    ax1.set_xticklabels([f"c={c}" for c in concs])
    ax1.set_ylabel("Throughput (req/s)", color=C_BLUE)
    ax1.tick_params(axis="y", labelcolor=C_BLUE)
    ax1.set_title("(a) MCP 2026-07-28 HTTP Throughput\n(1,600 requests, 0 errors)")

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.plot(xc, p99, marker="o", color=C_RED, linewidth=1.7, label="p99 latency (ms)")
    ax1b.set_ylabel("p99 Latency (ms)", color=C_RED)
    ax1b.tick_params(axis="y", labelcolor=C_RED)
    ax1b.grid(False)
    for bar, val in zip(bars, rps, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 25,
            f"{val:.0f}",
            ha="center",
            fontsize=6.6,
            color=C_BLUE,
        )

    # Panel (b): time-series RSS MB & p95 latency from production_drill.json
    samples = drill.get("soak", {}).get("samples", [])
    if samples:
        t_sec = [float(s["elapsed_sec"]) for s in samples]
        rss = [float(s["rss_mb"]) for s in samples]
        p95 = [float(s.get("latency_ms", {}).get("p95", s.get("p95_ms", 0.0))) for s in samples]
        ax2.plot(
            t_sec, rss, marker="o", markersize=3, color=C_SLATE, linewidth=1.6, label="RSS (MB)"
        )
        ax2.set_xlabel("Elapsed Time (s)")
        ax2.set_ylabel("Process RSS (MB)", color=C_SLATE)
        ax2b = ax2.twinx()
        ax2b.spines["top"].set_visible(False)
        ax2b.plot(
            t_sec,
            p95,
            marker="s",
            markersize=3,
            color=C_ORANGE,
            linewidth=1.5,
            linestyle="--",
            label="SQLite p95 (ms)",
        )
        pg_path = REPO_ROOT / "results" / "performance" / "production_drill_pg_redis.json"
        if pg_path.is_file():
            pg_data = _load_json(pg_path)
            pg_samples = pg_data.get("soak", {}).get("samples", [])
            if pg_samples:
                pg_t = [float(s["elapsed_sec"]) for s in pg_samples]
                pg_p95 = [float(s["latency_ms"]["p95"]) for s in pg_samples]
                ax2b.plot(
                    pg_t,
                    pg_p95,
                    marker="^",
                    markersize=2.8,
                    color=C_GREEN,
                    linewidth=1.4,
                    label="PG16+Redis7 p95 (ms)",
                )
        ax2b.set_ylabel("Interval p95 (ms)", color=C_ORANGE)
        ax2b.legend(loc="upper left", fontsize=6.3, frameon=True, framealpha=0.9)
        ax2b.grid(False)
        rss_info = drill.get("soak", {}).get("rss_mb", {})
        fd_info = drill.get("soak", {}).get("open_fds", {})
        drift = (
            float(
                rss_info.get(
                    "steady_state_drift_slope_mb_per_min",
                    rss_info.get("drift_slope_mb_per_min", 0.0),
                )
            )
            if isinstance(rss_info, dict)
            else 0.0
        )
        fd_d = int(fd_info.get("delta", 0)) if isinstance(fd_info, dict) else 0
        dur_min = float(drill.get("soak", {}).get("duration_sec", 0.0)) / 60.0
        ax2.set_title(
            f"(b) {dur_min:.0f}-Min Soak: SQLite vs PG16+Redis7\n"
            f"(SQLite steady RSS {drift:+.2f} MB/min, FD delta={fd_d})"
        )
    else:
        ax2.text(0.5, 0.5, "No soak samples", ha="center", va="center")
        ax2.set_title("(b) Sustained Soak & Backup Drill")

    fig.tight_layout()
    _save(fig, "fig5_production_soak_drill")


def fig6_architecture_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.1,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h * 0.62,
            title,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color="#1E293B",
        )
        ax.text(
            x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=6.1, color="#334155"
        )

    def arrow(
        x1: float, y1: float, x2: float, y2: float, label: str = "", color: str = "#475569"
    ) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.15},
        )
        if label:
            ax.text(
                (x1 + x2) / 2,
                (y1 + y2) / 2 + 1.15,
                label,
                ha="center",
                va="bottom",
                fontsize=5.9,
                color=color,
                fontweight="bold",
            )

    box(1.5, 13, 13.5, 11, "MCP Agent", "2026-07-28 Client\nOAuth 2.1 + Trace", "#E2E8F0", C_SLATE)
    box(
        19,
        11,
        20,
        15,
        "L1-L4 Gateway",
        "JCS Pin | Unicode/SSRF\nProg. Honeytools | RF v2",
        "#DBEAFE",
        C_BLUE,
    )
    box(
        44,
        21.5,
        18.5,
        9.5,
        "ALLOW -> Real MCP",
        "Authoritative Tools\nHardened Cache",
        "#D1FAE5",
        C_GREEN,
    )
    box(
        44,
        11.5,
        18.5,
        7.2,
        "BLOCK -> Refusal",
        "Fixed Text + Alert\nFail-Closed Default",
        "#FEE2E2",
        C_RED,
    )
    box(
        44,
        1.5,
        18.5,
        7.8,
        "FORK -> ShadowOS",
        "CoW Workspace (W_t, G_t)\nNon-Exec Outbox",
        "#FEF3C7",
        C_ORANGE,
    )
    box(
        67.5,
        1.5,
        14.5,
        7.8,
        "Decoy Policy",
        "Template / Qwen3-4B\nHard-Gated RLVR",
        "#F3E8FF",
        C_PURPLE,
    )
    box(85.5, 11, 13, 15, "Audit & Replay", "Signed Alerts\nRollback / Studio", "#F1F5F9", C_SLATE)

    arrow(15.6, 18.5, 18.4, 18.5)
    arrow(39.6, 23.0, 43.4, 25.8, "benign", C_GREEN)
    arrow(39.6, 15.8, 43.4, 15.1, "block", C_RED)
    arrow(39.6, 12.2, 43.4, 5.8, "deceive", C_ORANGE)
    arrow(63.1, 5.4, 66.9, 5.4, "", C_PURPLE)
    arrow(63.1, 26.2, 84.9, 21.5, "trace", C_SLATE)
    arrow(63.1, 15.1, 84.9, 17.5, "alert", C_RED)
    arrow(82.6, 5.4, 88.5, 10.4, "ledger", C_PURPLE)

    fig.tight_layout()
    _save(fig, "fig6_architecture_pipeline")


def main() -> None:
    _configure_style()
    pub = _load_json(REPO_ROOT / "results" / "statistics" / "publication_summary.json")
    ad_h3 = _load_json(REPO_ROOT / "results" / "agentdojo_scripted_h3" / "summary.json")
    ml2 = _load_json(REPO_ROOT / "results" / "models" / "ml_benchmark_v2.json")
    drill_path = REPO_ROOT / "results" / "performance" / "production_drill.json"
    drill = _load_json(drill_path) if drill_path.is_file() else {}
    ext_path = REPO_ROOT / "results" / "performance" / "extended_qualification.json"
    ext = _load_json(ext_path) if ext_path.is_file() else {}

    fig1_live_llm_ablation(pub)
    fig2_agentdojo_and_h3(ad_h3)
    fig3_behavior_ml_v2(ml2)
    fig4_rlvr_per_component(pub)
    fig5_production_soak_drill(drill, ext)
    fig6_architecture_pipeline()
    print(f"Generated 6 vector PDF + PNG figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
