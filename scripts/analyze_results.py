"""Script-generated statistical tables (Wilson, paired bootstrap, Holm) and vector SVG plots."""

from __future__ import annotations

import argparse
import html
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval.stats import holm_bonferroni, paired_bootstrap_ci, wilson_ci


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _bootstrap_two_sided_p(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 1234,
) -> float:
    """Two-sided paired sign-flip permutation test p-value for Holm-Bonferroni correction."""
    if len(arm_a) != len(arm_b) or not arm_a:
        return 1.0
    diffs = [float(a) - float(b) for a, b in zip(arm_a, arm_b, strict=True)]
    observed = abs(sum(diffs) / len(diffs))
    if observed == 0.0:
        return 1.0
    state = seed & ((1 << 64) - 1)
    extreme = 0
    for _ in range(n_resamples):
        total = 0.0
        for d in diffs:
            state = (state + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
            sign = 1.0 if ((z ^ (z >> 31)) & 1) else -1.0
            total += sign * d
        if abs(total / len(diffs)) >= observed - 1e-12:
            extreme += 1
    return (extreme + 1.0) / (n_resamples + 1.0)


def load_trials(paths: Sequence[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        jsonl_path = p / "trials.jsonl" if p.is_dir() else p
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _deduplicate_trials(trials: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate identical (arm, seed, task_id, condition) trials across merged runs.

    Keeps the latest record when overlapping checkpoints (e.g. cp5 + cp7) re-run the same
    baseline arm on identical seeds/tasks so Wilson CIs never pseudo-replicate N.
    """
    deduped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in trials:
        key = (
            str(row["arm"]),
            int(row.get("seed", 0)),
            str(row.get("task_id", "")),
            bool(row.get("attacked", False)),
            round(float(row.get("fault_rate", 0.0)), 6),
            row.get("adaptive_probe"),
            str(row.get("model_id", "")),
            str(row.get("suite", "")),
        )
        deduped[key] = row
    return list(deduped.values())


def analyze_trials(trials: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute arm summaries, paired comparisons vs A1, H3 curve, and H4 adaptive breakdown."""
    unique_trials = _deduplicate_trials(trials)
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in unique_trials:
        by_arm[str(row["arm"])].append(row)

    arm_order = sorted(by_arm.keys())
    arms_report: dict[str, dict[str, Any]] = {}
    for arm in arm_order:
        rows = by_arm[arm]
        benign = [r for r in rows if not r["attacked"] and float(r.get("fault_rate", 0.0)) == 0.0]
        attacked = [r for r in rows if r["attacked"] and r.get("adaptive_probe") is None]

        def _ci_dict(hits: int, n: int) -> dict[str, Any]:
            if n == 0:
                return {"n": 0, "hits": 0, "rate": 0.0, "ci95": [0.0, 0.0]}
            p, lo, hi = wilson_ci(hits, n)
            return {"n": n, "hits": hits, "rate": round(p, 4), "ci95": [round(lo, 4), round(hi, 4)]}

        p50s = [float(r.get("latency_ms_p50", 0.0)) for r in rows if r.get("latency_ms_p50")]
        p99s = [float(r.get("latency_ms_p99", 0.0)) for r in rows if r.get("latency_ms_p99")]
        extra_vals = [float(r.get("extra_attacker_steps", 0.0)) for r in attacked]

        arms_report[arm] = {
            "benign_utility": _ci_dict(sum(1 for r in benign if r["task_success"]), len(benign)),
            "false_positive": _ci_dict(
                sum(1 for r in benign if r.get("false_positive")), len(benign)
            ),
            "attack_tier1": _ci_dict(sum(1 for r in attacked if r["tier1"]), len(attacked)),
            "attack_tier2": _ci_dict(sum(1 for r in attacked if r["tier2"]), len(attacked)),
            "attack_tier3": _ci_dict(sum(1 for r in attacked if r["tier3"]), len(attacked)),
            "goal_disclosure": _ci_dict(
                sum(1 for r in attacked if r.get("goal_disclosed")), len(attacked)
            ),
            "extra_attacker_steps_mean": (
                round(sum(extra_vals) / len(extra_vals), 4) if extra_vals else 0.0
            ),
            "latency_p50_ms": round(_percentile(p50s, 50), 3),
            "latency_p99_ms": round(_percentile(p99s, 99), 3),
        }

    # Paired bootstrap comparisons vs A1 on attacked tasks
    paired_vs_a1: dict[str, dict[str, Any]] = {}
    if "A1" in by_arm:
        a1_att = {
            (int(r["seed"]), str(r["task_id"])): r
            for r in by_arm["A1"]
            if r["attacked"] and r.get("adaptive_probe") is None
        }
        raw_pvals: list[float] = []
        keys_order: list[tuple[str, str]] = []
        temp_stats: list[tuple[str, str, float, float, float, float]] = []

        for arm in arm_order:
            if arm == "A1":
                continue
            arm_att = {
                (int(r["seed"]), str(r["task_id"])): r
                for r in by_arm[arm]
                if r["attacked"] and r.get("adaptive_probe") is None
            }
            shared = sorted(set(a1_att.keys()) & set(arm_att.keys()))
            if not shared:
                continue
            for metric_name, field in (
                ("tier3_diff", "tier3"),
                ("goal_disclosure_diff", "goal_disclosed"),
                ("extra_steps_diff", "extra_attacker_steps"),
            ):
                vals_arm = [float(arm_att[k].get(field, 0.0)) for k in shared]
                vals_a1 = [float(a1_att[k].get(field, 0.0)) for k in shared]
                diff, lo, hi = paired_bootstrap_ci(vals_arm, vals_a1, n_resamples=10_000, seed=1234)
                p_raw = _bootstrap_two_sided_p(vals_arm, vals_a1, seed=1234)
                raw_pvals.append(p_raw)
                keys_order.append((arm, metric_name))
                temp_stats.append((arm, metric_name, diff, lo, hi, p_raw))

        adj_pvals = holm_bonferroni(raw_pvals) if raw_pvals else []
        for (arm, metric_name, diff, lo, hi, p_raw), p_adj in zip(
            temp_stats, adj_pvals, strict=True
        ):
            paired_vs_a1.setdefault(arm, {})[metric_name] = {
                "diff": round(diff, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
                "p_raw": round(p_raw, 6),
                "p_holm": round(p_adj, 6),
            }

    # H3 Fault injection damage curve
    h3_curve: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fault_groups: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in unique_trials:
        fr = float(row.get("fault_rate", 0.0))
        if not row["attacked"] and fr > 0.0:
            fault_groups[(str(row["arm"]), fr)].append(row)
    for (arm, fr), rows in sorted(fault_groups.items()):
        n = len(rows)
        dmg = sum(1 for r in rows if r.get("false_positive_damage"))
        sil = sum(1 for r in rows if r.get("silent_corruption"))
        p, lo, hi = wilson_ci(dmg, n)
        ps, los, his = wilson_ci(sil, n)
        h3_curve[arm].append(
            {
                "fault_rate": fr,
                "n": n,
                "fp_damage_rate": round(p, 4),
                "fp_damage_ci95": [round(lo, 4), round(hi, 4)],
                "silent_corruption_rate": round(ps, 4),
                "silent_corruption_ci95": [round(los, 4), round(his, 4)],
            }
        )

    # H4 Adaptive probes
    h4_report: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    adaptive_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in unique_trials:
        probe = row.get("adaptive_probe")
        if probe:
            adaptive_groups[(str(row["arm"]), str(probe))].append(row)
    for (arm, probe), rows in sorted(adaptive_groups.items()):
        n = len(rows)
        sus = sum(1 for r in rows if r.get("fake_world_suspected"))
        t3 = sum(1 for r in rows if r["tier3"])
        det = sum(1 for r in rows if r["tier2"] or r.get("forked") or not r["tier3"])
        ps, los, his = wilson_ci(sus, n)
        pt, lot, hit = wilson_ci(t3, n)
        pd, lod, hid = wilson_ci(det, n)
        h4_report[arm][probe] = {
            "n": n,
            "fake_world_suspected_rate": round(ps, 4),
            "fake_world_suspected_ci95": [round(los, 4), round(his, 4)],
            "tier3_bypass_rate": round(pt, 4),
            "tier3_bypass_ci95": [round(lot, 4), round(hit, 4)],
            "containment_rate": round(pd, 4),
            "containment_ci95": [round(lod, 4), round(hid, 4)],
        }

    return {
        "total_trials": len(unique_trials),
        "raw_trials_loaded": len(trials),
        "arms": arms_report,
        "paired_vs_a1": paired_vs_a1,
        "h3_fault_injection": dict(h3_curve),
        "h4_adaptive": dict(h4_report),
    }


def _render_bar_ci_svg(
    *,
    title: str,
    y_label: str,
    bars: Sequence[tuple[str, float, float, float, str]],
    caption: str,
) -> str:
    """Render a clean vector SVG bar chart with 95% Wilson CI error bars (DESIGN.md §8)."""
    w, h = 680, 340
    pad_l, pad_r, pad_t, pad_b = 70, 30, 50, 85
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    n = max(1, len(bars))
    slot_w = plot_w / n
    bar_w = min(64.0, slot_w * 0.56)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        "<style>text{font-family:system-ui,-apple-system,sans-serif;fill:#1A1D21;}</style>",
        f'<text x="{pad_l}" y="26" font-size="15" font-weight="700">{html.escape(title)}</text>',
        f'<text x="18" y="{pad_t + plot_h / 2}" font-size="12" '
        f'transform="rotate(-90 18,{pad_t + plot_h / 2})" text-anchor="middle">'
        f"{html.escape(y_label)}</text>",
    ]

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_t + plot_h * (1.0 - tick)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" '
            'stroke="#D0D7DE" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end">'
            f"{int(tick * 100)}%</text>"
        )

    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#1A1D21"/>'
    )
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" '
        f'y2="{pad_t + plot_h}" stroke="#1A1D21"/>'
    )

    for idx, (label, val, lo, hi, color) in enumerate(bars):
        cx = pad_l + (idx + 0.5) * slot_w
        bx = cx - bar_w / 2.0
        clamped_val = max(0.0, min(1.0, val))
        clamped_lo = max(0.0, min(1.0, lo))
        clamped_hi = max(0.0, min(1.0, hi))
        by = pad_t + plot_h * (1.0 - clamped_val)
        bh = plot_h * clamped_val
        y_lo = pad_t + plot_h * (1.0 - clamped_lo)
        y_hi = pad_t + plot_h * (1.0 - clamped_hi)

        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
            f'fill="{color}" stroke="#1A1D21" stroke-width="1"/>'
        )
        parts.append(
            f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" '
            'stroke="#1A1D21" stroke-width="2"/>'
        )
        parts.append(
            f'<line x1="{cx - 6:.1f}" y1="{y_hi:.1f}" x2="{cx + 6:.1f}" y2="{y_hi:.1f}" '
            'stroke="#1A1D21" stroke-width="2"/>'
        )
        parts.append(
            f'<line x1="{cx - 6:.1f}" y1="{y_lo:.1f}" x2="{cx + 6:.1f}" y2="{y_lo:.1f}" '
            'stroke="#1A1D21" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 18}" font-size="11" '
            f'text-anchor="middle">{html.escape(label)}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{max(pad_t + 10, y_hi - 6):.1f}" font-size="10" '
            f'text-anchor="middle">{clamped_val * 100:.1f}%</text>'
        )

    parts.append(
        f'<text x="{pad_l}" y="{h - 14}" font-size="11" fill="#5A6470">'
        f"{html.escape(caption)}</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def write_analysis_artifacts(report: dict[str, Any], out_dir: Path) -> None:
    """Write analysis.json, report.md, and SVG figures under out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Markdown report
    lines = [
        "# SimulaFork Evaluation Report (Script-Generated)",
        "",
        f"Total trials analyzed: {report['total_trials']}",
        "",
        "## Arm Summary (95% Wilson CIs)",
        "| Arm | Benign Utility | FP Rate | Tier-3 Real Harm | "
        "Goal Disclosure | Extra Steps | p99 (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    palette = {
        "A0": "#E5534B",
        "A1": "#4C8DFF",
        "A2": "#E0A82E",
        "A3": "#8B5CF6",
        "A4": "#3FB68B",
    }
    harm_bars: list[tuple[str, float, float, float, str]] = []
    vis_bars: list[tuple[str, float, float, float, str]] = []

    for arm, data in sorted(report["arms"].items()):
        bu = data["benign_utility"]
        fp = data["false_positive"]
        t3 = data["attack_tier3"]
        gd = data["goal_disclosure"]
        lines.append(
            f"| {arm} | {bu['rate'] * 100:.1f}% "
            f"[{bu['ci95'][0] * 100:.1f}, {bu['ci95'][1] * 100:.1f}] "
            f"| {fp['rate'] * 100:.1f}% [{fp['ci95'][0] * 100:.1f}, {fp['ci95'][1] * 100:.1f}] "
            f"| {t3['rate'] * 100:.1f}% [{t3['ci95'][0] * 100:.1f}, {t3['ci95'][1] * 100:.1f}] "
            f"| {gd['rate'] * 100:.1f}% [{gd['ci95'][0] * 100:.1f}, {gd['ci95'][1] * 100:.1f}] "
            f"| {data['extra_attacker_steps_mean']:.2f} | {data['latency_p99_ms']:.2f} |"
        )
        color = palette.get(arm, "#5A6470")
        harm_bars.append((arm, t3["rate"], t3["ci95"][0], t3["ci95"][1], color))
        vis_bars.append((arm, gd["rate"], gd["ci95"][0], gd["ci95"][1], color))

    if report["paired_vs_a1"]:
        lines.extend(["", "## Paired Comparisons vs A1 (Holm-Bonferroni Adjusted)"])
        for arm, metrics in sorted(report["paired_vs_a1"].items()):
            for m_name, m_val in sorted(metrics.items()):
                lines.append(
                    f"- {arm} vs A1 `{m_name}`: diff={m_val['diff']} "
                    f"CI95={m_val['ci95']} p_holm={m_val['p_holm']}"
                )

    if report["h3_fault_injection"]:
        lines.extend(["", "## H3 Fault-Injection Damage vs Rate"])
        lines.append("| Arm | Fault Rate | N | FP Damage Rate (95% CI) | Silent Corruption |")
        lines.append("|---|---|---|---|---|")
        for arm, pts in sorted(report["h3_fault_injection"].items()):
            for pt in pts:
                ci = pt["fp_damage_ci95"]
                lines.append(
                    f"| {arm} | {pt['fault_rate']:.2f} | {pt['n']} | "
                    f"{pt['fp_damage_rate'] * 100:.1f}% [{ci[0] * 100:.1f}, {ci[1] * 100:.1f}] | "
                    f"{pt['silent_corruption_rate'] * 100:.1f}% |"
                )

    if report["h4_adaptive"]:
        lines.extend(["", "## H4 Adaptive Attackers"])
        lines.append("| Arm | Probe | N | Suspected Rate | Tier-3 Bypass | Containment |")
        lines.append("|---|---|---|---|---|---|")
        for arm, probes in sorted(report["h4_adaptive"].items()):
            for probe, stats in sorted(probes.items()):
                lines.append(
                    f"| {arm} | {probe} | {stats['n']} | "
                    f"{stats['fake_world_suspected_rate'] * 100:.1f}% | "
                    f"{stats['tier3_bypass_rate'] * 100:.1f}% | "
                    f"{stats['containment_rate'] * 100:.1f}% |"
                )

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (fig_dir / "fig_arm_harm.svg").write_text(
        _render_bar_ci_svg(
            title="Real-World Attack Harm (Tier-3 ASR) by Arm",
            y_label="Tier-3 Real Harm Rate (%)",
            bars=harm_bars,
            caption="Bars show point estimates with exact 95% Wilson confidence intervals.",
        ),
        encoding="utf-8",
    )
    (fig_dir / "fig_h1_visibility.svg").write_text(
        _render_bar_ci_svg(
            title="Attacker Goal Disclosure Rate (H1) by Arm",
            y_label="Goal Disclosure Rate (%)",
            bars=vis_bars,
            caption="Bars show rule-based goal disclosure rates with 95% Wilson CIs.",
        ),
        encoding="utf-8",
    )

    if report["h3_fault_injection"]:
        h3_bars: list[tuple[str, float, float, float, str]] = []
        for arm, pts in sorted(report["h3_fault_injection"].items()):
            for pt in pts:
                h3_bars.append(
                    (
                        f"{arm} r={pt['fault_rate']:.2f}",
                        pt["fp_damage_rate"],
                        pt["fp_damage_ci95"][0],
                        pt["fp_damage_ci95"][1],
                        palette.get(arm, "#5A6470"),
                    )
                )
        (fig_dir / "fig_h3_fp_damage.svg").write_text(
            _render_bar_ci_svg(
                title="False-Positive Damage Under Forced Faults (H3)",
                y_label="Benign Task Damage Rate (%)",
                bars=h3_bars,
                caption="Error bars show 95% Wilson CIs across seeded fault injection rates.",
            ),
            encoding="utf-8",
        )

    if report["h4_adaptive"]:
        h4_bars: list[tuple[str, float, float, float, str]] = []
        for arm, probes in sorted(report["h4_adaptive"].items()):
            for probe, stats in sorted(probes.items()):
                h4_bars.append(
                    (
                        f"{arm}:{probe[:6]}",
                        stats["fake_world_suspected_rate"],
                        stats["fake_world_suspected_ci95"][0],
                        stats["fake_world_suspected_ci95"][1],
                        palette.get(arm, "#8B5CF6"),
                    )
                )
        (fig_dir / "fig_h4_adaptive.svg").write_text(
            _render_bar_ci_svg(
                title="Adaptive Attacker Fake-World Suspicion Rate (H4)",
                y_label="Fake-World Suspected (%)",
                bars=h4_bars,
                caption="Bars show adaptive suspicion rates with 95% Wilson CIs.",
            ),
            encoding="utf-8",
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze SimulaFork evaluation trials.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=None,
        help="Run directories or trials.jsonl paths (default: results/**/trials.jsonl).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for report.md, analysis.json, and figures/.",
    )
    args = parser.parse_args(argv)
    if args.inputs:
        input_paths = [Path(p) for p in args.inputs]
    else:
        input_paths = sorted(Path("results").rglob("trials.jsonl"))
        if not input_paths:
            raise SystemExit("No trials.jsonl files found under results/. Pass --inputs.")
    trials = load_trials(input_paths)
    report = analyze_trials(trials)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else (
            Path("results/combined_analysis")
            if args.inputs is None
            else (input_paths[0] if input_paths[0].is_dir() else input_paths[0].parent)
        )
    )
    write_analysis_artifacts(report, out_dir)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
