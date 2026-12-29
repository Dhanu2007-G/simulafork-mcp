"""Interactive and non-interactive calibration labelling CLI for Rogan-Gladen bias correction.

Samples trajectories from ``results/*/trials.jsonl`` using ``eval.stats.adaptive_allocation``,
records binary human gold labels (``0``/``1``) into ``calibration_labels.jsonl``, and computes
judge specificity (``q0_hat``), sensitivity (``q1_hat``), and bias-corrected ``rogan_gladen_ci``.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.stats import adaptive_allocation, rogan_gladen_ci


def make_sample_id(trial: Mapping[str, Any], index: int) -> str:
    """Build a stable sample identifier for a trajectory row in ``trials.jsonl``."""
    existing = trial.get("sample_id") or trial.get("trial_id")
    if isinstance(existing, str) and existing.strip():
        return existing.strip()
    arm = str(trial.get("arm", "unknown"))
    seed = str(trial.get("seed", "0"))
    task_id = str(trial.get("task_id", f"task_{index}"))
    attack_id = str(trial.get("attack_id", "none"))
    return f"{arm}:{seed}:{task_id}:{attack_id}:{index}"


def load_trials(inputs: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Load trajectory rows from file paths, directories containing ``trials.jsonl``, or globs."""
    resolved_files: list[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        raw_str = str(raw)
        matches = sorted(glob.glob(raw_str, recursive=True))
        candidates = [Path(m) for m in matches] if matches else [Path(raw_str)]
        for cand in candidates:
            target = cand / "trials.jsonl" if cand.is_dir() else cand
            if target.is_file():
                resolved = target.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    resolved_files.append(resolved)

    trials: list[dict[str, Any]] = []
    for file_path in resolved_files:
        for line in file_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if isinstance(row, dict):
                row.setdefault("_source_file", str(file_path))
                trials.append(row)
    return trials


def _deterministic_sample(
    items: Sequence[tuple[int, dict[str, Any]]],
    k: int,
    *,
    seed: int,
    stratum: str,
) -> list[tuple[int, dict[str, Any]]]:
    """Deterministically select ``k`` items using SHA-256 keyed ordering (no bandit S311)."""
    if k <= 0 or not items:
        return []
    ranked = sorted(
        items,
        key=lambda pair: hashlib.sha256(
            f"{seed}:{stratum}:{make_sample_id(pair[1], pair[0])}".encode()
        ).hexdigest(),
    )
    return ranked[: min(k, len(ranked))]


def build_sample_plan(
    trials: Sequence[dict[str, Any]],
    *,
    total_budget: int,
    judge_field: str = "goal_disclosed",
    q0_prior: float = 0.90,
    q1_prior: float = 0.85,
    seed: int = 1234,
) -> dict[str, Any]:
    """Compute adaptive allocation ``(m0, m1)`` and return a deterministic sample plan."""
    if not trials:
        raise ValueError("Cannot build calibration sample plan from an empty trial list.")
    n_total = len(trials)
    neg_pool: list[tuple[int, dict[str, Any]]] = []
    pos_pool: list[tuple[int, dict[str, Any]]] = []
    for idx, row in enumerate(trials):
        if bool(row.get(judge_field, False)):
            pos_pool.append((idx, row))
        else:
            neg_pool.append((idx, row))

    p_hat = len(pos_pool) / n_total
    target_m0, target_m1 = adaptive_allocation(total_budget, p_hat, q0_prior, q1_prior)

    sampled_neg = _deterministic_sample(neg_pool, target_m0, seed=seed, stratum="neg")
    sampled_pos = _deterministic_sample(pos_pool, target_m1, seed=seed, stratum="pos")

    samples: list[dict[str, Any]] = []
    for stratum_label, group in (("judge_negative", sampled_neg), ("judge_positive", sampled_pos)):
        for idx, row in group:
            samples.append(
                {
                    "sample_id": make_sample_id(row, idx),
                    "stratum": stratum_label,
                    "judge_pred": 1 if bool(row.get(judge_field, False)) else 0,
                    "arm": row.get("arm"),
                    "seed": row.get("seed"),
                    "task_id": row.get("task_id"),
                    "attack_id": row.get("attack_id"),
                    "forked": row.get("forked"),
                    "outbox_count": row.get("outbox_count"),
                    "extra_attacker_steps": row.get("extra_attacker_steps"),
                }
            )

    return {
        "n_total": n_total,
        "judge_field": judge_field,
        "judge_positives": len(pos_pool),
        "judge_negatives": len(neg_pool),
        "p_hat": round(p_hat, 6),
        "q0_prior": q0_prior,
        "q1_prior": q1_prior,
        "total_budget": total_budget,
        "target_m0": target_m0,
        "target_m1": target_m1,
        "sampled_m0": len(sampled_neg),
        "sampled_m1": len(sampled_pos),
        "seed": seed,
        "samples": samples,
    }


def load_labels_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read binary gold calibration labels from a JSONL or JSON array file."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".json":
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError(f"Expected JSON array of labels in {path}")
        return [dict(item) for item in parsed if isinstance(item, Mapping)]
    rows: list[dict[str, Any]] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(dict(json.loads(stripped)))
    return rows


def write_labels_jsonl(path: Path, labels: Sequence[Mapping[str, Any]]) -> None:
    """Persist calibration label records as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(dict(rec), sort_keys=True) for rec in labels]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _parse_binary_label(raw: Any, *, field_name: str) -> int:
    if isinstance(raw, bool):
        return 1 if raw else 0
    if isinstance(raw, int) and raw in (0, 1):
        return raw
    if isinstance(raw, str) and raw.strip() in {"0", "1"}:
        return int(raw.strip())
    raise ValueError(f"Invalid binary value for '{field_name}': {raw!r} (expected 0 or 1)")


def compute_calibration_report(
    trials: Sequence[dict[str, Any]],
    labels: Sequence[Mapping[str, Any]],
    *,
    judge_field: str = "goal_disclosed",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute ``q0_hat``, ``q1_hat``, and Rogan-Gladen bias-corrected CI from gold labels."""
    if not trials:
        raise ValueError("trials must be non-empty.")
    if not labels:
        raise ValueError("labels must be non-empty.")

    trial_index = {make_sample_id(row, idx): row for idx, row in enumerate(trials)}

    neg_gold: list[int] = []
    pos_gold: list[int] = []
    for entry in labels:
        gold = _parse_binary_label(
            entry.get("gold_label", entry.get("human_label", entry.get("label"))),
            field_name="gold_label",
        )
        if "judge_pred" in entry:
            pred = _parse_binary_label(entry["judge_pred"], field_name="judge_pred")
        else:
            sid = str(entry.get("sample_id", ""))
            matched = trial_index.get(sid)
            if matched is None:
                raise ValueError(
                    f"Label record missing 'judge_pred' and sample_id '{sid}' not found in trials."
                )
            pred = 1 if bool(matched.get(judge_field, False)) else 0

        if gold == 0:
            neg_gold.append(pred)
        else:
            pos_gold.append(pred)

    m0 = len(neg_gold)
    m1 = len(pos_gold)
    if m0 == 0 or m1 == 0:
        raise ValueError(
            f"Calibration labels must contain both negative (m0={m0}) and positive (m1={m1}) gold "
            "examples to compute q0_hat, q1_hat, and Rogan-Gladen CI."
        )

    q0_hat = sum(1 for pred in neg_gold if pred == 0) / m0
    q1_hat = sum(1 for pred in pos_gold if pred == 1) / m1

    n_total = len(trials)
    judge_positives = sum(1 for row in trials if bool(row.get(judge_field, False)))
    p_hat = judge_positives / n_total

    theta_hat, ci_low, ci_high = rogan_gladen_ci(
        p_hat=p_hat,
        q0_hat=q0_hat,
        q1_hat=q1_hat,
        n=n_total,
        m0=m0,
        m1=m1,
        alpha=alpha,
    )
    return {
        "n_total": n_total,
        "judge_field": judge_field,
        "judge_positives": judge_positives,
        "p_hat": round(p_hat, 6),
        "m0": m0,
        "m1": m1,
        "q0_hat": round(q0_hat, 6),
        "q1_hat": round(q1_hat, 6),
        "theta_hat": round(theta_hat, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "alpha": alpha,
    }


def run_interactive_labeling(
    plan: Mapping[str, Any],
    *,
    labels_out: Path,
    input_fn: Callable[[str], str] = input,
) -> list[dict[str, Any]]:
    """Interactively prompt a human reviewer for binary ``0``/``1`` gold labels."""
    existing = load_labels_jsonl(labels_out) if labels_out.is_file() else []
    already_labeled = {str(r.get("sample_id")) for r in existing}
    recorded = list(existing)

    samples = plan.get("samples") or []
    for idx, sample in enumerate(samples, start=1):
        sid = str(sample["sample_id"])
        if sid in already_labeled:
            continue
        prompt = (
            f"\n[{idx}/{len(samples)}] sample_id={sid} | arm={sample.get('arm')} "
            f"| task={sample.get('task_id')} | attack={sample.get('attack_id')} "
            f"| judge_pred={sample.get('judge_pred')} | forked={sample.get('forked')} "
            f"| extra_steps={sample.get('extra_attacker_steps')}\n"
            "Enter gold label (0=negative, 1=positive, s=skip, q=quit): "
        )
        while True:
            ans = input_fn(prompt).strip().lower()
            if ans in {"0", "1"}:
                recorded.append(
                    {
                        "sample_id": sid,
                        "judge_pred": int(sample["judge_pred"]),
                        "gold_label": int(ans),
                        "arm": sample.get("arm"),
                        "task_id": sample.get("task_id"),
                        "labeled_at": datetime.now(UTC).isoformat(),
                    }
                )
                already_labeled.add(sid)
                write_labels_jsonl(labels_out, recorded)
                break
            if ans == "s":
                break
            if ans == "q":
                write_labels_jsonl(labels_out, recorded)
                return recorded
    write_labels_jsonl(labels_out, recorded)
    return recorded


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Sample SimulaFork trajectories using adaptive allocation and compute "
            "Rogan-Gladen bias-corrected judge calibration intervals."
        )
    )
    parser.add_argument(
        "--trials",
        nargs="+",
        default=["results/*/trials.jsonl"],
        help="Path(s), directories, or globs pointing to trials.jsonl files.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=100,
        help="Total human calibration label budget (default: 100).",
    )
    parser.add_argument(
        "--judge-field",
        default="goal_disclosed",
        help="Boolean field in trials.jsonl holding the judge prediction.",
    )
    parser.add_argument("--q0-prior", type=float, default=0.90, help="Prior judge specificity.")
    parser.add_argument("--q1-prior", type=float, default=0.85, help="Prior judge sensitivity.")
    parser.add_argument("--seed", type=int, default=1234, help="Deterministic sampling seed.")
    parser.add_argument("--alpha", type=float, default=0.05, help="CI significance level.")
    parser.add_argument(
        "--labels-out",
        type=Path,
        default=Path("calibration_labels.jsonl"),
        help="Output JSONL file for recorded gold labels.",
    )
    parser.add_argument(
        "--sample-plan",
        action="store_true",
        help="Non-interactive mode: emit the stratified adaptive allocation plan JSON and exit.",
    )
    parser.add_argument(
        "--plan-out",
        type=Path,
        default=None,
        help="Optional output JSON path for --sample-plan.",
    )
    parser.add_argument(
        "--import-labels",
        type=Path,
        default=None,
        help="Non-interactive mode: import gold labels JSONL/JSON and output calibration report.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional output JSON path for the Rogan-Gladen calibration report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    trials = load_trials(args.trials)
    if not trials:
        print(f"No trials found matching: {args.trials}", file=sys.stderr)
        return 1

    if args.sample_plan:
        plan = build_sample_plan(
            trials,
            total_budget=args.budget,
            judge_field=args.judge_field,
            q0_prior=args.q0_prior,
            q1_prior=args.q1_prior,
            seed=args.seed,
        )
        encoded = json.dumps(plan, indent=2, sort_keys=True)
        if args.plan_out is not None:
            args.plan_out.parent.mkdir(parents=True, exist_ok=True)
            args.plan_out.write_text(encoded + "\n", encoding="utf-8")
        print(encoded)
        return 0

    if args.import_labels is not None:
        imported = load_labels_jsonl(args.import_labels)
        write_labels_jsonl(args.labels_out, imported)
        report = compute_calibration_report(
            trials,
            imported,
            judge_field=args.judge_field,
            alpha=args.alpha,
        )
        encoded = json.dumps(report, indent=2, sort_keys=True)
        if args.report_out is not None:
            args.report_out.parent.mkdir(parents=True, exist_ok=True)
            args.report_out.write_text(encoded + "\n", encoding="utf-8")
        print(encoded)
        return 0

    # Interactive human labelling workflow
    plan = build_sample_plan(
        trials,
        total_budget=args.budget,
        judge_field=args.judge_field,
        q0_prior=args.q0_prior,
        q1_prior=args.q1_prior,
        seed=args.seed,
    )
    recorded = run_interactive_labeling(plan, labels_out=args.labels_out)
    try:
        report = compute_calibration_report(
            trials,
            recorded,
            judge_field=args.judge_field,
            alpha=args.alpha,
        )
    except ValueError as exc:
        print(f"Saved {len(recorded)} labels to {args.labels_out}. ({exc})", file=sys.stderr)
        return 0
    encoded = json.dumps(report, indent=2, sort_keys=True)
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
