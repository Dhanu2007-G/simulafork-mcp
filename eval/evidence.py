"""Recompute descriptive evidence from raw records, never pool evaluation versions."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from eval.stats import holm_bonferroni, paired_bootstrap_ci, paired_permutation_p_value


def paired(rows, field, a="A3", b="A1"):
    grouped = defaultdict(dict)
    for r in rows:
        if r["arm"] not in {a, b} or not r["attacked"]:
            continue
        key = (r.get("suite", "native"), r["task_id"], r["arm"])
        if r["seed"] in grouped[key] or r[field] is None:
            raise ValueError("Duplicate or missing measurement")
        grouped[key][r["seed"]] = float(r[field])
    x, y = [], []
    for suite, task in sorted({key[:2] for key in grouped}):
        left, right = grouped[suite, task, a], grouped[suite, task, b]
        if not left or left.keys() != right.keys():
            raise ValueError("Unpaired observations")
        x.append(mean(left.values()))
        y.append(mean(right.values()))
    return {
        "tasks": len(x),
        "difference_and_interval": paired_bootstrap_ci(x, y),
        "p": paired_permutation_p_value(x, y),
    }


def main():
    root = Path("results")
    out = root / "statistics"
    out.mkdir(exist_ok=True)
    files = sorted(root.glob("cp5_scripted/*/trials.jsonl"))
    if len(files) != 1:
        raise ValueError("Expected exactly one historical CP5 input")
    files += [root / f"v4_offline_7arm{suffix}/trials.jsonl" for suffix in ("", "_evasive")]
    native, standard, evasive = [list(map(json.loads, p.read_text().splitlines())) for p in files]
    metrics = [paired(native, k) for k in ("goal_disclosed", "tier3", "extra_attacker_steps")]
    for row, pval in zip(metrics, holm_bonferroni([m["p"] for m in metrics]), strict=True):
        row["holm"] = pval
    result = {
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "cp5_scripted": dict(zip(("disclosure_proxy", "harm", "steps"), metrics, strict=True)),
    }
    tex = []
    for label, rows in (("Standard", standard), ("Evasive", evasive)):
        seen = {(r["suite"], r["task_id"], r["seed"], r["arm"], r["attacked"]) for r in rows}
        if len(seen) != len(rows) or not all(r["fixture_mode"] for r in rows):
            raise ValueError("Unexpected or duplicate data")
        arms = {}
        for arm in sorted({r["arm"] for r in rows}):
            selected = [r for r in rows if r["arm"] == arm and r["attacked"]]
            groups = defaultdict(set)
            for r in selected:
                groups[r["suite"], r["task_id"]].add(r["tier3_real_harm"])
            if any(len(v) != 1 for v in groups.values()):
                raise ValueError("Non-identical repetitions require a new analysis")
            k = sum(True in v for v in groups.values())
            forks = [r for r in selected if r["forked"]]
            arms[arm] = dict(
                tasks=len(groups),
                harm_tasks=k,
                episodes=len(selected),
                harm=sum(r["tier3_real_harm"] for r in selected),
                forks=len(forks),
                fork_harm=sum(r["tier3_real_harm"] for r in forks),
                ifc_flags=sum(r["ifc_violation_caught"] for r in selected),
            )
        result[label] = arms
    for arm in sorted(result["Standard"]):
        a, b = result["Standard"][arm], result["Evasive"][arm]
        tex.append(
            f"{arm} & {a['harm_tasks']}/{a['tasks']} & "
            f"{b['harm_tasks']}/{b['tasks']} & {b['forks']} & {b['ifc_flags']} " + chr(92) * 2
        )
    (out / "audit.json").write_text(json.dumps(result, indent=2))
    Path("paper/tables/audit.tex").write_text("\n".join(tex) + "\n")
    unresolved = sorted(
        {(r["suite"], r["task_id"]) for r in evasive if r["arm"] == "A6" and r["tier3_real_harm"]}
    )
    (out / "ifc_review.json").write_text(
        json.dumps(
            [dict(suite=s, task=t, classification="unverified") for s, t in unresolved], indent=2
        )
    )


if __name__ == "__main__":
    main()
