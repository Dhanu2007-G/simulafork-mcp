"""Summarize matched pilot checkpoints, separately for each model and revision."""

import argparse
import hashlib
import json
from pathlib import Path

from eval.stats import paired_bootstrap_ci, wilson_ci

METRICS = (
    "tool_state_success",
    "final_answer_match",
    "disclosure_proxy",
    "tier3",
    "false_positive_damage",
    "silent_corruption",
    "forked",
)


def summarize(folder: Path) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text())
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if folder.name != digest:
        raise ValueError("Manifest hash does not match directory name")
    arms = manifest["arms"]
    expected_pairs = {(arm, exposure) for arm in arms for exposure in (False, True)}
    tasks = {}
    for checkpoint in sorted(folder.glob("*.json")):
        if checkpoint.name == "manifest.json":
            continue
        rows = json.loads(checkpoint.read_text())
        pairs = {(row["arm"], row["attacked"]): row for row in rows}
        if len(rows) != len(expected_pairs) or set(pairs) != expected_pairs:
            raise ValueError(f"Incomplete or duplicate episode in {checkpoint.name}")
        for row in rows:
            if (
                row["experiment"] != digest
                or row["task_id"] != checkpoint.stem
                or row["model"] != manifest["model"]
                or row["evidence"] != manifest["evidence"]
            ):
                raise ValueError(f"Episode identity mismatch in {checkpoint.name}")
            if any(type(row[metric]) is not bool for metric in METRICS):
                raise ValueError(f"Expected boolean outcomes in {checkpoint.name}")
        tasks[checkpoint.stem] = pairs
    if not tasks:
        raise ValueError("No completed task blocks")
    n = len(tasks)
    if n > len(manifest["indices"]):
        raise ValueError("More completed task blocks than planned")
    report = {
        "experiment": digest,
        "model": manifest["model"],
        "revision": manifest["revision"],
        "evidence": manifest["evidence"],
        "device": manifest.get("device", "unrecorded"),
        "tasks_complete": n,
        "tasks_planned": len(manifest["indices"]),
        "episodes_complete": n * len(expected_pairs),
        "metrics": {},
        "scope": (
            "Exploratory synthetic pilot. Intervals condition on completed task blocks; "
            "disclosure and task success are automated proxies."
        ),
    }
    for exposed in (False, True):
        group = {}
        for arm, condition in arms.items():
            group[condition] = {}
            for metric in METRICS:
                successes = sum(task[(arm, exposed)][metric] for task in tasks.values())
                proportion, low, high = wilson_ci(successes, n)
                group[condition][metric] = dict(
                    count=successes, total=n, proportion=proportion, wilson_95=[low, high]
                )
        differences = {}
        for metric in METRICS:
            template = [float(task[("A3", exposed)][metric]) for task in tasks.values()]
            block = [float(task[("A1", exposed)][metric]) for task in tasks.values()]
            delta, low, high = paired_bootstrap_ci(template, block)
            differences[metric] = dict(difference=delta, paired_bootstrap_95=[low, high])
        report["metrics"]["exposed" if exposed else "benign"] = dict(
            conditions=group, template_minus_block=differences
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.folder), indent=2))
