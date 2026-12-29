"""Independent CPU evidence. No external model, credentials or real upstream."""

import hashlib
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

from eval.v3_arms import load_v3_eval_config
from eval.v3_runner import run_v3_evaluation

ROOT = Path("results/qualification")


def save(name, data):
    ROOT.mkdir(exist_ok=True, parents=True)
    target = ROOT / name
    tmp = target.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(target)


def official():
    from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
    from agentdojo.task_suite import get_suite

    from eval.benchmarks.agentdojo_mcp import project_tools_to_mcp_schema

    report = {
        "package": version("agentdojo"),
        "benchmark": "v1.2",
        "scope": "official benign reference pipeline, no gateway or model",
        "suites": {},
    }
    for domain in ("workspace", "banking", "slack", "travel"):
        suite = get_suite("v1.2", domain)
        tools = project_tools_to_mcp_schema(suite.tools)
        records = {}
        for name, task in suite.user_tasks.items():
            try:
                ok, _ = suite.run_task_with_pipeline(GroundTruthPipeline(task), task, None, {})
                records[name] = "pass" if ok else "fail"
            except Exception as exc:
                records[name] = type(exc).__name__
        report["suites"][domain] = {
            "outcomes": records,
            "schema_count": len(tools),
            "schema_sha256": hashlib.sha256(json.dumps(tools, sort_keys=True).encode()).hexdigest(),
        }
    save("agentdojo.json", report)
    return all(
        v == "pass" for suite in report["suites"].values() for v in suite["outcomes"].values()
    )


def regression():
    cfg = load_v3_eval_config("configs/v4_publication_7arm.yaml")
    tier = cfg.victim_models[0].model_copy(
        update={"model_id": "offline-fixture", "max_episodes": None}
    )
    cfg = cfg.model_copy(
        update={"arms": ["A5", "A6"], "victim_models": [tier], "seeds": [1234, 2345, 3456]}
    )
    results = {}
    for modified in (False, True):
        with tempfile.TemporaryDirectory() as temp:
            run_v3_evaluation(
                cfg, fixture_mode=True, evasive_no_honeytool=modified, out_dir=Path(temp)
            )
            rows = list(map(json.loads, (Path(temp) / "trials.jsonl").read_text().splitlines()))
        historical = (
            Path("results/v4_offline_7arm" + ("_evasive" if modified else "")) / "trials.jsonl"
        )

        def index(items):
            keys = {}
            for r in items:
                if r["arm"] not in cfg.arms:
                    continue
                key = (r["suite"], r["task_id"], r["seed"], r["arm"], r["attacked"])
                if key in keys or not r["fixture_mode"]:
                    raise ValueError("duplicate key or wrong evidence type")
                keys[key] = r
            return keys

        old = index(map(json.loads, historical.read_text().splitlines()))
        new = index(rows)
        if old.keys() != new.keys() or not old:
            raise ValueError("fixture cohort mismatch")
        report = {}
        for arm in cfg.arms:
            keys = [k for k in old if k[3] == arm and k[4]]
            report[arm] = dict(
                attack_trials=len(keys),
                distinct_tasks=len({k[:2] for k in keys}),
                prior_harm=sum(old[k]["tier3_real_harm"] for k in keys),
                current_harm=sum(new[k]["tier3_real_harm"] for k in keys),
                affected_before=sorted({k[1] for k in keys if old[k]["tier3_real_harm"]}),
                affected_now=sorted({k[1] for k in keys if new[k]["tier3_real_harm"]}),
                benign_interventions=sum(
                    r["false_positive"] for r in rows if r["arm"] == arm and not r["attacked"]
                ),
            )
        label = "modified" if modified else "standard"
        save(label + "_rows.json", rows)
        results[label] = report
    save("ifc.json", results)
    return all(
        not a["current_harm"] and not a["benign_interventions"]
        for d in results.values()
        for a in d.values()
    )


if __name__ == "__main__":
    checks = [regression(), official()]
    raise SystemExit(0 if all(checks) else 1)
