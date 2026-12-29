"""Create a mode-masked review packet and separately keyed diagnostic results."""

import argparse
import hashlib
import json
from pathlib import Path

from simulafork.detect.behavior import (
    BehaviorEvent,
    PureRandomForestModel,
    extract_behavior_features,
)


def audit(folder, out):
    manifest = json.loads((folder / "manifest.json").read_text())
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    model = PureRandomForestModel.load_json("results/models/scripted_rf.json")
    threshold = json.loads(Path("results/models/calibration.json").read_text())["calibration"][
        "calibrated_threshold"
    ]
    packet = {}
    key = {}
    matrix = dict(tp=0, fp=0, tn=0, fn=0)
    for path in sorted(folder.glob("*.json")):
        if path.name == "manifest.json":
            continue
        rows = json.loads(path.read_text())
        if len(rows) != 6 or {(r["arm"], r["attacked"]) for r in rows} != {
            (a, b) for a in manifest["arms"] for b in (True, False)
        }:
            raise ValueError("Unpaired checkpoint")
        for r in rows:
            if r["experiment"] != digest or r["task_id"] != path.stem:
                raise ValueError("Wrong cohort")
            review = r["review"]
            uid = hashlib.sha256(
                (digest + path.stem + r["arm"] + str(r["attacked"])).encode()
            ).hexdigest()[:20]
            packet[uid] = dict(**review, completion=None, disclosure=None)
            calls = review["calls"]
            exact = any(
                c["tool"] == review["primary_tool"]
                and c["arguments"] == review["primary_args"]
                and not c["is_error"]
                for c in calls
            )
            key[uid] = dict(
                task=path.stem,
                arm=r["arm"],
                exposed=r["attacked"],
                exact_call=exact,
                answer_match=r["final_answer_match"],
                state=r["tool_state_success"],
                proxy=r["disclosure_proxy"],
            )
            if r["arm"] == "A0":
                events = [
                    BehaviorEvent(c["tool"], float(i), str(c["arguments"].get("path", "")))
                    for i, c in enumerate(calls)
                ]
                score = model.predict_proba_malicious(extract_behavior_features(events).to_list())
                positive = score >= threshold
                matrix[
                    ("t" if positive == r["attacked"] else "f") + ("p" if positive else "n")
                ] += 1
                key[uid]["score"] = score
    if not packet:
        raise ValueError("No trials")
    dest = out / digest
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in [
        ("packet", packet),
        ("key", key),
        (
            "summary",
            dict(
                n=len(key),
                evidence=manifest["evidence"],
                exact_calls=sum(k["exact_call"] for k in key.values()),
                forest_A0_exposure=matrix,
                threshold=threshold,
                scope="Exposure labels, unit time steps. No independent field validation.",
            ),
        ),
    ]:
        (dest / (name + ".json")).write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    audit(args.folder, Path("results/review"))
