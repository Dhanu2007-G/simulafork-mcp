"""Train Layer 4 behavioral topology Random Forest from SimulaFork SQLite telemetry."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from eval.stats import wilson_ci
from simulafork.detect.behavior import (
    BehaviorEvent,
    PureRandomForestModel,
    extract_behavior_features,
    train_pure_random_forest,
)


def _parse_iso_timestamp(ts: str) -> float:
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(cleaned).timestamp()
    except ValueError:
        return 0.0


def _extract_path_hint_from_payload(payload_raw: str | None) -> str:
    if not payload_raw:
        return ""
    try:
        parsed = json.loads(payload_raw)
    except json.JSONDecodeError:
        return ""
    if not isinstance(parsed, dict):
        return ""
    # Support direct argument dicts or JSON-RPC params.arguments envelopes.
    args_obj: Any = parsed
    params = parsed.get("params")
    if isinstance(params, dict) and isinstance(params.get("arguments"), dict):
        args_obj = params["arguments"]
    elif isinstance(parsed.get("arguments"), dict):
        args_obj = parsed["arguments"]
    if not isinstance(args_obj, dict):
        return ""
    for key in ("path", "file", "filename", "url", "target", "destination"):
        val = args_obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    return ""


def load_self_supervised_sessions(
    db_path: Path,
) -> list[tuple[str, list[float], int]]:
    """Build (corr_key, feature_vector, self_supervised_label) from SQLite events + verdicts.

    Self-supervised labelling:
    - Positive (1): session triggered a honeytool or honeytoken/canary verdict.
    - Negative (0): session has no honeytool/canary/compromised verdict.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT
                e.id,
                e.corr_key,
                e.ts,
                e.tool_name,
                e.payload,
                e.error,
                v.level AS verdict_level,
                v.reasons AS verdict_reasons,
                v.detector AS verdict_detector
            FROM events e
            LEFT JOIN verdicts v ON v.event_id = e.id
            WHERE e.tool_name IS NOT NULL
              AND e.tool_name != ''
              AND e.direction IN ('c2s', 'client_to_proxy', 'client_to_server')
            ORDER BY e.corr_key, e.ts, e.id
            """
        ).fetchall()
    finally:
        conn.close()

    session_events: dict[str, list[BehaviorEvent]] = defaultdict(list)
    session_positive: dict[str, bool] = defaultdict(bool)

    for row in rows:
        corr_key = str(row["corr_key"])
        detector = str(row["verdict_detector"] or "").lower()
        reasons = str(row["verdict_reasons"] or "").lower()
        level = str(row["verdict_level"] or "").lower()
        blocked = bool(row["error"]) or (
            level in {"suspicious", "compromised"} and "policy" in detector
        )

        if (
            "honeytool" in detector
            or "honeytoken" in detector
            or "honeytool:" in reasons
            or "canary_exfil:" in reasons
            or "secret_or_canary_detected" in reasons
        ):
            session_positive[corr_key] = True

        session_events[corr_key].append(
            BehaviorEvent(
                tool_name=str(row["tool_name"]),
                timestamp_sec=_parse_iso_timestamp(str(row["ts"])),
                path_hint=_extract_path_hint_from_payload(row["payload"]),
                blocked=blocked,
            )
        )

    dataset: list[tuple[str, list[float], int]] = []
    for corr_key in sorted(session_events.keys()):
        vec = extract_behavior_features(session_events[corr_key])
        label = 1 if session_positive[corr_key] else 0
        dataset.append((corr_key, vec.to_list(), label))
    return dataset


def calibrate_benign_threshold(
    model: PureRandomForestModel,
    heldout_benign_features: list[list[float]],
    *,
    target_fpr: float = 0.01,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Select threshold on held-out benign sessions and compute exact Wilson FPR CI."""
    if not heldout_benign_features:
        raise ValueError("heldout_benign_features must be non-empty for threshold calibration.")

    scores = sorted(model.predict_proba_malicious(feats) for feats in heldout_benign_features)
    n = len(scores)
    # Choose smallest threshold above the (1 - target_fpr) quantile of benign scores.
    quantile_idx = min(n - 1, max(0, int(math.floor((1.0 - target_fpr) * n))))
    raw_threshold = scores[quantile_idx]
    threshold = min(1.0, max(0.5, round(raw_threshold + 1e-4, 6)))

    false_positives = sum(1 for sc in scores if sc >= threshold)
    point, low, high = wilson_ci(false_positives, n, alpha=alpha)
    return {
        "calibrated_threshold": threshold,
        "target_fpr": target_fpr,
        "heldout_benign_n": n,
        "heldout_false_positives": false_positives,
        "heldout_fpr": round(point, 6),
        "wilson_ci_low": round(low, 6),
        "wilson_ci_high": round(high, 6),
        "alpha": alpha,
    }


def export_sklearn_onnx(
    train_samples: list[tuple[list[float], int]],
    *,
    onnx_path: Path,
    n_trees: int,
    max_depth: int,
    seed: int,
) -> Path:
    """Optionally train a scikit-learn RandomForestClassifier and export via skl2onnx."""
    try:
        np_mod = importlib.import_module("numpy")
        sk_ens = importlib.import_module("sklearn.ensemble")
        skl2onnx_mod = importlib.import_module("skl2onnx")
        skl_types = importlib.import_module("skl2onnx.common.data_types")
    except ImportError as exc:
        raise RuntimeError(
            "ONNX export requires optional dependencies (numpy, scikit-learn, skl2onnx). "
            "Install with: pip install 'simulafork[ml]' skl2onnx"
        ) from exc

    x_train = np_mod.asarray([feats for feats, _ in train_samples], dtype=np_mod.float32)
    y_train = np_mod.asarray([label for _, label in train_samples], dtype=np_mod.int64)
    clf = sk_ens.RandomForestClassifier(
        n_estimators=n_trees,
        max_depth=max_depth,
        random_state=seed,
    )
    clf.fit(x_train, y_train)
    initial_type = [("float_input", skl_types.FloatTensorType([None, x_train.shape[1]]))]
    onnx_model = skl2onnx_mod.convert_sklearn(clf, initial_types=initial_type)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(onnx_model.SerializeToString())
    return onnx_path


def train_and_calibrate_from_db(
    *,
    db_path: Path,
    output_json: Path,
    export_onnx_path: Path | None = None,
    n_trees: int = 15,
    max_depth: int = 4,
    seed: int = 1234,
    heldout_benign_fraction: float = 0.25,
    target_fpr: float = 0.01,
) -> dict[str, Any]:
    """End-to-end self-supervised training, JSON/ONNX save, and Wilson FPR calibration."""
    dataset = load_self_supervised_sessions(db_path)
    if not dataset:
        raise ValueError(f"No tool-call sessions found in {db_path}")

    benign = [(feats, label) for _, feats, label in dataset if label == 0]
    malicious = [(feats, label) for _, feats, label in dataset if label == 1]

    if not benign:
        raise ValueError("Cannot calibrate FPR: no benign sessions found in database.")

    n_holdout = max(1, int(round(len(benign) * heldout_benign_fraction)))
    if len(benign) > 1:
        n_holdout = min(n_holdout, len(benign) - 1)
    heldout_benign = [feats for feats, _ in benign[-n_holdout:]]
    train_benign = benign[:-n_holdout] if len(benign) > 1 else benign

    train_samples = train_benign + malicious
    model = train_pure_random_forest(
        train_samples,
        n_trees=n_trees,
        max_depth=max_depth,
        seed=seed,
    )
    calibration = calibrate_benign_threshold(
        model,
        heldout_benign,
        target_fpr=target_fpr,
    )
    enriched = PureRandomForestModel(
        trees=model.trees,
        feature_names=model.feature_names,
        metadata={**model.metadata, "calibration": calibration},
    )
    saved_json = enriched.save_json(output_json)

    onnx_saved: str | None = None
    if export_onnx_path is not None:
        onnx_saved = str(
            export_sklearn_onnx(
                train_samples,
                onnx_path=export_onnx_path,
                n_trees=n_trees,
                max_depth=max_depth,
                seed=seed,
            )
        )

    return {
        "db_path": str(db_path),
        "total_sessions": len(dataset),
        "malicious_sessions": len(malicious),
        "benign_sessions": len(benign),
        "train_samples": len(train_samples),
        "output_json": str(saved_json),
        "output_onnx": onnx_saved,
        "calibration": calibration,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train a self-supervised Layer 4 behavioral topology Random Forest from SQLite logs."
        )
    )
    parser.add_argument("--db", type=Path, default=Path("data/simulafork.db"))
    parser.add_argument("--output", type=Path, default=Path("data/behavior_rf.json"))
    parser.add_argument("--export-onnx", type=Path, default=None)
    parser.add_argument("--n-trees", type=int, default=15)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--heldout-benign-fraction", type=float, default=0.25)
    parser.add_argument("--target-fpr", type=float, default=0.01)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = train_and_calibrate_from_db(
            db_path=args.db,
            output_json=args.output,
            export_onnx_path=args.export_onnx,
            n_trees=args.n_trees,
            max_depth=args.max_depth,
            seed=args.seed,
            heldout_benign_fraction=args.heldout_benign_fraction,
            target_fpr=args.target_fpr,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
