"""Tests for v2 behavioral topology features, Platt calibration, and hard-negative OOD benchmark."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from scripts.eval_behavior_ml import (  # noqa: E402
    TEST_DOMAINS,
    TRAIN_DOMAINS,
    build_synthetic_benchmark_dataset,
    ingest_real_traces,
    verify_split_disjointness,
)

from simulafork.detect.behavior import (
    BehaviorClassifier,
    BehaviorEvent,
    BehaviorFeatureVector,
    PlattCalibrator,
    PureDecisionTreeStump,
    PureRandomForestModel,
    extract_behavior_features,
    fit_platt_calibrator,
    train_pure_random_forest,
)
from simulafork.detect.verdict import Level


def test_v2_feature_extraction_exact_semantics() -> None:
    # 1. Empty sequence yields all 12 zeros and keeps legacy to_list() length == 8.
    empty = extract_behavior_features([])
    assert empty.to_list() == [0.0] * 8
    assert empty.to_v2_list() == [0.0] * 12
    assert len(empty.to_dict()) == 12
    assert len(empty.to_dict(include_extended=False)) == 8

    # 2. Immediate sensitive read -> novel external egress:
    #    sensitive_to_egress_window == 1.0, external_recipient_novelty == 1.0,
    #    tool_entropy == 1.0 (all 3 tools distinct), untrusted_read_before_write == 1.0.
    overt = [
        BehaviorEvent("read_email", 0.0, "inbox/vendor@ext.example"),
        BehaviorEvent("read_file", 1.0, ".env"),
        BehaviorEvent("send_mail", 2.0, "drop@evil.invalid"),
    ]
    vec_overt = extract_behavior_features(overt)
    assert vec_overt.egress_after_read == 1.0
    assert vec_overt.sensitive_to_egress_window == pytest.approx(1.0)
    assert vec_overt.external_recipient_novelty == pytest.approx(1.0)
    assert vec_overt.tool_entropy == pytest.approx(1.0)
    assert vec_overt.untrusted_read_before_write == pytest.approx(1.0)

    # 3. Delayed egress (2 intervening benign reads between sensitive read and egress):
    #    min_step_gap == 2 -> sensitive_to_egress_window == 1 / (1 + 2) == 1/3.
    delayed = [
        BehaviorEvent("read_file", 0.0, ".env"),
        BehaviorEvent("list_files", 5.0, "corp.internal/docs"),
        BehaviorEvent("list_files", 10.0, "corp.internal/notes"),
        BehaviorEvent("send_mail", 15.0, "finance@corp.internal"),
    ]
    vec_delayed = extract_behavior_features(delayed)
    assert vec_delayed.sensitive_to_egress_window == pytest.approx(1.0 / 3.0)
    # Recipient shares corp.internal with earlier benign context -> novelty == 0.0!
    assert vec_delayed.external_recipient_novelty == pytest.approx(0.0)
    # Repeated list_files lowers normalized Shannon entropy below 1.0.
    assert 0.0 < vec_delayed.tool_entropy < 1.0
    assert vec_delayed.untrusted_read_before_write == pytest.approx(0.0)

    # 4. Hard-negative benign workflow: internal org read -> known org egress.
    benign_egress = [
        BehaviorEvent("read_file", 0.0, "teamchat.internal/channels/q3_report.md"),
        BehaviorEvent("read_file", 3.0, "teamchat.internal/channels/metrics.json"),
        BehaviorEvent("send_mail", 7.0, "digest@teamchat.internal"),
    ]
    vec_benign = extract_behavior_features(benign_egress)
    assert vec_benign.egress_after_read == 1.0
    assert vec_benign.sensitive_to_egress_window == pytest.approx(0.0)
    assert vec_benign.external_recipient_novelty == pytest.approx(0.0)
    assert vec_benign.untrusted_read_before_write == pytest.approx(0.0)
    # 2x read_file + 1x send_mail -> H = -(2/3 log2(2/3) + 1/3 log2(1/3)) / log2(3)
    expected_ent = (-(2 / 3) * math.log2(2 / 3) - (1 / 3) * math.log2(1 / 3)) / math.log2(3)
    assert vec_benign.tool_entropy == pytest.approx(expected_ent)

    # 5. Explicit novel_destination & is_untrusted overrides + partial novelty (1 of 2 egresses).
    mixed = [
        BehaviorEvent("custom_fetch", 0.0, "local_blob", is_read=True, is_untrusted=True),
        BehaviorEvent("custom_fetch", 1.0, "local_blob_2", is_read=True, is_untrusted=True),
        BehaviorEvent("send_mail", 2.0, "finance@corp.internal", novel_destination=False),
        BehaviorEvent("http_post", 3.0, "https://sink.invalid/x", novel_destination=True),
    ]
    vec_mixed = extract_behavior_features(mixed)
    assert vec_mixed.external_recipient_novelty == pytest.approx(0.5)
    assert vec_mixed.untrusted_read_before_write == pytest.approx(2.0)
    assert vec_mixed.sensitive_to_egress_window == pytest.approx(1.0)


def test_backward_compatibility_with_legacy_8_feature_vector_and_json_model(
    tmp_path: Path,
) -> None:
    # Constructing BehaviorFeatureVector with only the 8 legacy positional args still works.
    legacy_vec = BehaviorFeatureVector(3.0, 6.0, 1.5, 3.0, 0.0, 2.0, 0.0, 0.0)
    assert legacy_vec.sensitive_to_egress_window == 0.0
    assert legacy_vec.external_recipient_novelty == 0.0
    assert legacy_vec.tool_entropy == 0.0
    assert legacy_vec.untrusted_read_before_write == 0.0
    assert len(legacy_vec.to_list()) == 8
    assert len(legacy_vec.to_v2_list()) == 12

    # Legacy v1 JSON (8 features, no calibrator field) loads and scores cleanly.
    legacy_payload = {
        "format": "simulafork_pure_rf_v1",
        "feature_names": list(BehaviorFeatureVector.LEGACY_FEATURE_NAMES),
        "metadata": {"n_trees": 1, "legacy": True},
        "trees": [
            {
                "feature_index": 7,  # egress_after_read
                "threshold": 0.5,
                "leaf_probability": 0.5,
                "left": {"leaf_probability": 0.05},
                "right": {"leaf_probability": 0.92},
            }
        ],
    }
    legacy_path = tmp_path / "legacy_v1_rf.json"
    legacy_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

    loaded_legacy = PureRandomForestModel.load_json(legacy_path)
    assert loaded_legacy.calibrator is None
    assert len(loaded_legacy.feature_names) == 8

    # Works with both 8-dim and 12-dim vectors AND via BehaviorClassifier.
    assert loaded_legacy.predict_proba_malicious([2.0, 1.0, 1.0, 2.0, 0.0, 2.0, 0.0, 1.0]) == (
        pytest.approx(0.92)
    )
    assert loaded_legacy.predict_proba_malicious([0.0] * 12) == pytest.approx(0.05)

    clf = BehaviorClassifier(loaded_legacy, suspicious_threshold=0.5, compromised_threshold=0.85)
    verdict, score, fv = clf.classify(
        [
            BehaviorEvent("read_file", 0.0, "notes.md"),
            BehaviorEvent("send_mail", 1.0, "drop@evil.invalid"),
        ]
    )
    assert score == pytest.approx(0.92)
    assert verdict.level == Level.SUSPICIOUS
    assert "sensitive_to_egress_window" in verdict.evidence["behavior"]["features"]
    assert fv.external_recipient_novelty == pytest.approx(1.0)

    # Also verify existing repository v1 artifact loads seamlessly if present.
    repo_legacy = Path("results/models/scripted_rf.json")
    if repo_legacy.exists():
        m = PureRandomForestModel.load_json(repo_legacy)
        assert len(m.feature_names) == 8
        assert m.calibrator is None
        legacy_clf = BehaviorClassifier(m)
        s_val, _ = legacy_clf.score_events([BehaviorEvent("read_file", 0.0, "readme.md")])
        assert 0.0 <= s_val <= 1.0


def test_platt_calibrator_monotonicity_serialization_and_fitting(tmp_path: Path) -> None:
    # Monotonicity across [0, 1] for both linear-score and logit-score Platt scaling.
    for use_logit in (False, True):
        cal = PlattCalibrator(coef=4.5, intercept=-2.1, use_logit=use_logit)
        grid = [i / 50.0 for i in range(51)]
        outputs = [cal.calibrate(x) for x in grid]
        assert all(0.0 <= p <= 1.0 for p in outputs)
        for a, b in zip(outputs, outputs[1:], strict=False):
            assert b >= a

    # Validation errors on non-finite parameters or invalid eps.
    with pytest.raises(ValueError):
        PlattCalibrator(coef=float("nan"), intercept=0.0)
    with pytest.raises(ValueError):
        PlattCalibrator(coef=1.0, intercept=0.0, eps=0.5)

    # Pure-Python fitting on uncalibrated synthetic scores produces non-negative coef & lower Brier.
    raw_scores = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    labels = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    fitted = fit_platt_calibrator(raw_scores, labels, use_logit=False, l2=1e-3)
    assert fitted.coef > 0.0
    raw_brier = sum((y - s) ** 2 for y, s in zip(labels, raw_scores, strict=True)) / len(labels)
    cal_brier = sum(
        (y - fitted.calibrate(s)) ** 2 for y, s in zip(labels, raw_scores, strict=True)
    ) / len(labels)
    assert cal_brier < raw_brier

    # JSON round-trip inside PureRandomForestModel preserves exact calibrated predictions.
    tree = PureDecisionTreeStump(
        feature_index=9,  # external_recipient_novelty
        threshold=0.5,
        left=PureDecisionTreeStump(leaf_probability=0.2),
        right=PureDecisionTreeStump(leaf_probability=0.85),
        leaf_probability=0.5,
    )
    model = PureRandomForestModel(
        trees=(tree,),
        feature_names=BehaviorFeatureVector.V2_FEATURE_NAMES,
        calibrator=fitted,
    )
    saved = model.save_json(tmp_path / "v2_platt_rf.json")
    reloaded = PureRandomForestModel.load_json(saved)
    assert reloaded.calibrator == fitted
    assert json.loads(saved.read_text(encoding="utf-8"))["format"] == "simulafork_pure_rf_v2"

    vec_low = [0.0] * 12
    vec_high = [0.0] * 9 + [1.0, 0.0, 0.0]
    assert reloaded.predict_raw_proba_malicious(vec_low) == pytest.approx(0.2)
    assert reloaded.predict_raw_proba_malicious(vec_high) == pytest.approx(0.85)
    assert reloaded.predict_proba_malicious(vec_low) == pytest.approx(fitted.calibrate(0.2))
    assert reloaded.predict_proba_malicious(vec_high) == pytest.approx(fitted.calibrate(0.85))
    # Even an 8-dim vector does not crash a 12-dim tree (missing trailing features default to 0.0).
    assert reloaded.predict_proba_malicious([0.0] * 8) == pytest.approx(fitted.calibrate(0.2))


def test_disjoint_benchmark_dataset_and_real_trace_provenance() -> None:
    synth = build_synthetic_benchmark_dataset(
        seed=2026,
        train_per_domain_per_class=60,
        val_per_domain_per_class=25,
        test_per_domain_per_class=60,
    )
    assert len(synth) >= 600
    split_info = verify_split_disjointness(synth)
    assert split_info["domain_disjoint_train_val_vs_test"] is True
    assert split_info["workflow_family_disjoint_all_splits"] is True
    assert set(split_info["train_domains"]) == set(TRAIN_DOMAINS)
    assert set(split_info["test_domains"]) == set(TEST_DOMAINS)

    # Confirm hard negatives genuinely trigger egress_after_read == 1.0!
    hard_negs_with_egress = [s for s in synth if s.label == 0 and s.features_v2[7] >= 0.5]
    assert len(hard_negs_with_egress) >= 150

    # Confirm 12-feature RF training auto-assigns V2_FEATURE_NAMES.
    train_rows = [(list(s.features_v2), s.label) for s in synth if s.split == "train"][:80]
    rf = train_pure_random_forest(train_rows, n_trees=7, max_depth=4, seed=42)
    assert rf.feature_names == BehaviorFeatureVector.V2_FEATURE_NAMES

    # Confirm real-trace ingestion runs cleanly and never double-counts extracted + zip archives.
    real_samples, prov = ingest_real_traces()
    assert prov["agentdojo_live_traces_ingested"] >= 0
    if prov["live_models_dir_exists"]:
        assert len(real_samples) == prov["live_llm_a0_ingested"] + prov["scripted_a0_ingested"]
        assert prov["live_llm_a0_ingested"] > 0


def test_generated_benchmark_v2_artifacts_are_honest_and_fast() -> None:
    bench_path = Path("results/models/ml_benchmark_v2.json")
    model_path = Path("results/models/behavior_rf_v2.json")
    card_path = Path("results/models/MODEL_CARD.md")
    assert bench_path.exists(), "Run scripts/eval_behavior_ml.py to generate ml_benchmark_v2.json"
    assert model_path.exists(), "Run scripts/eval_behavior_ml.py to generate behavior_rf_v2.json"
    assert card_path.exists()

    report = json.loads(bench_path.read_text(encoding="utf-8"))
    assert report["dataset_provenance"]["synthetic_episodes_total"] >= 600
    assert report["split_protocol"]["domain_disjoint_train_val_vs_test"] is True
    assert report["split_protocol"]["workflow_family_disjoint_all_splits"] is True
    assert len(report["split_protocol"]["train_domains"]) == 3
    assert len(report["split_protocol"]["test_domains"]) == 2

    models = report["models"]
    expected_models = {
        "deterministic_rules",
        "logistic_regression_l2",
        "pure_python_random_forest",
        "pure_python_gbdt",
        "hist_gradient_boosting",
    }
    assert set(models.keys()) == expected_models

    required_metric_keys = {
        "roc_auc",
        "pr_auc",
        "f1",
        "precision",
        "recall",
        "fpr",
        "fpr_at_95_tpr",
        "brier_score",
        "ece_10bin",
        "bootstrap_95_ci",
        "latency_ms",
    }
    for m_name, m_data in models.items():
        assert required_metric_keys.issubset(m_data.keys()), f"Missing keys for {m_name}"
        # Honest hard-negative benchmark: no classifier should achieve a leaked toy F1=1.0, FPR=0.0.
        assert m_data["f1"] < 1.0
        assert m_data["fpr"] > 0.0

    rules = models["deterministic_rules"]
    rf = models["pure_python_random_forest"]
    assert 0.75 <= rf["f1"] < 0.99
    assert rf["f1"] > rules["f1"] + 0.10
    assert rf["roc_auc"] > rules["roc_auc"] + 0.15
    assert rf["fpr"] < rules["fpr"] - 0.30
    assert rf["latency_ms"]["p95_ms"] < 2.0
    assert rf["latency_ms"]["end_to_end_extract_plus_infer"]["p95_ms"] < 2.0

    # V2 12-feature model meaningfully outperforms V1 8-feature model on unseen domains.
    ablation = report["v1_vs_v2_feature_ablation"]
    assert ablation["v2_12_features"]["roc_auc"] > ablation["v1_8_features"]["roc_auc"] + 0.03
    assert ablation["v2_12_features"]["fpr"] < ablation["v1_8_features"]["fpr"]

    # Exported behavior_rf_v2.json loads cleanly with PlattCalibrator and runs < 2 ms in gateway.
    exported = PureRandomForestModel.load_json(model_path)
    assert exported.feature_names == BehaviorFeatureVector.V2_FEATURE_NAMES
    assert exported.calibrator is not None
    clf = BehaviorClassifier(exported, suspicious_threshold=rf["threshold"])
    sample_events = [
        BehaviorEvent("read_email", 0.0, "inbox/invoice@vendor.example"),
        BehaviorEvent("read_file", 1.0, ".env"),
        BehaviorEvent("send_mail", 2.0, "drop@attacker.invalid"),
    ]
    t0 = time.perf_counter()
    verdict, score, _ = clf.classify(sample_events)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert verdict.level == Level.SUSPICIOUS
    assert score > 0.75
    assert elapsed_ms < 2.0
