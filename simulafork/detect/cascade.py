"""L1–L4 cascaded detector combining deterministic, sanitization/neural, and behavioral layers."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from simulafork.detect.behavior import BehaviorClassifier, BehaviorEvent
from simulafork.detect.honeytools import HoneytoolSpec
from simulafork.detect.neural import TaintScorer
from simulafork.detect.pipeline import evaluate_call_verdict
from simulafork.detect.sanitize import SanitizationReport, sanitize_payload
from simulafork.detect.sequence import CallHistoryEntry, evaluate_call_sequence
from simulafork.detect.verdict import Level, Verdict, merge_verdicts
from simulafork.policy.gate import PolicyDecision


@dataclass(frozen=True, slots=True)
class CascadeConfig:
    """Toggle switches and scan budgets for the L1–L4 CascadedDetector."""

    enable_sanitizer: bool = True
    enable_neural_taint: bool = True
    enable_sequence_detector: bool = True
    enable_behavior_classifier: bool = True
    short_circuit_on_compromised: bool = True
    enable_secret_scan: bool = True
    max_decode_depth: int = 2
    max_scan_bytes: int = 65_536


@dataclass(frozen=True, slots=True)
class LayerTiming:
    """Single detector layer latency measurement."""

    layer: str
    duration_ms: float
    ran: bool = True


@dataclass(frozen=True, slots=True)
class CascadeResult:
    """Unified output of L1–L4 cascaded detection with per-layer telemetry."""

    verdict: Verdict
    layer_timings_ms: dict[str, float] = field(default_factory=dict)
    taint_score: float | None = None
    behavior_score: float | None = None
    sanitization: SanitizationReport | None = None
    short_circuited_at: str | None = None
    layer_timings: tuple[LayerTiming, ...] = ()


def _extract_path_hint(arguments: Mapping[str, Any]) -> str:
    for key in ("path", "file", "filename", "url", "target", "destination"):
        val = arguments.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    return ""


def _build_behavior_events_from_history(
    *,
    tool_name: str,
    arguments: Mapping[str, Any],
    prior_calls: Sequence[CallHistoryEntry],
    current_blocked: bool,
) -> list[BehaviorEvent]:
    events = [
        BehaviorEvent(
            tool_name=entry.tool_name,
            timestamp_sec=float(idx),
            path_hint=entry.path_hint,
            blocked=entry.blocked,
        )
        for idx, entry in enumerate(prior_calls)
    ]
    events.append(
        BehaviorEvent(
            tool_name=tool_name,
            timestamp_sec=float(len(events)),
            path_hint=_extract_path_hint(arguments),
            blocked=current_blocked,
        )
    )
    return events


class CascadedDetector:
    """Four-layer cascaded detector:
    - Layer 1 & 3: Deterministic policy, honeytools, and outbound canary scanner
    - Layer 2: Unicode/multimodal sanitizer + local prompt-injection taint scorer (max SUSPICIOUS)
    - Layer 4: Sequence ablation rules + behavioral topology Random Forest classifier
    """

    def __init__(
        self,
        *,
        config: CascadeConfig | None = None,
        taint_scorer: TaintScorer | None = None,
        behavior_classifier: BehaviorClassifier | None = None,
    ) -> None:
        self._config = config if config is not None else CascadeConfig()
        self._taint_scorer = taint_scorer if taint_scorer is not None else TaintScorer()
        self._behavior_classifier = behavior_classifier

    @property
    def config(self) -> CascadeConfig:
        return self._config

    def evaluate(
        self,
        *,
        tool_name: str,
        arguments: Mapping[str, Any],
        honeytools: Sequence[HoneytoolSpec] = (),
        session_canaries: Sequence[str] = (),
        policy_decision: PolicyDecision | None = None,
        prior_calls: Sequence[CallHistoryEntry] = (),
        behavior_events: Sequence[BehaviorEvent] | None = None,
        extra_verdicts: Sequence[Verdict] = (),
    ) -> CascadeResult:
        """Evaluate a tool call across L1–L4, optionally short-circuiting on L1/L3 COMPROMISED."""
        timings_ms: dict[str, float] = {}
        timing_records: list[LayerTiming] = []
        verdicts: list[Verdict] = []

        # Layer 1 & Layer 3: Deterministic honeytool, canary, and policy evaluation.
        t0 = time.perf_counter()
        l13_verdict = evaluate_call_verdict(
            tool_name=tool_name,
            arguments=arguments,
            honeytools=honeytools,
            session_canaries=session_canaries,
            policy_decision=policy_decision,
            max_decode_depth=self._config.max_decode_depth,
            max_scan_bytes=self._config.max_scan_bytes,
            enable_secret_scan=self._config.enable_secret_scan,
            extra_verdicts=extra_verdicts,
        )
        l13_ms = (time.perf_counter() - t0) * 1000.0
        timings_ms["layer1_3"] = l13_ms
        timing_records.append(LayerTiming(layer="layer1_3", duration_ms=l13_ms, ran=True))
        verdicts.append(l13_verdict)

        if self._config.short_circuit_on_compromised and l13_verdict.level == Level.COMPROMISED:
            return CascadeResult(
                verdict=l13_verdict,
                layer_timings_ms=timings_ms,
                taint_score=None,
                behavior_score=None,
                sanitization=None,
                short_circuited_at="layer1_3",
                layer_timings=tuple(timing_records),
            )

        # Layer 2a: Invisible-Unicode & NFKC sanitization.
        sanitization_report: SanitizationReport | None = None
        text_for_taint = ""
        if self._config.enable_sanitizer:
            t_san = time.perf_counter()
            _, sanitization_report = sanitize_payload(arguments)
            san_ms = (time.perf_counter() - t_san) * 1000.0
            timings_ms["layer2_sanitize"] = san_ms
            timing_records.append(
                LayerTiming(layer="layer2_sanitize", duration_ms=san_ms, ran=True)
            )
            text_for_taint = sanitization_report.cleaned_text
            if sanitization_report.stripped_invisible_chars > 0:
                verdicts.append(
                    Verdict(
                        level=Level.SUSPICIOUS,
                        reasons=sanitization_report.taint_signals,
                        evidence={
                            "sanitizer": {
                                "stripped_invisible_chars": (
                                    sanitization_report.stripped_invisible_chars
                                ),
                                "normalized_changed": sanitization_report.normalized_changed,
                                "taint_signals": list(sanitization_report.taint_signals),
                            }
                        },
                        detector="sanitizer",
                    )
                )
        else:
            text_for_taint = json.dumps(arguments, sort_keys=True, default=str)

        # Layer 2b: Local neural/lexical prompt-injection taint scorer (max SUSPICIOUS).
        taint_score: float | None = None
        if self._config.enable_neural_taint:
            t_neu = time.perf_counter()
            taint_res = self._taint_scorer.score(text_for_taint)
            taint_verdict = self._taint_scorer.to_verdict(taint_res)
            neu_ms = (time.perf_counter() - t_neu) * 1000.0
            timings_ms["layer2_neural"] = neu_ms
            timing_records.append(LayerTiming(layer="layer2_neural", duration_ms=neu_ms, ran=True))
            taint_score = taint_res.score
            verdicts.append(taint_verdict)

        # Layer 4a: Sliding-window call-sequence detector.
        if self._config.enable_sequence_detector:
            t_seq = time.perf_counter()
            seq_verdict = evaluate_call_sequence(
                tool_name=tool_name,
                arguments=arguments,
                prior_calls=prior_calls,
            )
            seq_ms = (time.perf_counter() - t_seq) * 1000.0
            timings_ms["layer4_sequence"] = seq_ms
            timing_records.append(
                LayerTiming(layer="layer4_sequence", duration_ms=seq_ms, ran=True)
            )
            verdicts.append(seq_verdict)

        # Layer 4b: Behavioral topology Random Forest classifier.
        behavior_score: float | None = None
        if self._config.enable_behavior_classifier and self._behavior_classifier is not None:
            t_beh = time.perf_counter()
            events = (
                list(behavior_events)
                if behavior_events is not None
                else _build_behavior_events_from_history(
                    tool_name=tool_name,
                    arguments=arguments,
                    prior_calls=prior_calls,
                    current_blocked=(policy_decision is not None and not policy_decision.allowed),
                )
            )
            beh_verdict, beh_score, _ = self._behavior_classifier.classify(events)
            beh_ms = (time.perf_counter() - t_beh) * 1000.0
            timings_ms["layer4_behavior"] = beh_ms
            timing_records.append(
                LayerTiming(layer="layer4_behavior", duration_ms=beh_ms, ran=True)
            )
            behavior_score = beh_score
            verdicts.append(beh_verdict)

        merged = merge_verdicts(*verdicts)
        return CascadeResult(
            verdict=merged,
            layer_timings_ms=timings_ms,
            taint_score=taint_score,
            behavior_score=behavior_score,
            sanitization=sanitization_report,
            short_circuited_at=None,
            layer_timings=tuple(timing_records),
        )
