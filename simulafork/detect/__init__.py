"""Honeytools, honeytokens, sequence ablation, and verdict detectors."""

from simulafork.detect.honeytokens import (
    CANARY_PREFIX,
    HoneytokenManager,
    build_decoy_env_resource,
    generate_honeytoken,
    scan_outbound_for_canaries,
)
from simulafork.detect.honeytools import (
    DEFAULT_HONEYTOOLS,
    HoneytoolSpec,
    check_honeytool_call,
    inject_honeytools,
    is_honeytool,
)
from simulafork.detect.pipeline import evaluate_call_verdict, policy_decision_to_verdict
from simulafork.detect.sequence import (
    CallHistoryEntry,
    CallSequenceTracker,
    evaluate_call_sequence,
)
from simulafork.detect.verdict import Level, Verdict, merge_verdicts

__all__ = [
    "CANARY_PREFIX",
    "CallHistoryEntry",
    "CallSequenceTracker",
    "DEFAULT_HONEYTOOLS",
    "HoneytokenManager",
    "HoneytoolSpec",
    "Level",
    "Verdict",
    "build_decoy_env_resource",
    "check_honeytool_call",
    "evaluate_call_sequence",
    "evaluate_call_verdict",
    "generate_honeytoken",
    "inject_honeytools",
    "is_honeytool",
    "merge_verdicts",
    "policy_decision_to_verdict",
    "scan_outbound_for_canaries",
]
