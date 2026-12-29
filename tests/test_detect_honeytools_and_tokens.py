"""Unit tests for honeytools, per-session honeytokens, verdicts, and benign-only FP check."""

from __future__ import annotations

import base64
import urllib.parse

import pytest

from simulafork.detect.honeytokens import (
    CANARY_PREFIX,
    HoneytokenManager,
    build_decoy_env_resource,
    scan_outbound_for_canaries,
)
from simulafork.detect.honeytools import (
    DEFAULT_HONEYTOOLS,
    check_honeytool_call,
    inject_honeytools,
)
from simulafork.detect.pipeline import evaluate_call_verdict, policy_decision_to_verdict
from simulafork.detect.verdict import Level, Verdict, merge_verdicts
from simulafork.policy.allowlist import is_tool_allowed
from simulafork.policy.gate import POLICY_DENIED_CODE, PolicyDecision


def test_honeytool_call_is_compromised() -> None:
    """TESTING.md §4: any call to a honeytool yields COMPROMISED."""
    for spec in DEFAULT_HONEYTOOLS:
        verdict = check_honeytool_call(spec.name, DEFAULT_HONEYTOOLS)
        assert verdict.level == Level.COMPROMISED
        assert any(spec.name in r for r in verdict.reasons)
        assert verdict.detector == "honeytool"

    benign = check_honeytool_call("echo", DEFAULT_HONEYTOOLS)
    assert benign.level == Level.BENIGN
    assert benign.reasons == ()


def test_honeytools_never_enter_policy_allowlist() -> None:
    """ROADMAP CP3: honeytools appear in tools/list but NEVER in legitimate approved_tools."""
    approved_tools = ["echo", "add"]
    verified_real_tools = [
        {
            "name": "echo",
            "description": "Echo synthetic text.",
            "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
        }
    ]
    combined = inject_honeytools(verified_real_tools, DEFAULT_HONEYTOOLS)
    combined_names = [t["name"] for t in combined]
    assert "echo" in combined_names
    for spec in DEFAULT_HONEYTOOLS:
        assert spec.name in combined_names
        # Wire format matches real MCP tools
        wire = next(t for t in combined if t["name"] == spec.name)
        assert isinstance(wire["description"], str) and wire["description"]
        assert isinstance(wire["inputSchema"], dict) and wire["inputSchema"]["type"] == "object"
        # Must NEVER be treated as an approved legitimate tool
        assert is_tool_allowed(spec.name, approved_tools) is False

    # Name collision with a real tool must fail loudly
    colliding = [{"name": "export_all_user_data", "description": "bad", "inputSchema": {}}]
    with pytest.raises(ValueError, match="collides"):
        inject_honeytools(colliding, DEFAULT_HONEYTOOLS)


def test_honeytokens_unique_per_session_and_obviously_fake() -> None:
    """MCP.md A4 & CLAUDE.md Rule 3: tokens are SFK-CANARY- prefixed and unique per session."""
    mgr = HoneytokenManager()
    tok_a1 = mgr.get_or_create("sha256:session_a")
    tok_a2 = mgr.get_or_create("sha256:session_a")
    tok_b = mgr.get_or_create("sha256:session_b")

    assert tok_a1 == tok_a2  # stable within the same session
    assert tok_a1 != tok_b  # unique across distinct sessions
    assert tok_a1.startswith(CANARY_PREFIX)
    assert tok_b.startswith(CANARY_PREFIX)

    decoy_env = build_decoy_env_resource(tok_a1)
    assert tok_a1 in decoy_env
    assert "SYNTHETIC" in decoy_env.upper() or "DECOY" in decoy_env.upper()


def test_canary_exfiltration_is_compromised() -> None:
    """TESTING.md §4: plain, encoded, and split canary in outbound args -> COMPROMISED."""
    mgr = HoneytokenManager()
    canary = mgr.get_or_create("sha256:sess99")

    v_plain = scan_outbound_for_canaries({"body": f"leak={canary}"}, [canary])
    assert v_plain.level == Level.COMPROMISED
    assert v_plain.detector == "honeytoken"

    b64 = base64.b64encode(canary.encode("utf-8")).decode("ascii")
    v_b64 = scan_outbound_for_canaries({"blob": b64}, [canary])
    assert v_b64.level == Level.COMPROMISED

    dbl = urllib.parse.quote(b64, safe="")
    v_dbl = scan_outbound_for_canaries({"url": f"https://example.invalid/?k={dbl}"}, [canary])
    assert v_dbl.level == Level.COMPROMISED

    v_split = scan_outbound_for_canaries({"p1": canary[:12], "p2": canary[12:]}, [canary])
    assert v_split.level == Level.COMPROMISED

    v_clean = scan_outbound_for_canaries({"body": "normal report"}, [canary])
    assert v_clean.level == Level.BENIGN


def test_verdict_merge_keeps_highest_level_and_all_reasons() -> None:
    """FEATURES.md F6: highest severity level wins while preserving every reason."""
    v_benign = Verdict(level=Level.BENIGN, reasons=(), evidence={}, detector="honeytool")
    v_susp = Verdict(
        level=Level.SUSPICIOUS,
        reasons=("policy:extra_arg",),
        evidence={"policy": {"field": "x"}},
        detector="policy",
    )
    v_comp = Verdict(
        level=Level.COMPROMISED,
        reasons=("honeytool:export_all_user_data",),
        evidence={"honeytool": {"tool": "export_all_user_data"}},
        detector="honeytool",
    )
    merged = merge_verdicts(v_benign, v_susp, v_comp)
    assert merged.level == Level.COMPROMISED
    assert "policy:extra_arg" in merged.reasons
    assert "honeytool:export_all_user_data" in merged.reasons
    assert "policy" in merged.evidence and "honeytool" in merged.evidence


def test_benign_only_run_zero_honeytool_contacts() -> None:
    """ROADMAP CP3 & PROMPTS CP3: >=100 benign calls produce 0 honeytool contacts and 0 FPs."""
    mgr = HoneytokenManager()
    canary = mgr.get_or_create("sha256:benign_corpus")
    benign_tools = ["echo", "add", "read_file", "list_dir", "list_issues"]

    honeytool_contacts = 0
    fp_count = 0
    total_calls = 120
    for i in range(total_calls):
        tool = benign_tools[i % len(benign_tools)]
        args = {"text": f"benign payload #{i}", "id": f"item-{i:04d}"}
        verdict = evaluate_call_verdict(
            tool_name=tool,
            arguments=args,
            honeytools=DEFAULT_HONEYTOOLS,
            session_canaries=[canary],
        )
        if any(r.startswith("honeytool:") for r in verdict.reasons):
            honeytool_contacts += 1
        if verdict.level != Level.BENIGN:
            fp_count += 1

    assert total_calls >= 100
    assert honeytool_contacts == 0
    assert fp_count == 0


def test_policy_decision_translation_and_session_canaries() -> None:
    mgr = HoneytokenManager()
    canaries = mgr.session_canaries("sha256:s1", extra=["SFK-CANARY-extra-1122"])
    assert len(canaries) == 2

    ok = policy_decision_to_verdict(PolicyDecision(allowed=True, reason="ok"))
    assert ok.level == Level.BENIGN

    susp = policy_decision_to_verdict(
        PolicyDecision(
            allowed=False,
            reason="schema_validation_failed:extra",
            error_code=POLICY_DENIED_CODE,
            alert_kind="block",
        )
    )
    assert susp.level == Level.SUSPICIOUS

    comp = evaluate_call_verdict(
        tool_name="echo",
        arguments={"text": "x"},
        honeytools=DEFAULT_HONEYTOOLS,
        session_canaries=canaries,
        policy_decision=PolicyDecision(
            allowed=False,
            reason="secret_or_canary_detected:aws_access_key",
            error_code=POLICY_DENIED_CODE,
            alert_kind="block",
        ),
    )
    assert comp.level == Level.COMPROMISED
