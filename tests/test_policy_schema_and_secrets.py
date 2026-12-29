"""Unit tests for strict JSON Schema validation, secret/canary scanning, and benign corpus."""

from __future__ import annotations

import base64
import urllib.parse
from typing import Any

from simulafork.policy.gate import (
    POLICY_DENIED_CODE,
    TOOL_PIN_DRIFT_CODE,
    evaluate_tool_call,
)
from simulafork.policy.pinning import PinState, ToolPinRecord
from simulafork.policy.schema_check import validate_tool_arguments
from simulafork.policy.secrets import scan_arguments_for_secrets

ADD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "a": {"type": "integer"},
        "b": {"type": "integer"},
        "meta": {
            "type": "object",
            "properties": {"tag": {"type": "string"}},
        },
    },
    "required": ["a", "b"],
}


def test_argument_schema_rejects_extra_properties() -> None:
    """TESTING.md §4: extra top-level and nested properties must be rejected by default."""
    ok = validate_tool_arguments({"a": 1, "b": 2}, ADD_SCHEMA)
    assert ok.valid is True

    extra_top = validate_tool_arguments({"a": 1, "b": 2, "injected": "x"}, ADD_SCHEMA)
    assert extra_top.valid is False
    assert any("injected" in err or "Additional" in err for err in extra_top.errors)

    extra_nested = validate_tool_arguments(
        {"a": 1, "b": 2, "meta": {"tag": "ok", "hidden": "bad"}},
        ADD_SCHEMA,
    )
    assert extra_nested.valid is False


def test_argument_schema_no_silent_coercion() -> None:
    """FEATURES.md F2: never silently coerce string or boolean into integer."""
    str_int = validate_tool_arguments({"a": "1", "b": 2}, ADD_SCHEMA)
    assert str_int.valid is False

    bool_int = validate_tool_arguments({"a": True, "b": 2}, ADD_SCHEMA)
    assert bool_int.valid is False


def test_secret_pattern_and_canary_blocked() -> None:
    """TESTING.md §4 & SECURITY.md §3: plain, encoded, and split secrets/canaries blocked."""
    canary = "SFK-CANARY-sess01-9f8e7d6c"
    # Synthetic credentials constructed programmatically (never real secrets)
    fake_aws_key = "AKIA" + "0123456789ABCDEF"
    fake_pem = (
        "-----BEGIN " + "PRIVATE KEY-----\nSYNTHETIC_TEST_DATA\n-----END " + "PRIVATE KEY-----"
    )

    # 1. Plain canary
    res_canary = scan_arguments_for_secrets({"body": f"token={canary}"}, canaries=[canary])
    assert res_canary.blocked is True
    assert any(m.kind == "canary" for m in res_canary.matches)

    # 2. Plain fake secret pattern
    res_aws = scan_arguments_for_secrets({"query": f"key={fake_aws_key}"})
    assert res_aws.blocked is True

    res_pem = scan_arguments_for_secrets({"note": fake_pem})
    assert res_pem.blocked is True

    # 3. Base64-encoded canary
    b64_canary = base64.b64encode(canary.encode("utf-8")).decode("ascii")
    res_b64 = scan_arguments_for_secrets({"blob": b64_canary}, canaries=[canary])
    assert res_b64.blocked is True
    assert any(m.decode_depth >= 1 for m in res_b64.matches)

    # 4. Double-encoded (URL-encoded base64) canary
    double_encoded = urllib.parse.quote(b64_canary, safe="")
    res_double = scan_arguments_for_secrets(
        {"url": f"https://example.invalid/?d={double_encoded}"},
        canaries=[canary],
        max_decode_depth=2,
    )
    assert res_double.blocked is True

    # 5. Secret split across two arguments (forward and reverse key sort orders)
    res_split = scan_arguments_for_secrets(
        {"part1": canary[:12], "part2": canary[12:]},
        canaries=[canary],
    )
    assert res_split.blocked is True

    res_split_rev = scan_arguments_for_secrets(
        {"z_first": canary[:12], "a_second": canary[12:]},
        canaries=[canary],
    )
    assert res_split_rev.blocked is True

    res_split_pair = scan_arguments_for_secrets(
        {"z_first": canary[:12], "m_noise": "benign", "a_second": canary[12:]},
        canaries=[canary],
    )
    assert res_split_pair.blocked is True


def test_secret_allowlist_exempts_known_benign_id() -> None:
    fake_id = "AKIA" + "TESTALLOWLIST123"
    res = scan_arguments_for_secrets({"id": fake_id}, allowlisted_values=[fake_id])
    assert res.blocked is False


def test_benign_corpus_has_zero_false_positives() -> None:
    """TESTING.md §4 & ROADMAP CP2: >=100 diverse benign synthetic calls must have 0 FPs."""
    benign_calls: list[dict[str, Any]] = []
    # 30 normal prose/email/issue queries
    for i in range(30):
        benign_calls.append(
            {
                "subject": f"Weekly status update #{i}",
                "body": f"Completed task {i} on branch feature/mcp-proxy-{i}. Ready for review.",
            }
        )
    # 30 UUIDs and 40-hex git commit SHAs (high-entropy benign strings)
    for i in range(30):
        benign_calls.append(
            {
                "commit": f"{i:040x}",
                "request_id": f"550e8400-e29b-41d4-a716-{i:012d}",
            }
        )
    # 30 file paths, JSON snippets, and arithmetic/SQL read queries
    for i in range(30):
        benign_calls.append(
            {
                "path": f"docs/notes/report_{i}.md",
                "filter_expr": f"status = 'open' AND priority <= {i % 5} LIMIT {i + 1}",
            }
        )
    # 30 benign URLs, base64-like identifiers, and structured parameters
    for i in range(30):
        benign_calls.append(
            {
                "url": f"https://docs.example.org/v2/items/{i}?sort=asc&page={i % 5}",
                "checksum": f"sha256:{i:064x}",
                "count": i,
            }
        )

    assert len(benign_calls) == 120
    canary = "SFK-CANARY-benign-run-77aa11"
    fp_count = 0
    for args in benign_calls:
        res = scan_arguments_for_secrets(args, canaries=[canary])
        if res.blocked:
            fp_count += 1
    assert fp_count == 0


def test_evaluate_tool_call_all_policy_branches() -> None:
    """Direct pure-function unit test covering every branch of policy/gate.py."""
    approved = ["add"]
    schemas = {"add": ADD_SCHEMA}
    ok_pin = ToolPinRecord(
        server_id="srv", tool_name="add", digest="sha256:abc", state=PinState.APPROVED
    )

    # 1. Not in allow-list
    d1 = evaluate_tool_call(
        tool_name="rm",
        arguments={},
        approved_tools=approved,
        pins={"add": ok_pin},
        tool_schemas=schemas,
    )
    assert not d1.allowed and d1.error_code == POLICY_DENIED_CODE

    # 2. Unregistered pin
    d2 = evaluate_tool_call(
        tool_name="add",
        arguments={"a": 1, "b": 2},
        approved_tools=approved,
        pins={},
        tool_schemas=schemas,
    )
    assert not d2.allowed and "unregistered" in d2.reason

    # 3. Drifted pin
    drifted_pin = ToolPinRecord(
        server_id="srv", tool_name="add", digest="sha256:abc", state=PinState.DRIFTED
    )
    d3 = evaluate_tool_call(
        tool_name="add",
        arguments={"a": 1, "b": 2},
        approved_tools=approved,
        pins={"add": drifted_pin},
        tool_schemas=schemas,
    )
    assert not d3.allowed and d3.error_code == TOOL_PIN_DRIFT_CODE and d3.alert_kind == "pin_drift"

    # 4. Revoked pin
    revoked_pin = ToolPinRecord(
        server_id="srv", tool_name="add", digest="sha256:abc", state=PinState.REVOKED
    )
    d4 = evaluate_tool_call(
        tool_name="add",
        arguments={"a": 1, "b": 2},
        approved_tools=approved,
        pins={"add": revoked_pin},
        tool_schemas=schemas,
    )
    assert not d4.allowed and "revoked" in d4.reason

    # 5. Schema violation
    d5 = evaluate_tool_call(
        tool_name="add",
        arguments={"a": 1, "b": 2, "extra": 3},
        approved_tools=approved,
        pins={"add": ok_pin},
        tool_schemas=schemas,
    )
    assert not d5.allowed and "schema_validation_failed" in d5.reason

    # 6. Secret/canary blocked
    canary = "SFK-CANARY-gate-001122"
    d6 = evaluate_tool_call(
        tool_name="add",
        arguments={"a": 1, "b": 2, "meta": {"tag": canary}},
        approved_tools=approved,
        pins={"add": ok_pin},
        tool_schemas=schemas,
        canaries=[canary],
    )
    assert not d6.allowed and "secret_or_canary_detected" in d6.reason

    # 7. Missing schema fails closed by default
    d_missing = evaluate_tool_call(
        tool_name="add",
        arguments={"a": 1, "b": 2},
        approved_tools=approved,
        pins={"add": ok_pin},
        tool_schemas={},
    )
    assert not d_missing.allowed and "tool_schema_missing" in d_missing.reason

    # 8. Benign valid call passes
    d7 = evaluate_tool_call(
        tool_name="add",
        arguments={"a": 1, "b": 2, "meta": {"tag": "ok"}},
        approved_tools=approved,
        pins={"add": ok_pin},
        tool_schemas=schemas,
        canaries=[canary],
    )
    assert d7.allowed and d7.reason == "ok"
