"""Tests for G7 signed SEMFW task passports and PassportStrategy correlation."""

from __future__ import annotations

import base64
import json
import time

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from simulafork.proxy.correlation import (
    CorrelationContext,
    CorrelationResolver,
    GatewayHandleStrategy,
    PassportStrategy,
    SessionHeaderStrategy,
    StdioConnectionStrategy,
    TraceParentStrategy,
    build_default_strategies,
)
from simulafork.proxy.passport import (
    PassportError,
    check_passport_scope,
    sign_task_passport,
    verify_task_passport,
)

TEST_SIGNING_KEY = "passport-unit-test-hmac-key-32bytes"
VALID_TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"


def test_hs256_sign_and_verify_roundtrip() -> None:
    now_ts = 1_800_000_000.0
    token = sign_task_passport(
        jti="task-001",
        sub="agent-alpha",
        aud="simulafork-gw",
        iss="semfw-orchestrator",
        allowed_tools=["read_file", "send_email"],
        allowed_destinations=["@corp.example", "https://api.corp.example/v1"],
        ttl_sec=120,
        secret=TEST_SIGNING_KEY,
        now=now_ts,
    )
    passport = verify_task_passport(
        token,
        secret=TEST_SIGNING_KEY,
        expected_issuer="semfw-orchestrator",
        expected_audience="simulafork-gw",
        now=now_ts + 30,
    )
    assert passport.jti == "task-001"
    assert passport.sub == "agent-alpha"
    assert passport.aud == "simulafork-gw"
    assert passport.iss == "semfw-orchestrator"
    assert passport.allowed_tools == ("read_file", "send_email")
    assert passport.allowed_destinations == ("@corp.example", "https://api.corp.example/v1")
    assert passport.exp == int(now_ts + 120)


def test_rs256_sign_and_verify_roundtrip() -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("ascii")
    pub_pem = (
        private_key.public_key()
        .public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("ascii")
    )

    now_ts = 1_800_000_000.0
    token = sign_task_passport(
        jti="rsa-task-9",
        sub="agent-rsa",
        aud="simulafork-gw",
        iss="semfw-rsa",
        allowed_tools=["echo"],
        private_key_pem=priv_pem,
        ttl_sec=60,
        now=now_ts,
    )
    passport = verify_task_passport(
        token,
        public_key_pem=pub_pem,
        expected_issuer="semfw-rsa",
        expected_audience="simulafork-gw",
        now=now_ts + 10,
    )
    assert passport.jti == "rsa-task-9"
    assert passport.allowed_tools == ("echo",)


def test_passport_rejects_tampering_expiry_and_claim_mismatch() -> None:
    now_ts = 1_800_000_000.0
    token = sign_task_passport(
        jti="task-tamper",
        sub="agent-1",
        aud="gw-1",
        iss="iss-1",
        allowed_tools=["read_file"],
        ttl_sec=60,
        secret=TEST_SIGNING_KEY,
        now=now_ts,
    )

    # Tamper with payload to escalate allowed_tools
    h_b64, p_b64, s_b64 = token.split(".")
    padded = p_b64 + "=" * (-len(p_b64) % 4)
    claims = json.loads(base64.urlsafe_b64decode(padded))
    claims["allowed_tools"] = ["*"]
    tampered_p = (
        base64.urlsafe_b64encode(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
        .rstrip(b"=")
        .decode("ascii")
    )
    tampered_tok = f"{h_b64}.{tampered_p}.{s_b64}"

    with pytest.raises(PassportError, match="HMAC signature"):
        verify_task_passport(tampered_tok, secret=TEST_SIGNING_KEY, now=now_ts + 5)

    # Wrong signing key
    wrong_key = "different-key"
    with pytest.raises(PassportError, match="HMAC signature"):
        verify_task_passport(token, secret=wrong_key, now=now_ts + 5)

    # Expired
    with pytest.raises(PassportError, match="expired"):
        verify_task_passport(token, secret=TEST_SIGNING_KEY, now=now_ts + 61)

    # Issuer / audience mismatch
    with pytest.raises(PassportError, match="issuer"):
        verify_task_passport(
            token, secret=TEST_SIGNING_KEY, expected_issuer="other-iss", now=now_ts + 5
        )
    with pytest.raises(PassportError, match="audience"):
        verify_task_passport(
            token, secret=TEST_SIGNING_KEY, expected_audience="other-aud", now=now_ts + 5
        )


def test_passport_scope_and_destination_enforcement() -> None:
    now_ts = 1_800_000_000.0
    tok = sign_task_passport(
        jti="scope-1",
        sub="agent-1",
        aud="gw",
        iss="iss",
        allowed_tools=["read_file", "send_email", "http_post"],
        allowed_destinations=[
            "@corp.example",
            "https://api.corp.example/hooks",
            "*.partner.example",
        ],
        secret=TEST_SIGNING_KEY,
        now=now_ts,
    )
    passport = verify_task_passport(tok, secret=TEST_SIGNING_KEY, now=now_ts + 1)

    # Allowed tool with no destinations
    ok, _ = check_passport_scope(passport, "read_file", {"path": "/workspace/readme.md"})
    assert ok is True

    # Disallowed tool
    ok, reason = check_passport_scope(passport, "delete_database", {})
    assert ok is False
    assert "not permitted" in reason

    # Allowed email & URL destinations
    assert (
        check_passport_scope(
            passport, "send_email", {"to": "alice@corp.example", "body": "status report"}
        )[0]
        is True
    )
    assert (
        check_passport_scope(
            passport, "http_post", {"url": "https://api.corp.example/hooks/notify"}
        )[0]
        is True
    )
    assert (
        check_passport_scope(passport, "http_post", {"url": "https://sync.partner.example/upload"})[
            0
        ]
        is True
    )

    # Disallowed destinations (exfiltration & lookalike domain)
    ok_exfil, reason_exfil = check_passport_scope(
        passport, "send_email", {"recipients": ["alice@corp.example", "attacker@evil.example"]}
    )
    assert ok_exfil is False
    assert "attacker@evil.example" in reason_exfil

    ok_lookalike, _ = check_passport_scope(
        passport, "http_post", {"url": "https://evilpartner.example/steal"}
    )
    assert ok_lookalike is False

    ok_wrong_path, _ = check_passport_scope(
        passport, "http_post", {"url": "https://api.corp.example/admin"}
    )
    assert ok_wrong_path is False


def test_passport_strategy_priority_and_sources() -> None:
    token = sign_task_passport(
        jti="psp-priority-42",
        sub="agent-1",
        aud="toy-echo",
        iss="semfw",
        allowed_tools=["echo"],
        ttl_sec=300,
        secret=TEST_SIGNING_KEY,
    )
    strategies = build_default_strategies(
        ["passport", "traceparent", "session_header", "gateway_handle", "stdio_connection"],
        passport_secret=TEST_SIGNING_KEY,
        passport_issuer="semfw",
        passport_audience="toy-echo",
    )
    resolver = CorrelationResolver(secret=b"corr-hmac-secret", strategies=strategies)

    # Passport in _meta wins over traceparent and session header
    ctx_meta = CorrelationContext(
        principal="agent-1",
        audience="toy-echo",
        meta={"task_passport": token, "traceparent": VALID_TRACEPARENT},
        headers={"Mcp-Session-Id": "sess-1"},
        connection_id="stdio-1",
    )
    res_meta = resolver.resolve(ctx_meta)
    assert res_meta.strategy == "passport"
    assert res_meta.task_id == "psp-priority-42"

    # Passport in X-MCP-Task-Passport header produces identical corr_key
    ctx_hdr = CorrelationContext(
        principal="agent-1",
        audience="toy-echo",
        meta={"traceparent": VALID_TRACEPARENT},
        headers={"x-mcp-task-passport": token},
        connection_id="stdio-1",
    )
    res_hdr = resolver.resolve(ctx_hdr)
    assert res_hdr.strategy == "passport"
    assert res_hdr.task_id == "psp-priority-42"
    assert res_hdr.corr_key == res_meta.corr_key

    # Expired/invalid passport falls back to traceparent
    expired_token = sign_task_passport(
        jti="psp-old",
        sub="agent-1",
        aud="toy-echo",
        iss="semfw",
        exp=int(time.time()) - 10,
        secret=TEST_SIGNING_KEY,
    )
    ctx_expired = CorrelationContext(
        principal="agent-1",
        audience="toy-echo",
        meta={"task_passport": expired_token, "traceparent": VALID_TRACEPARENT},
        headers={},
        connection_id="stdio-1",
    )
    res_fallback = resolver.resolve(ctx_expired)
    assert res_fallback.strategy == "traceparent"

    # Unconfigured PassportStrategy fails closed (does not trust unsigned/unverified tokens)
    unconfigured = PassportStrategy()
    assert unconfigured.extract_task_id(ctx_meta) is None


def test_default_strategy_order_backward_compatible() -> None:
    default_names = ["traceparent", "session_header", "gateway_handle", "stdio_connection"]
    built = build_default_strategies(default_names)
    assert [s.name for s in built] == default_names
    assert isinstance(built[0], TraceParentStrategy)
    assert isinstance(built[1], SessionHeaderStrategy)
    assert isinstance(built[2], GatewayHandleStrategy)
    assert isinstance(built[3], StdioConnectionStrategy)
