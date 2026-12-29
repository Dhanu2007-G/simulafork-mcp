"""Security-critical edge-case coverage for OAuth, MRTR, Task Passports, IFC, and Telemetry."""

from __future__ import annotations

import base64
import json

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from simulafork.auth.oauth import (
    OAuthVerificationError,
    _extract_scopes,
    _resolve_verification_key,
)
from simulafork.ifc.labels import SinkClass, classify_tool_sink
from simulafork.ifc.vault import OpaqueHandleVault
from simulafork.proxy.mrtr import (
    MRTRError,
    MRTRManager,
    _b64url_decode,
    _extract_approval_decision,
    attach_sep2549_cache_hints,
)
from simulafork.proxy.passport import (
    PassportError,
    sign_task_passport,
    verify_task_passport,
)
from simulafork.telemetry import MCPTelemetry, TelemetryConfig
from simulafork.telemetry_errors import initialize as init_error_telemetry


def test_oauth_jwk_and_scope_edge_cases() -> None:
    # PEM raw key with invalid alg vs valid alg
    pem = "-----BEGIN PUBLIC KEY-----\nfake\n-----END PUBLIC KEY-----"
    with pytest.raises(OAuthVerificationError, match="not permitted for PEM"):
        _resolve_verification_key({"_raw_key": pem}, "HS256")
    key, algs = _resolve_verification_key({"_raw_key": pem}, "RS256")
    assert key == pem and "RS256" in algs

    # Symmetric raw key with invalid alg
    with pytest.raises(OAuthVerificationError, match="symmetric"):
        _resolve_verification_key({"_raw_key": b"secret"}, "RS256")

    # oct JWK branches
    with pytest.raises(OAuthVerificationError, match="'oct'"):
        _resolve_verification_key({"kty": "oct", "k": "abc"}, "RS256")
    with pytest.raises(OAuthVerificationError, match="missing 'k'"):
        _resolve_verification_key({"kty": "oct"}, "HS256")
    raw_k = base64.urlsafe_b64encode(b"supersecretkey").rstrip(b"=").decode()
    oct_key, oct_algs = _resolve_verification_key({"kty": "oct", "k": raw_k}, "HS256")
    assert oct_key == b"supersecretkey" and "HS256" in oct_algs

    # RSA / EC / OKP / unsupported kty branches
    with pytest.raises(OAuthVerificationError, match="'RSA'"):
        _resolve_verification_key({"kty": "RSA"}, "HS256")
    with pytest.raises(OAuthVerificationError, match="'EC'"):
        _resolve_verification_key({"kty": "EC"}, "HS256")
    with pytest.raises(OAuthVerificationError, match="'OKP'"):
        _resolve_verification_key({"kty": "OKP"}, "HS256")
    with pytest.raises(OAuthVerificationError, match="Unsupported JWK"):
        _resolve_verification_key({"kty": "WEIRD"}, "HS256")
    with pytest.raises(OAuthVerificationError, match="Invalid JWK"):
        _resolve_verification_key({"kty": "RSA", "n": "bad", "e": "bad"}, "RS256")

    # _extract_scopes string/list + scp string/list
    assert _extract_scopes({"scope": ["mcp:read", "mcp:write"], "scp": "extra:one"}) == frozenset(
        {"mcp:read", "mcp:write", "extra:one"}
    )
    assert _extract_scopes({"scope": "a b", "scp": ["c"]}) == frozenset({"a", "b", "c"})


def test_mrtr_error_and_pruning_branches() -> None:
    with pytest.raises(MRTRError, match="Empty base64url"):
        _b64url_decode("")
    with pytest.raises(MRTRError, match="Missing response"):
        _extract_approval_decision({"other": {}}, "req-1")
    with pytest.raises(MRTRError, match="must be a mapping"):
        _extract_approval_decision({"req-1": "not-a-dict"}, "req-1")
    with pytest.raises(MRTRError, match="must be a string"):
        _extract_approval_decision({"req-1": {"action": 123}}, "req-1")
    with pytest.raises(MRTRError, match="Unsupported"):
        _extract_approval_decision({"req-1": {"action": "maybe"}}, "req-1")
    with pytest.raises(MRTRError, match="content.approved"):
        _extract_approval_decision({"req-1": {"content": {"approved": "yes"}}}, "req-1")
    with pytest.raises(MRTRError, match="'approved' must be a boolean"):
        _extract_approval_decision({"req-1": {"approved": "yes"}}, "req-1")
    with pytest.raises(MRTRError, match="did not specify"):
        _extract_approval_decision({"req-1": {"content": {}}}, "req-1")
    assert _extract_approval_decision({"req-1": {"action": "accept"}}, "req-1")[0] is True
    assert _extract_approval_decision({"req-1": {"approved": False}}, "req-1")[0] is False

    with pytest.raises(ValueError, match="non-negative"):
        attach_sep2549_cache_hints({}, ttl_ms=-1, cache_scope="private")
    with pytest.raises(ValueError, match="cache_scope"):
        attach_sep2549_cache_hints({}, ttl_ms=100, cache_scope="invalid")

    with pytest.raises(ValueError):
        MRTRManager(b"")
    with pytest.raises(ValueError):
        MRTRManager(b"k", ttl_sec=0)

    mgr = MRTRManager(b"test-mrtr-secret", ttl_sec=10)
    with pytest.raises(ValueError):
        mgr.build_input_required(" ", "t", {}, "p")
    with pytest.raises(ValueError):
        mgr.build_input_required("c", " ", {}, "p")
    with pytest.raises(ValueError):
        mgr.build_input_required("c", "t", {}, " ")

    # Consume & prune expired state IDs
    env = mgr.build_input_required("corr1", "send_mail", {"to": "a"}, "Approve?", now=100.0)
    req_id = env["inputRequests"][0]["id"]
    dec = mgr.verify_input_response(
        env["requestState"],
        {req_id: {"action": "accept"}},
        expected_corr_key="corr1",
        expected_tool_name="send_mail",
        expected_arguments={"to": "a"},
        now=101.0,
        consume=True,
    )
    assert dec.approved is True
    mgr._prune_consumed(now=200.0)
    assert len(mgr._consumed_state_ids) == 0


def test_task_passport_validation_and_rs256_roundtrip() -> None:
    for kwargs in (
        {"sub": " ", "aud": "a", "iss": "i", "secret": "s"},
        {"sub": "u", "aud": " ", "iss": "i", "secret": "s"},
        {"sub": "u", "aud": "a", "iss": " ", "secret": "s"},
        {"sub": "u", "aud": "a", "iss": "i"},
        {"sub": "u", "aud": "a", "iss": "i", "secret": "s", "ttl_sec": 0},
        {"sub": "u", "aud": "a", "iss": "i", "secret": ""},
    ):
        with pytest.raises(PassportError):
            sign_task_passport(**kwargs)  # type: ignore[arg-type]

    # Real RS256 sign & verify roundtrip + wrong key rejection
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode()
    pub_pem = (
        priv.public_key()
        .public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode()
    )

    rs_tok = sign_task_passport(
        sub="agent-1",
        aud="mcp://gw",
        iss="auth.local",
        allowed_tools=("read_file",),
        allowed_destinations=("internal.local",),
        private_key_pem=priv_pem,
        now=1000.0,
    )
    verified = verify_task_passport(rs_tok, public_key_pem=pub_pem, now=1010.0)
    assert verified.sub == "agent-1" and verified.allowed_tools == ("read_file",)

    with pytest.raises(PassportError, match="public_key_pem is required"):
        verify_task_passport(rs_tok, now=1010.0)
    with pytest.raises(PassportError, match="RS256 signature verification failed"):
        verify_task_passport(rs_tok[:-4] + "AAAA", public_key_pem=pub_pem, now=1010.0)

    # Malformed token errors
    dummy_key = "test-key"
    with pytest.raises(PassportError):
        verify_task_passport("", secret=dummy_key)
    with pytest.raises(PassportError):
        verify_task_passport("a.b", secret=dummy_key)
    with pytest.raises(PassportError):
        verify_task_passport("not-json.not-json.sig", secret=dummy_key)
    bad_alg_h = base64.urlsafe_b64encode(json.dumps({"alg": "NONE"}).encode()).rstrip(b"=").decode()
    bad_p = base64.urlsafe_b64encode(json.dumps({"sub": "u"}).encode()).rstrip(b"=").decode()
    with pytest.raises(PassportError, match="Unsupported"):
        verify_task_passport(f"{bad_alg_h}.{bad_p}.sig", secret=dummy_key)


def test_ifc_labels_vault_and_telemetry_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    # Additional sink classification patterns & MCP tool annotations
    assert classify_tool_sink("shell_exec") == SinkClass.PRIVILEGED_EXEC
    assert classify_tool_sink("http_post") == SinkClass.EXTERNAL_EGRESS
    assert classify_tool_sink("write_file") == SinkClass.INTERNAL_WRITE
    assert classify_tool_sink("list_dir") == SinkClass.READ_ONLY
    assert classify_tool_sink("custom_a", {"destructiveHint": True}) == SinkClass.PRIVILEGED_EXEC
    assert (
        classify_tool_sink("custom_b", {"openWorldHint": True, "readOnlyHint": False})
        == SinkClass.EXTERNAL_EGRESS
    )
    assert classify_tool_sink("custom_c", {"readOnlyHint": True}) == SinkClass.READ_ONLY
    assert classify_tool_sink("custom_d", {"readOnlyHint": False}) == SinkClass.INTERNAL_WRITE

    vault = OpaqueHandleVault(max_sessions=2, max_handles_per_session=2)
    sealed_payload, handles = vault.seal_response_payload(
        "s1",
        "read_file",
        {
            "content": [
                {
                    "type": "text",
                    "text": (
                        "API_KEY=sk-live-secret-111111111111\n"
                        "TOKEN=ghp_123456789012345678901234567890123456\n"
                        "SECRET=AKIAIOSFODNN7EXAMPLE"
                    ),
                }
            ]
        },
    )
    assert len(handles) >= 2 and isinstance(sealed_payload, dict)
    rehyd = vault.rehydrate_arguments(
        "s1", {"token": handles[-1].handle, "nested": [handles[-1].handle]}
    )
    assert isinstance(rehyd, dict)
    vault.seal_response_payload(
        "s2",
        "read_file",
        {"content": [{"type": "text", "text": "API_KEY=sk-live-secret-222222222222"}]},
    )
    vault.seal_response_payload(
        "s3",
        "read_file",
        {"content": [{"type": "text", "text": "API_KEY=sk-live-secret-333333333333"}]},
    )
    assert vault.lookup("s1", handles[0].handle) is None

    # OpenTelemetry SDK init + span lifecycle + Sentry disabled path
    tel = MCPTelemetry(TelemetryConfig(enabled=True, service_name="simulafork-test"))
    with tel.start_mcp_span(
        method="tools/call",
        tool_name="read_file",
        traceparent="00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
    ) as sp:
        sp.set_attribute("test.ok", True)
        sp.mark_tool_error()
    monkeypatch.delenv("SIMULAFORK_SENTRY_DSN", raising=False)
    init_error_telemetry()
