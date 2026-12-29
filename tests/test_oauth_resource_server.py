"""Tests for G7 OAuth 2.1 Resource Server (RFC 9728 / RFC 8707)."""

from __future__ import annotations

import base64
import json
import time
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from starlette.applications import Starlette

from simulafork.auth import (
    JWKSCache,
    OAuth2TokenVerifier,
    OAuthResourceServerConfig,
    OAuthVerificationError,
    build_protected_resource_metadata,
    build_www_authenticate_header,
    create_oauth_metadata_route,
    strip_client_authorization,
)

RESOURCE_URL = "https://mcp.simulafork.example/mcp"
AUTH_SERVER = "https://idp.simulafork.example"


def _rsa_keypair(kid: str) -> tuple[rsa.RSAPrivateKey, dict[str, Any]]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_jwk_json = jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key())
    pub_jwk: dict[str, Any] = json.loads(pub_jwk_json)
    pub_jwk["kid"] = kid
    pub_jwk["use"] = "sig"
    pub_jwk["alg"] = "RS256"
    return private_key, pub_jwk


def _ec_keypair(kid: str) -> tuple[ec.EllipticCurvePrivateKey, dict[str, Any]]:
    private_key = ec.generate_private_key(ec.SECP256R1())
    pub_jwk_json = jwt.algorithms.ECAlgorithm.to_jwk(private_key.public_key())
    pub_jwk: dict[str, Any] = json.loads(pub_jwk_json)
    pub_jwk["kid"] = kid
    pub_jwk["use"] = "sig"
    pub_jwk["alg"] = "ES256"
    return private_key, pub_jwk


def _oct_jwk(secret: bytes, kid: str) -> dict[str, Any]:
    k_val = base64.urlsafe_b64encode(secret).rstrip(b"=").decode("ascii")
    return {"kty": "oct", "kid": kid, "alg": "HS256", "k": k_val}


async def test_rfc9728_metadata_and_starlette_route() -> None:
    cfg = OAuthResourceServerConfig(
        resource_url=RESOURCE_URL,
        authorization_servers=[AUTH_SERVER],
        scope_tool_map={
            "mcp:write": ["write_file"],
            "mcp:read": ["read_file", "list_dir"],
        },
    )
    meta = build_protected_resource_metadata(cfg)
    assert meta == {
        "resource": RESOURCE_URL,
        "authorization_servers": [AUTH_SERVER],
        "bearer_methods_supported": ["header"],
        "scopes_supported": ["mcp:read", "mcp:write"],
    }

    app = Starlette(routes=[create_oauth_metadata_route(cfg)])
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="https://mcp.simulafork.example"
    ) as c:
        resp = await c.get("/.well-known/oauth-protected-resource/mcp")
    assert resp.status_code == 200
    assert resp.json() == meta


def test_www_authenticate_header_formatting() -> None:
    meta_url = "https://mcp.simulafork.example/.well-known/oauth-protected-resource/mcp"
    bare = build_www_authenticate_header(meta_url)
    assert bare == f'Bearer resource_metadata="{meta_url}"'

    with_err = build_www_authenticate_header(
        meta_url,
        error="invalid_token",
        error_description='Expired "token"\r\nInjected: yes',
    )
    assert f'resource_metadata="{meta_url}"' in with_err
    assert 'error="invalid_token"' in with_err
    assert "\r" not in with_err and "\n" not in with_err
    assert '\\"token\\"' in with_err


async def test_jwks_cache_ttl_and_key_rotation_refresh() -> None:
    priv_1, jwk_1 = _rsa_keypair("key-1")
    priv_2, jwk_2 = _rsa_keypair("key-2")
    active_keys: list[dict[str, Any]] = [jwk_1]
    now_ref = [1000.0]

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"{AUTH_SERVER}/.well-known/jwks.json"
        return httpx.Response(200, json={"keys": list(active_keys)})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        cache = JWKSCache(
            f"{AUTH_SERVER}/.well-known/jwks.json",
            ttl_sec=60.0,
            http_client=client,
            clock=lambda: now_ref[0],
        )
        cfg = OAuthResourceServerConfig(
            resource_url=RESOURCE_URL,
            authorization_servers=[AUTH_SERVER],
            jwks_url=f"{AUTH_SERVER}/.well-known/jwks.json",
            issuer=AUTH_SERVER,
            scope_tool_map={"tools:read": ["echo"]},
        )
        verifier = OAuth2TokenVerifier(cfg, jwks_cache=cache)

        exp_ts = int(time.time()) + 300
        tok_1 = jwt.encode(
            {
                "sub": "alice",
                "aud": RESOURCE_URL,
                "iss": AUTH_SERVER,
                "exp": exp_ts,
                "scope": "tools:read",
            },
            priv_1,
            algorithm="RS256",
            headers={"kid": "key-1"},
        )
        # First call fetches JWKS; second call within TTL hits cache.
        p1 = await verifier.verify(tok_1)
        p1_again = await verifier.verify(tok_1)
        assert p1.sub == "alice"
        assert p1_again.sub == "alice"
        assert cache.fetch_count == 1

        # Simulate key rotation on IdP before TTL expires.
        active_keys[:] = [jwk_1, jwk_2]
        tok_2 = jwt.encode(
            {
                "sub": "bob",
                "aud": RESOURCE_URL,
                "iss": AUTH_SERVER,
                "exp": exp_ts,
                "scope": "tools:read",
            },
            priv_2,
            algorithm="RS256",
            headers={"kid": "key-2"},
        )
        p2 = await verifier.verify(tok_2)
        assert p2.sub == "bob"
        assert cache.fetch_count == 2

        # Advance clock past TTL -> next lookup refreshes.
        now_ref[0] += 61.0
        await verifier.verify(tok_2)
        assert cache.fetch_count == 3


async def test_audience_expiry_issuer_and_scope_mapping() -> None:
    ec_priv, ec_jwk = _ec_keypair("ec-1")
    hmac_key = b"unit-test-hmac-material-32-bytes!!"
    hmac_jwk = _oct_jwk(hmac_key, "hs-1")

    cfg = OAuthResourceServerConfig(
        resource_url=RESOURCE_URL,
        authorization_servers=[AUTH_SERVER],
        jwks_static_keys={"keys": [ec_jwk, hmac_jwk]},
        issuer=AUTH_SERVER,
        scope_tool_map={
            "files:read": ["read_file", "list_files"],
            "mail:send": ["send_email"],
        },
    )
    verifier = OAuth2TokenVerifier(cfg)
    now_ts = 2_000_000_000.0

    # Valid EC token with multiple scopes
    valid_tok = jwt.encode(
        {
            "sub": "agent-42",
            "aud": RESOURCE_URL,
            "iss": AUTH_SERVER,
            "exp": int(now_ts + 120),
            "nbf": int(now_ts - 10),
            "jti": "tok-abc",
            "scope": "files:read unknown:scope",
        },
        ec_priv,
        algorithm="ES256",
        headers={"kid": "ec-1"},
    )
    principal = await verifier.verify(valid_tok, now=now_ts)
    assert principal.sub == "agent-42"
    assert principal.aud == RESOURCE_URL
    assert principal.iss == AUTH_SERVER
    assert principal.jti == "tok-abc"
    assert principal.scopes == frozenset({"files:read", "unknown:scope"})
    assert principal.allowed_tools == frozenset({"read_file", "list_files"})
    assert verifier.is_tool_allowed(principal, "read_file") is True
    assert verifier.is_tool_allowed(principal, "send_email") is False

    # Valid HMAC oct JWK token via Authorization header helper
    hmac_tok = jwt.encode(
        {
            "sub": "svc-1",
            "aud": [RESOURCE_URL, "https://other.example"],
            "iss": AUTH_SERVER,
            "exp": int(now_ts + 60),
            "scope": "mail:send",
        },
        hmac_key,
        algorithm="HS256",
        headers={"kid": "hs-1"},
    )
    p_hmac = await verifier.verify_authorization_header(f"Bearer {hmac_tok}", now=now_ts)
    assert p_hmac.allows_tool("send_email") is True

    # RFC 8707 audience rejection
    wrong_aud_tok = jwt.encode(
        {
            "sub": "agent-42",
            "aud": "https://wrong-resource.example/mcp",
            "iss": AUTH_SERVER,
            "exp": int(now_ts + 120),
        },
        ec_priv,
        algorithm="ES256",
        headers={"kid": "ec-1"},
    )
    with pytest.raises(OAuthVerificationError, match="audience"):
        await verifier.verify(wrong_aud_tok, now=now_ts)

    # Expired token rejection
    expired_tok = jwt.encode(
        {
            "sub": "agent-42",
            "aud": RESOURCE_URL,
            "iss": AUTH_SERVER,
            "exp": int(now_ts - 5),
        },
        ec_priv,
        algorithm="ES256",
        headers={"kid": "ec-1"},
    )
    with pytest.raises(OAuthVerificationError, match="expired"):
        await verifier.verify(expired_tok, now=now_ts)

    # Immature (nbf) token rejection
    future_tok = jwt.encode(
        {
            "sub": "agent-42",
            "aud": RESOURCE_URL,
            "iss": AUTH_SERVER,
            "exp": int(now_ts + 300),
            "nbf": int(now_ts + 60),
        },
        ec_priv,
        algorithm="ES256",
        headers={"kid": "ec-1"},
    )
    with pytest.raises(OAuthVerificationError, match="not yet valid"):
        await verifier.verify(future_tok, now=now_ts)

    # Issuer mismatch rejection
    wrong_iss_tok = jwt.encode(
        {
            "sub": "agent-42",
            "aud": RESOURCE_URL,
            "iss": "https://rogue-idp.example",
            "exp": int(now_ts + 120),
        },
        ec_priv,
        algorithm="ES256",
        headers={"kid": "ec-1"},
    )
    with pytest.raises(OAuthVerificationError, match="issuer"):
        await verifier.verify(wrong_iss_tok, now=now_ts)

    # Algorithm confusion (HS256 against EC key) rejected
    conf_tok = jwt.encode(
        {"sub": "agent-42", "aud": RESOURCE_URL, "iss": AUTH_SERVER, "exp": int(now_ts + 120)},
        hmac_key,
        algorithm="HS256",
        headers={"kid": "ec-1"},
    )
    with pytest.raises(OAuthVerificationError, match="not permitted"):
        await verifier.verify(conf_tok, now=now_ts)


def test_strip_client_authorization_enforces_no_token_passthrough() -> None:
    inbound = {
        "Authorization": "Bearer client-secret-access-token",
        "authorization": "Bearer duplicate-lower",
        "Proxy-Authorization": "Basic Zm9vOmJhcg==",
        "Content-Type": "application/json",
        "X-MCP-Task-Passport": "psp-token",
    }
    cleaned = strip_client_authorization(inbound)
    assert "Authorization" not in cleaned
    assert "authorization" not in cleaned
    assert "Proxy-Authorization" not in cleaned
    assert cleaned == {
        "Content-Type": "application/json",
        "X-MCP-Task-Passport": "psp-token",
    }
    # Also accessible as static helper on OAuth2TokenVerifier
    assert OAuth2TokenVerifier.strip_client_authorization(inbound) == cleaned
