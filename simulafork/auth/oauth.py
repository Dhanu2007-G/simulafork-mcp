"""OAuth 2.1 Resource Server implementation for MCP (RFC 9728 & RFC 8707).

Provides:
- Protected Resource Metadata document at ``/.well-known/oauth-protected-resource/mcp``
- RFC 9728 ``WWW-Authenticate: Bearer resource_metadata="..."`` challenge construction
- Async JWKS fetching with TTL caching, key-rotation refresh on unknown ``kid``, and
  offline static key injection
- Strict Bearer JWT verification (signature, ``exp``, ``nbf``, ``iss``, RFC 8707 ``aud``)
- OAuth scope-to-MCP-tool authorization mapping
- Explicit no-token-passthrough header stripping for upstream calls
"""

from __future__ import annotations

import asyncio
import base64
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
import jwt
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

_HMAC_ALGORITHMS: frozenset[str] = frozenset({"HS256", "HS384", "HS512"})
_RSA_ALGORITHMS: frozenset[str] = frozenset({"RS256", "RS384", "RS512", "PS256", "PS384", "PS512"})
_EC_ALGORITHMS: frozenset[str] = frozenset({"ES256", "ES384", "ES512"})
_OKP_ALGORITHMS: frozenset[str] = frozenset({"EdDSA"})
_ALLOWED_ALGORITHMS: frozenset[str] = (
    _HMAC_ALGORITHMS | _RSA_ALGORITHMS | _EC_ALGORITHMS | _OKP_ALGORITHMS
)
_STRIPPED_AUTH_HEADERS: frozenset[str] = frozenset({"authorization", "proxy-authorization"})
_PROTECTED_RESOURCE_WELL_KNOWN_PATH = "/.well-known/oauth-protected-resource/mcp"


class OAuthVerificationError(ValueError):
    """Raised when an OAuth 2.1 Bearer token fails validation."""

    def __init__(
        self,
        message: str,
        *,
        error: str = "invalid_token",
        status_code: int = 401,
    ) -> None:
        super().__init__(message)
        self.error = error
        self.error_description = message
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class OAuthResourceServerConfig:
    """Configuration for the MCP OAuth 2.1 Protected Resource Server."""

    resource_url: str
    authorization_servers: Sequence[str] = ()
    jwks_url: str | None = None
    jwks_static_keys: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None
    audience: str | None = None
    issuer: str | None = None
    scope_tool_map: Mapping[str, Sequence[str]] = field(default_factory=dict)
    jwks_cache_ttl_sec: float = 300.0

    def __post_init__(self) -> None:
        if not self.resource_url.strip():
            raise ValueError("resource_url must be non-empty.")
        if self.jwks_cache_ttl_sec <= 0:
            raise ValueError("jwks_cache_ttl_sec must be positive.")

    @property
    def expected_audience(self) -> str:
        """RFC 8707 resource indicator audience expected in access tokens."""
        return self.audience if self.audience is not None else self.resource_url


@dataclass(frozen=True, slots=True)
class OAuthPrincipal:
    """Verified OAuth 2.1 principal and resolved MCP tool permissions."""

    sub: str
    aud: str
    iss: str | None
    scopes: frozenset[str]
    allowed_tools: frozenset[str]
    jti: str | None
    claims: Mapping[str, Any]

    def allows_tool(self, tool_name: str) -> bool:
        """Return True if the principal's scopes permit invoking ``tool_name``."""
        return "*" in self.allowed_tools or tool_name in self.allowed_tools


def _escape_header_param(value: str) -> str:
    cleaned = value.replace("\r", " ").replace("\n", " ")
    return cleaned.replace("\\", "\\\\").replace('"', '\\"')


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def _normalize_static_keys(
    raw: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Normalize static JWKS input into a list of JWK-like dictionaries."""
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        keys_field = raw.get("keys")
        if isinstance(keys_field, list):
            return [dict(item) for item in keys_field if isinstance(item, Mapping)]
        if "kty" in raw:
            return [dict(raw)]
        normalized: list[dict[str, Any]] = []
        for kid, entry in raw.items():
            if isinstance(entry, Mapping):
                item = dict(entry)
                item.setdefault("kid", str(kid))
                normalized.append(item)
            elif isinstance(entry, (str, bytes)):
                normalized.append({"kid": str(kid), "_raw_key": entry})
        return normalized
    return [dict(item) for item in raw if isinstance(item, Mapping)]


def build_protected_resource_metadata(cfg: OAuthResourceServerConfig) -> dict[str, Any]:
    """Build the RFC 9728 Protected Resource Metadata document for ``/mcp``."""
    return {
        "resource": cfg.resource_url,
        "authorization_servers": list(cfg.authorization_servers),
        "bearer_methods_supported": ["header"],
        "scopes_supported": sorted(cfg.scope_tool_map.keys()),
    }


def build_www_authenticate_header(
    resource_metadata_url: str,
    *,
    error: str | None = None,
    error_description: str | None = None,
) -> str:
    """Build an RFC 9728 / OAuth 2.1 ``WWW-Authenticate`` challenge header."""
    parts = [f'resource_metadata="{_escape_header_param(resource_metadata_url)}"']
    if error is not None and error.strip():
        parts.append(f'error="{_escape_header_param(error.strip())}"')
    if error_description is not None and error_description.strip():
        parts.append(f'error_description="{_escape_header_param(error_description.strip())}"')
    return "Bearer " + ", ".join(parts)


def strip_client_authorization(headers: Mapping[str, str]) -> dict[str, str]:
    """Strip client Authorization headers to enforce MCP OAuth 2.1 no-token-passthrough."""
    return {
        key: value for key, value in headers.items() if key.lower() not in _STRIPPED_AUTH_HEADERS
    }


def derive_resource_metadata_url(resource_url: str) -> str:
    """Derive the RFC 9728 well-known metadata URL from ``resource_url``."""
    parts = urlsplit(resource_url)
    if parts.scheme and parts.netloc:
        return urlunsplit((parts.scheme, parts.netloc, _PROTECTED_RESOURCE_WELL_KNOWN_PATH, "", ""))
    return resource_url.rstrip("/") + _PROTECTED_RESOURCE_WELL_KNOWN_PATH


class JWKSCache:
    """Async JWKS fetcher with TTL caching, key-rotation refresh, and static key support."""

    def __init__(
        self,
        jwks_url: str | None = None,
        *,
        static_keys: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        ttl_sec: float = 300.0,
        http_client: httpx.AsyncClient | None = None,
        timeout_sec: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_sec <= 0:
            raise ValueError("ttl_sec must be positive.")
        if timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive.")
        self._jwks_url = jwks_url
        self._static_keys: list[dict[str, Any]] = _normalize_static_keys(static_keys)
        self._ttl_sec = ttl_sec
        self._http_client = http_client
        self._timeout_sec = timeout_sec
        self._clock = clock
        self._cached_keys: list[dict[str, Any]] = []
        self._fetched_at: float | None = None
        self._fetch_count = 0
        self._lock = asyncio.Lock()

    @property
    def fetch_count(self) -> int:
        """Number of remote JWKS HTTP fetches completed."""
        return self._fetch_count

    def _is_expired(self) -> bool:
        if self._fetched_at is None:
            return True
        return (self._clock() - self._fetched_at) >= self._ttl_sec

    async def _fetch_remote_keys(self) -> list[dict[str, Any]]:
        if not self._jwks_url:
            return []
        if self._http_client is not None:
            resp = await self._http_client.get(self._jwks_url)
        else:
            async with httpx.AsyncClient(timeout=self._timeout_sec) as client:
                resp = await client.get(self._jwks_url)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, Mapping) or not isinstance(payload.get("keys"), list):
            raise OAuthVerificationError("JWKS endpoint did not return a valid 'keys' list.")
        keys = [dict(item) for item in payload["keys"] if isinstance(item, Mapping)]
        self._cached_keys = keys
        self._fetched_at = self._clock()
        self._fetch_count += 1
        return keys

    async def get_keys(self, *, force_refresh: bool = False) -> list[dict[str, Any]]:
        """Return all available keys (static + cached/fetched remote JWKS)."""
        remote_keys: list[dict[str, Any]] = []
        if self._jwks_url:
            async with self._lock:
                if force_refresh or self._is_expired():
                    remote_keys = await self._fetch_remote_keys()
                else:
                    remote_keys = list(self._cached_keys)
        return [*self._static_keys, *remote_keys]

    @staticmethod
    def _find_matching_key(
        keys: Sequence[dict[str, Any]],
        kid: str | None,
    ) -> dict[str, Any] | None:
        if kid is not None:
            for item in keys:
                if item.get("kid") == kid:
                    return item
            return None
        if len(keys) == 1:
            return keys[0]
        return None

    async def get_key(self, kid: str | None = None) -> dict[str, Any] | None:
        """Resolve a key by ``kid``, triggering a rotation refresh on cache miss."""
        static_match = self._find_matching_key(self._static_keys, kid)
        if static_match is not None:
            return static_match

        if not self._jwks_url:
            return None

        was_expired = self._is_expired()
        keys = await self.get_keys(force_refresh=False)
        match = self._find_matching_key(keys, kid)
        if match is not None:
            return match

        # Key rotation: if the cache was warm (not just fetched) and an unknown kid arrived,
        # refresh once from the remote JWKS endpoint.
        if kid is not None and not was_expired:
            refreshed = await self.get_keys(force_refresh=True)
            return self._find_matching_key(refreshed, kid)
        return None


def _resolve_verification_key(
    jwk_entry: Mapping[str, Any],
    alg: str,
) -> tuple[Any, list[str]]:
    """Convert a JWK dictionary or raw key entry into a PyJWT key and allowed algorithms."""
    if "_raw_key" in jwk_entry:
        raw_key = jwk_entry["_raw_key"]
        raw_text = (
            raw_key.decode("utf-8", errors="ignore") if isinstance(raw_key, bytes) else raw_key
        )
        if isinstance(raw_text, str) and "-----BEGIN " in raw_text:
            allowed_asym = sorted(_RSA_ALGORITHMS | _EC_ALGORITHMS | _OKP_ALGORITHMS)
            if alg not in allowed_asym:
                raise OAuthVerificationError(f"Algorithm '{alg}' not permitted for PEM key.")
            return raw_key, allowed_asym
        if alg not in _HMAC_ALGORITHMS:
            raise OAuthVerificationError(f"Algorithm '{alg}' not permitted for symmetric key.")
        return raw_key, sorted(_HMAC_ALGORITHMS)

    kty = str(jwk_entry.get("kty", ""))
    if kty == "oct":
        if alg not in _HMAC_ALGORITHMS:
            raise OAuthVerificationError(f"Algorithm '{alg}' not permitted for 'oct' JWK.")
        raw_k = jwk_entry.get("k")
        if not isinstance(raw_k, str) or not raw_k:
            raise OAuthVerificationError("Symmetric 'oct' JWK is missing 'k' material.")
        return _b64url_decode(raw_k), sorted(_HMAC_ALGORITHMS)

    if kty == "RSA":
        if alg not in _RSA_ALGORITHMS:
            raise OAuthVerificationError(f"Algorithm '{alg}' not permitted for 'RSA' JWK.")
        allowed = sorted(_RSA_ALGORITHMS)
    elif kty == "EC":
        if alg not in _EC_ALGORITHMS:
            raise OAuthVerificationError(f"Algorithm '{alg}' not permitted for 'EC' JWK.")
        allowed = sorted(_EC_ALGORITHMS)
    elif kty == "OKP":
        if alg not in _OKP_ALGORITHMS:
            raise OAuthVerificationError(f"Algorithm '{alg}' not permitted for 'OKP' JWK.")
        allowed = sorted(_OKP_ALGORITHMS)
    else:
        raise OAuthVerificationError(f"Unsupported JWK key type: '{kty}'.")

    try:
        pyjwk = jwt.PyJWK.from_dict(dict(jwk_entry))
    except jwt.PyJWTError as exc:
        raise OAuthVerificationError(f"Invalid JWK material: {exc}") from exc
    return pyjwk.key, allowed


def _extract_scopes(claims: Mapping[str, Any]) -> frozenset[str]:
    scopes: set[str] = set()
    raw_scope = claims.get("scope")
    if isinstance(raw_scope, str):
        scopes.update(part for part in raw_scope.split() if part)
    elif isinstance(raw_scope, list):
        scopes.update(str(part).strip() for part in raw_scope if isinstance(part, str) and part)
    raw_scp = claims.get("scp")
    if isinstance(raw_scp, list):
        scopes.update(str(part).strip() for part in raw_scp if isinstance(part, str) and part)
    elif isinstance(raw_scp, str):
        scopes.update(part for part in raw_scp.split() if part)
    return frozenset(scopes)


class OAuth2TokenVerifier:
    """Validates OAuth 2.1 Bearer JWTs for an MCP Protected Resource Server."""

    def __init__(
        self,
        config: OAuthResourceServerConfig,
        *,
        jwks_cache: JWKSCache | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._jwks_cache = (
            jwks_cache
            if jwks_cache is not None
            else JWKSCache(
                config.jwks_url,
                static_keys=config.jwks_static_keys,
                ttl_sec=config.jwks_cache_ttl_sec,
                http_client=http_client,
            )
        )

    @property
    def config(self) -> OAuthResourceServerConfig:
        return self._config

    @property
    def jwks_cache(self) -> JWKSCache:
        return self._jwks_cache

    @staticmethod
    def strip_client_authorization(headers: Mapping[str, str]) -> dict[str, str]:
        """Strip client Authorization headers to enforce no-token-passthrough."""
        return strip_client_authorization(headers)

    def resource_metadata_url(self) -> str:
        """Return the RFC 9728 metadata URL advertised in WWW-Authenticate headers."""
        return derive_resource_metadata_url(self._config.resource_url)

    def build_challenge(
        self,
        *,
        error: str | None = None,
        error_description: str | None = None,
    ) -> str:
        """Build a WWW-Authenticate header pointing clients to resource metadata."""
        return build_www_authenticate_header(
            self.resource_metadata_url(),
            error=error,
            error_description=error_description,
        )

    def resolve_allowed_tools(self, scopes: frozenset[str]) -> frozenset[str]:
        """Map granted OAuth scopes to permitted MCP tool names."""
        allowed: set[str] = set()
        for scope in scopes:
            mapped = self._config.scope_tool_map.get(scope)
            if mapped:
                allowed.update(mapped)
        return frozenset(allowed)

    def is_tool_allowed(self, principal: OAuthPrincipal, tool_name: str) -> bool:
        """Check whether ``principal`` is authorized to invoke ``tool_name``."""
        return principal.allows_tool(tool_name)

    async def verify_authorization_header(
        self,
        header_value: str | None,
        *,
        now: float | None = None,
    ) -> OAuthPrincipal:
        """Parse and verify an HTTP ``Authorization: Bearer <token>`` header."""
        if not header_value or not header_value.startswith("Bearer "):
            raise OAuthVerificationError("Missing Bearer authorization header.")
        token = header_value[7:].strip()
        if not token:
            raise OAuthVerificationError("Empty Bearer token.")
        return await self.verify(token, now=now)

    async def verify(
        self,
        token: str,
        *,
        now: float | None = None,
    ) -> OAuthPrincipal:
        """Verify a Bearer JWT and return the resolved ``OAuthPrincipal``."""
        if not token or not token.strip():
            raise OAuthVerificationError("Empty Bearer token.")

        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise OAuthVerificationError(f"Malformed JWT header: {exc}") from exc

        alg = str(header.get("alg", ""))
        if alg not in _ALLOWED_ALGORITHMS:
            raise OAuthVerificationError(f"Unsupported or disallowed JWT algorithm: '{alg}'.")

        raw_kid = header.get("kid")
        kid = raw_kid if isinstance(raw_kid, str) and raw_kid else None

        try:
            jwk_entry = await self._jwks_cache.get_key(kid)
        except (httpx.HTTPError, ValueError) as exc:
            raise OAuthVerificationError(f"Failed to resolve JWKS signing key: {exc}") from exc

        if jwk_entry is None:
            raise OAuthVerificationError("No matching verification key found in JWKS.")

        key, allowed_algs = _resolve_verification_key(jwk_entry, alg)
        expected_aud = self._config.expected_audience

        decode_options: dict[str, Any] = {
            "require": ["exp", "aud", "sub"],
            "verify_signature": True,
            "verify_aud": True,
            "verify_iss": bool(self._config.issuer),
            "verify_exp": now is None,
            "verify_nbf": now is None,
        }
        decode_kwargs: dict[str, Any] = {
            "algorithms": allowed_algs,
            "audience": expected_aud,
            "options": decode_options,
        }
        if self._config.issuer is not None:
            decode_kwargs["issuer"] = self._config.issuer

        try:
            claims = jwt.decode(token, key, **decode_kwargs)
        except jwt.ExpiredSignatureError as exc:
            raise OAuthVerificationError("Access token has expired.") from exc
        except jwt.InvalidAudienceError as exc:
            raise OAuthVerificationError(
                f"Access token audience does not match resource '{expected_aud}'."
            ) from exc
        except jwt.InvalidIssuerError as exc:
            raise OAuthVerificationError("Access token issuer mismatch.") from exc
        except jwt.ImmatureSignatureError as exc:
            raise OAuthVerificationError("Access token is not yet valid (nbf).") from exc
        except jwt.PyJWTError as exc:
            raise OAuthVerificationError(f"Invalid access token: {exc}") from exc

        if now is not None:
            exp_val = claims.get("exp")
            if not isinstance(exp_val, (int, float)) or now >= float(exp_val):
                raise OAuthVerificationError("Access token has expired.")
            nbf_val = claims.get("nbf")
            if nbf_val is not None and (
                not isinstance(nbf_val, (int, float)) or now < float(nbf_val)
            ):
                raise OAuthVerificationError("Access token is not yet valid (nbf).")

        sub = claims.get("sub")
        if not isinstance(sub, str) or not sub.strip():
            raise OAuthVerificationError("Access token missing valid 'sub' claim.")

        iss_raw = claims.get("iss")
        iss_val = iss_raw if isinstance(iss_raw, str) else None
        jti_raw = claims.get("jti")
        jti_val = jti_raw if isinstance(jti_raw, str) else None

        scopes = _extract_scopes(claims)
        allowed_tools = self.resolve_allowed_tools(scopes)

        return OAuthPrincipal(
            sub=sub.strip(),
            aud=expected_aud,
            iss=iss_val,
            scopes=scopes,
            allowed_tools=allowed_tools,
            jti=jti_val,
            claims=dict(claims),
        )


def create_oauth_metadata_route(cfg: OAuthResourceServerConfig) -> Route:
    """Create the Starlette GET route for ``/.well-known/oauth-protected-resource/mcp``."""
    metadata = build_protected_resource_metadata(cfg)

    async def _endpoint(_request: Request) -> JSONResponse:
        return JSONResponse(metadata)

    return Route(
        _PROTECTED_RESOURCE_WELL_KNOWN_PATH,
        endpoint=_endpoint,
        methods=["GET"],
    )


__all__ = [
    "JWKSCache",
    "OAuth2TokenVerifier",
    "OAuthPrincipal",
    "OAuthResourceServerConfig",
    "OAuthVerificationError",
    "build_protected_resource_metadata",
    "build_www_authenticate_header",
    "create_oauth_metadata_route",
    "derive_resource_metadata_url",
    "strip_client_authorization",
]
