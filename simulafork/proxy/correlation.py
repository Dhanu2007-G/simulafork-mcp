"""Ordered correlation strategies producing HMAC-SHA256 corr_key handles.

Implements docs/ARCHITECTURE.md §3 so forks persist across stateless MCP calls.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from simulafork.proxy.passport import PassportError, TaskPassport, verify_task_passport

_TRACEPARENT_RE = re.compile(r"^[0-9a-f]{2}-([0-9a-f]{32})-[0-9a-f]{16}-[0-9a-f]{2}$")
_ALL_ZERO_TRACE_ID = "0" * 32


@dataclass(frozen=True, slots=True)
class CorrelationContext:
    """Inputs available on an incoming MCP request for correlation."""

    principal: str
    audience: str
    meta: Mapping[str, Any]
    headers: Mapping[str, str]
    connection_id: str


@dataclass(frozen=True, slots=True)
class CorrelationResult:
    """Resolved HMAC correlation key plus the winning strategy name for logging."""

    corr_key: str
    strategy: str
    task_id: str


class CorrelationStrategy(Protocol):
    """Interface implemented by each correlation strategy."""

    @property
    def name(self) -> str: ...

    def extract_task_id(self, ctx: CorrelationContext) -> str | None: ...


def _header_get_ci(headers: Mapping[str, str], target: str) -> str | None:
    target_lower = target.lower()
    for key, val in headers.items():
        if key.lower() == target_lower:
            stripped = val.strip()
            return stripped if stripped else None
    return None


class TraceParentStrategy:
    """Extract the 128-bit W3C trace_id from params._meta['traceparent'] or headers."""

    @property
    def name(self) -> str:
        return "traceparent"

    def extract_task_id(self, ctx: CorrelationContext) -> str | None:
        raw = ctx.meta.get("traceparent")
        if not isinstance(raw, str):
            raw = _header_get_ci(ctx.headers, "traceparent")
        if not isinstance(raw, str):
            return None
        match = _TRACEPARENT_RE.match(raw.strip().lower())
        if match is None:
            return None
        trace_id = match.group(1)
        if trace_id == _ALL_ZERO_TRACE_ID:
            return None
        return trace_id


class SessionHeaderStrategy:
    """Extract legacy Mcp-Session-Id header or _meta['session_id'] when present."""

    @property
    def name(self) -> str:
        return "session_header"

    def extract_task_id(self, ctx: CorrelationContext) -> str | None:
        header_val = _header_get_ci(ctx.headers, "Mcp-Session-Id")
        if header_val:
            return header_val
        meta_val = ctx.meta.get("session_id")
        if isinstance(meta_val, str) and meta_val.strip():
            return meta_val.strip()
        return None


_SIGNED_HANDLE_PREFIX = "sfkh1."


def sign_gateway_handle(secret: bytes, task_id: str) -> str:
    """Create an HMAC-SHA256-signed gateway handle ``sfkh1.<task_id>.<sig24>``."""
    cleaned = task_id.strip()
    if not cleaned or not secret:
        raise ValueError("secret and task_id must be non-empty.")
    mac = hmac.new(secret, cleaned.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
    return f"{_SIGNED_HANDLE_PREFIX}{cleaned}.{mac}"


def verify_gateway_handle(secret: bytes, token: str) -> str | None:
    """Verify a signed gateway handle in constant time; return task_id or None."""
    if not secret or not token.startswith(_SIGNED_HANDLE_PREFIX):
        return None
    body = token[len(_SIGNED_HANDLE_PREFIX) :]
    sep = body.rfind(".")
    if sep <= 0:
        return None
    task_id = body[:sep].strip()
    supplied_sig = body[sep + 1 :].strip().lower()
    if not task_id or len(supplied_sig) != 24:
        return None
    expected_sig = hmac.new(secret, task_id.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
    if not hmac.compare_digest(supplied_sig, expected_sig):
        return None
    return task_id


class GatewayHandleStrategy:
    """Extract a gateway-issued opaque handle echoed in params._meta['simulafork_handle']."""

    def __init__(
        self,
        *,
        secret: bytes | None = None,
        require_signature: bool = False,
    ) -> None:
        self._secret = secret
        self._require_signature = require_signature

    @property
    def name(self) -> str:
        return "gateway_handle"

    def extract_task_id(self, ctx: CorrelationContext) -> str | None:
        val = ctx.meta.get("simulafork_handle")
        if not isinstance(val, str):
            return None
        cleaned = val.strip()
        if not cleaned:
            return None
        if cleaned.startswith(_SIGNED_HANDLE_PREFIX):
            if self._secret is None:
                return None
            return verify_gateway_handle(self._secret, cleaned)
        if self._require_signature:
            return None
        return cleaned


class PassportStrategy:
    """Extract and verify a signed SEMFW task passport from _meta or X-MCP-Task-Passport."""

    def __init__(
        self,
        *,
        secret: str | None = None,
        public_key_pem: str | None = None,
        expected_issuer: str | None = None,
        expected_audience: str | None = None,
        verifier: Callable[[str], TaskPassport] | None = None,
    ) -> None:
        self._secret = secret
        self._public_key_pem = public_key_pem
        self._expected_issuer = expected_issuer
        self._expected_audience = expected_audience
        self._verifier = verifier

    @property
    def name(self) -> str:
        return "passport"

    @staticmethod
    def _extract_raw_token(ctx: CorrelationContext) -> str | None:
        raw = ctx.meta.get("task_passport")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        return _header_get_ci(ctx.headers, "X-MCP-Task-Passport")

    def extract_verified_passport(self, ctx: CorrelationContext) -> TaskPassport | None:
        """Return the verified ``TaskPassport`` or ``None`` if absent, unconfigured, or invalid."""
        token = self._extract_raw_token(ctx)
        if token is None:
            return None
        if self._verifier is not None:
            try:
                return self._verifier(token)
            except (PassportError, ValueError):
                return None
        if self._secret is None and self._public_key_pem is None:
            return None
        try:
            return verify_task_passport(
                token,
                secret=self._secret,
                public_key_pem=self._public_key_pem,
                expected_issuer=self._expected_issuer,
                expected_audience=self._expected_audience,
            )
        except PassportError:
            return None

    def extract_task_id(self, ctx: CorrelationContext) -> str | None:
        passport = self.extract_verified_passport(ctx)
        return passport.jti if passport is not None else None


class StdioConnectionStrategy:
    """Fallback for STDIO transport where one process connection equals one agent task."""

    @property
    def name(self) -> str:
        return "stdio_connection"

    def extract_task_id(self, ctx: CorrelationContext) -> str | None:
        conn = ctx.connection_id.strip()
        return conn if conn else None


def build_default_strategies(
    names: Sequence[str],
    *,
    passport_secret: str | None = None,
    passport_public_key_pem: str | None = None,
    passport_issuer: str | None = None,
    passport_audience: str | None = None,
    handle_secret: bytes | None = None,
    require_signed_handle: bool = False,
) -> list[CorrelationStrategy]:
    """Instantiate ordered strategies from config names."""
    registry: dict[str, CorrelationStrategy] = {
        "passport": PassportStrategy(
            secret=passport_secret,
            public_key_pem=passport_public_key_pem,
            expected_issuer=passport_issuer,
            expected_audience=passport_audience,
        ),
        "traceparent": TraceParentStrategy(),
        "session_header": SessionHeaderStrategy(),
        "gateway_handle": GatewayHandleStrategy(
            secret=handle_secret,
            require_signature=require_signed_handle,
        ),
        "stdio_connection": StdioConnectionStrategy(),
    }
    strategies: list[CorrelationStrategy] = []
    for name in names:
        if name not in registry:
            raise ValueError(f"Unknown correlation strategy: {name}")
        strategies.append(registry[name])
    return strategies


class CorrelationResolver:
    """Resolves a stable HMAC-SHA256 corr_key using ordered strategies."""

    def __init__(self, *, secret: bytes, strategies: Sequence[CorrelationStrategy]) -> None:
        if not secret:
            raise ValueError("Correlation HMAC secret must be non-empty.")
        if not strategies:
            raise ValueError("At least one correlation strategy is required.")
        self._secret = secret
        self._strategies = list(strategies)

    def resolve(self, ctx: CorrelationContext) -> CorrelationResult:
        for strategy in self._strategies:
            task_id = strategy.extract_task_id(ctx)
            if task_id is not None:
                material = f"{ctx.principal}|{ctx.audience}|{task_id}".encode()
                digest = hmac.new(self._secret, material, hashlib.sha256).hexdigest()
                return CorrelationResult(
                    corr_key=f"sha256:{digest}",
                    strategy=strategy.name,
                    task_id=task_id,
                )
        raise ValueError("No correlation strategy produced a task_id for this request.")
