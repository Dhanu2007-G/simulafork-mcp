"""Role-based access control and HMAC-signed CSRF/confirmation tokens for Admin API/UI (G4)."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

AdminRole = Literal["viewer", "reviewer", "admin"]

ROLE_RANK: dict[AdminRole, int] = {
    "viewer": 1,
    "reviewer": 2,
    "admin": 3,
}


def hash_token(token: str) -> str:
    """Return lowercase SHA-256 hex digest of a raw bearer token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _normalize_hash_key(raw_key: str) -> str:
    key = raw_key.strip().lower()
    if key.startswith("sha256:"):
        key = key[len("sha256:") :]
    return key


def has_permission(role: AdminRole, required_role: AdminRole) -> bool:
    """Return True when `role` satisfies or exceeds `required_role`."""
    return ROLE_RANK[role] >= ROLE_RANK[required_role]


@dataclass(frozen=True, slots=True)
class AuthenticatedPrincipal:
    """Verified Admin API caller with resolved RBAC role."""

    role: AdminRole
    principal_id: str


class RoleAuthenticator:
    """Authenticates Bearer tokens against legacy admin_token and SHA-256 hashed role tokens."""

    def __init__(
        self,
        *,
        admin_token: str,
        role_tokens: Mapping[str, AdminRole] | None = None,
    ) -> None:
        self._admin_token = admin_token
        self._role_tokens: dict[str, AdminRole] = {}
        if role_tokens:
            for raw_hash, role in role_tokens.items():
                normalized = _normalize_hash_key(raw_hash)
                if normalized and role in ROLE_RANK:
                    self._role_tokens[normalized] = role

    def authenticate(self, supplied_token: str) -> AuthenticatedPrincipal | None:
        """Verify supplied bearer token in constant time and return principal with role."""
        if not supplied_token:
            return None
        if self._admin_token and hmac.compare_digest(supplied_token, self._admin_token):
            return AuthenticatedPrincipal(role="admin", principal_id="admin-token")

        supplied_hash = hash_token(supplied_token)
        matched_role: AdminRole | None = None
        for expected_hash, role in self._role_tokens.items():
            if hmac.compare_digest(supplied_hash, expected_hash):
                matched_role = role
        if matched_role is not None:
            return AuthenticatedPrincipal(
                role=matched_role,
                principal_id=f"{matched_role}:{supplied_hash[:12]}",
            )
        return None


class CsrfTokenManager:
    """HMAC-SHA256 signed token generator/verifier with TTL and optional single-use consumption."""

    def __init__(self, secret: str, *, ttl_sec: int = 3600) -> None:
        if not secret:
            secret = secrets.token_hex(32)
        self._secret = secret.encode("utf-8")
        self._ttl_sec = max(1, int(ttl_sec))
        self._lock = threading.Lock()
        self._consumed: dict[str, float] = {}

    @property
    def ttl_sec(self) -> int:
        return self._ttl_sec

    def _sign(self, issued_at: int, nonce: str, scope: str) -> str:
        msg = f"{issued_at}:{nonce}:{scope}".encode()
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def issue(self, *, scope: str = "admin-ui", now: float | None = None) -> str:
        """Mint an HMAC-signed token bound to `scope`."""
        ts = int(time.time() if now is None else now)
        nonce = secrets.token_hex(16)
        sig = self._sign(ts, nonce, scope)
        return f"{ts}.{nonce}.{sig}"

    def _parse_and_verify(
        self,
        token: str,
        *,
        scope: str,
        now: float | None = None,
    ) -> tuple[int, str] | None:
        if not token or token.count(".") != 2:
            return None
        ts_str, nonce, supplied_sig = token.split(".", 2)
        if not nonce or not supplied_sig:
            return None
        try:
            issued_at = int(ts_str)
        except ValueError:
            return None
        expected_sig = self._sign(issued_at, nonce, scope)
        if not hmac.compare_digest(supplied_sig, expected_sig):
            return None
        current = time.time() if now is None else now
        if issued_at > current + 5:
            return None
        if current - issued_at > self._ttl_sec:
            return None
        return issued_at, nonce

    def verify(self, token: str, *, scope: str = "admin-ui", now: float | None = None) -> bool:
        """Return True if token signature, scope, and TTL are valid."""
        return self._parse_and_verify(token, scope=scope, now=now) is not None

    def consume(self, token: str, *, scope: str = "admin-ui", now: float | None = None) -> bool:
        """Verify token and consume its nonce so it cannot be replayed."""
        parsed = self._parse_and_verify(token, scope=scope, now=now)
        if parsed is None:
            return False
        _issued_at, nonce = parsed
        current = time.time() if now is None else now
        with self._lock:
            expired = [k for k, exp in self._consumed.items() if exp <= current]
            for k in expired:
                del self._consumed[k]
            cache_key = f"{scope}:{nonce}"
            if cache_key in self._consumed:
                return False
            self._consumed[cache_key] = current + self._ttl_sec
        return True
