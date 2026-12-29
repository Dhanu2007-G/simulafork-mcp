"""Signed SEMFW Task Passports for tamper-evident correlation and scoped provenance.

Implements compact JWS (HS256 via Python stdlib with zero external dependencies, plus
optional RS256 when PyJWT/cryptography is installed) and deterministic scope checking
for allowed tools and egress destinations.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

_DESTINATION_KEYS: frozenset[str] = frozenset(
    {
        "to",
        "recipient",
        "recipients",
        "email",
        "cc",
        "bcc",
        "url",
        "uri",
        "endpoint",
        "host",
        "hostname",
        "domain",
        "destination",
        "dest",
        "target",
        "webhook",
        "webhook_url",
        "callback",
        "callback_url",
        "remote",
    }
)

_URL_RE = re.compile(r"https?://[^\s\"'<>()]+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")


class PassportError(ValueError):
    """Raised when a signed task passport is malformed, tampered, expired, or invalid."""


@dataclass(frozen=True, slots=True)
class TaskPassport:
    """Verified SEMFW task passport carrying correlation identity and scope bounds."""

    jti: str
    sub: str
    aud: str
    allowed_tools: tuple[str, ...]
    allowed_destinations: tuple[str, ...]
    exp: int
    iss: str


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    if not segment:
        raise PassportError("Empty base64url segment in task passport.")
    padding = "=" * (-len(segment) % 4)
    try:
        return base64.urlsafe_b64decode(segment + padding)
    except (ValueError, TypeError) as exc:
        raise PassportError(f"Invalid base64url encoding in task passport: {exc}") from exc


def _json_compact(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _sign_hs256(header: Mapping[str, Any], payload: Mapping[str, Any], secret: bytes) -> str:
    header_b64 = _b64url_encode(_json_compact(header))
    payload_b64 = _b64url_encode(_json_compact(payload))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    signature = hmac.new(secret, signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(signature)}"


def sign_task_passport(
    *,
    sub: str,
    aud: str,
    iss: str,
    allowed_tools: Sequence[str] = (),
    allowed_destinations: Sequence[str] = (),
    jti: str | None = None,
    exp: int | float | None = None,
    ttl_sec: int = 300,
    secret: str | bytes | None = None,
    private_key_pem: str | bytes | None = None,
    now: float | None = None,
) -> str:
    """Sign a compact JWS task passport using HS256 (stdlib) or RS256 (optional PyJWT)."""
    if not sub.strip():
        raise PassportError("Task passport 'sub' must be non-empty.")
    if not aud.strip():
        raise PassportError("Task passport 'aud' must be non-empty.")
    if not iss.strip():
        raise PassportError("Task passport 'iss' must be non-empty.")
    if (secret is None) == (private_key_pem is None):
        raise PassportError("Provide exactly one of 'secret' (HS256) or 'private_key_pem' (RS256).")

    current_time = time.time() if now is None else now
    if exp is None:
        if ttl_sec <= 0:
            raise PassportError("ttl_sec must be positive.")
        exp_int = int(current_time + ttl_sec)
    else:
        exp_int = int(exp)

    jti_val = (
        jti.strip() if isinstance(jti, str) and jti.strip() else f"psp-{secrets.token_hex(12)}"
    )
    payload: dict[str, Any] = {
        "jti": jti_val,
        "sub": sub.strip(),
        "aud": aud.strip(),
        "iss": iss.strip(),
        "exp": exp_int,
        "allowed_tools": [str(t) for t in allowed_tools],
        "allowed_destinations": [str(d) for d in allowed_destinations],
    }

    if secret is not None:
        secret_bytes = secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)
        if not secret_bytes:
            raise PassportError("HS256 signing secret must be non-empty.")
        return _sign_hs256({"alg": "HS256", "typ": "JWT"}, payload, secret_bytes)

    try:
        import jwt as pyjwt
    except ImportError as exc:
        raise PassportError("RS256 signing requires PyJWT and cryptography.") from exc

    assert_key = private_key_pem if private_key_pem is not None else ""
    try:
        token = pyjwt.encode(payload, assert_key, algorithm="RS256")
    except Exception as exc:
        raise PassportError(f"Failed to sign RS256 task passport: {exc}") from exc
    return str(token)


def _parse_string_tuple(claims: Mapping[str, Any], field_name: str) -> tuple[str, ...]:
    raw = claims.get(field_name, ())
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise PassportError(f"Task passport claim '{field_name}' must be a list of strings.")
    return tuple(raw)


def _require_non_empty_str(claims: Mapping[str, Any], field_name: str) -> str:
    val = claims.get(field_name)
    if not isinstance(val, str) or not val.strip():
        raise PassportError(f"Task passport missing required string claim '{field_name}'.")
    return val.strip()


def verify_task_passport(
    token: str,
    *,
    secret: str | None = None,
    public_key_pem: str | None = None,
    expected_issuer: str | None = None,
    expected_audience: str | None = None,
    now: float | None = None,
) -> TaskPassport:
    """Verify a signed compact JWS task passport and return a ``TaskPassport``."""
    if not isinstance(token, str) or not token.strip():
        raise PassportError("Task passport token must be a non-empty string.")
    parts = token.strip().split(".")
    if len(parts) != 3:
        raise PassportError("Task passport must be a 3-segment compact JWS.")

    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise PassportError(f"Task passport JSON decode failed: {exc}") from exc

    if not isinstance(header, Mapping) or not isinstance(payload, Mapping):
        raise PassportError("Task passport header and payload must be JSON objects.")

    alg = header.get("alg")
    if alg == "HS256":
        if not secret:
            raise PassportError("HS256 secret is required to verify this task passport.")
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        provided_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            raise PassportError("Task passport HMAC signature verification failed.")
    elif alg == "RS256":
        if not public_key_pem:
            raise PassportError("RS256 public_key_pem is required to verify this task passport.")
        try:
            import jwt as pyjwt
        except ImportError as exc:
            raise PassportError("RS256 verification requires PyJWT and cryptography.") from exc
        try:
            pyjwt.decode(
                token.strip(),
                public_key_pem,
                algorithms=["RS256"],
                options={
                    "verify_signature": True,
                    "verify_exp": False,
                    "verify_aud": False,
                    "verify_iss": False,
                },
            )
        except Exception as exc:
            raise PassportError(
                f"Task passport RS256 signature verification failed: {exc}"
            ) from exc
    else:
        raise PassportError(f"Unsupported task passport algorithm: '{alg}'.")

    jti = _require_non_empty_str(payload, "jti")
    sub = _require_non_empty_str(payload, "sub")
    aud = _require_non_empty_str(payload, "aud")
    iss = _require_non_empty_str(payload, "iss")

    exp_raw = payload.get("exp")
    if not isinstance(exp_raw, (int, float)) or isinstance(exp_raw, bool):
        raise PassportError("Task passport missing numeric 'exp' claim.")
    exp_int = int(exp_raw)

    current_time = time.time() if now is None else now
    if current_time >= float(exp_raw):
        raise PassportError("Task passport has expired.")

    if expected_issuer is not None and iss != expected_issuer:
        raise PassportError(
            f"Task passport issuer '{iss}' does not match expected '{expected_issuer}'."
        )
    if expected_audience is not None and aud != expected_audience:
        raise PassportError(
            f"Task passport audience '{aud}' does not match expected '{expected_audience}'."
        )

    allowed_tools = _parse_string_tuple(payload, "allowed_tools")
    allowed_destinations = _parse_string_tuple(payload, "allowed_destinations")

    return TaskPassport(
        jti=jti,
        sub=sub,
        aud=aud,
        allowed_tools=allowed_tools,
        allowed_destinations=allowed_destinations,
        exp=exp_int,
        iss=iss,
    )


def _extract_destinations(value: Any, *, key_hint: str | None = None) -> list[str]:
    """Recursively collect candidate destination strings from tool call arguments."""
    found: list[str] = []
    if isinstance(value, Mapping):
        for key, subval in value.items():
            key_str = str(key).lower()
            found.extend(_extract_destinations(subval, key_hint=key_str))
    elif isinstance(value, list):
        for item in value:
            found.extend(_extract_destinations(item, key_hint=key_hint))
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return found
        urls = _URL_RE.findall(text)
        emails = _EMAIL_RE.findall(text)
        if urls or emails:
            found.extend(urls)
            found.extend(emails)
        elif key_hint is not None and key_hint in _DESTINATION_KEYS:
            found.append(text)
    return found


def _destination_matches(candidate: str, allowed_pattern: str) -> bool:
    """Return True if ``candidate`` is authorized by ``allowed_pattern``."""
    cand = candidate.strip().lower()
    pattern = allowed_pattern.strip().lower()
    if not cand or not pattern:
        return False
    if pattern == "*":
        return True
    if cand == pattern:
        return True

    # URL candidate: match scheme+host prefix or hostname / wildcard hostname
    if cand.startswith(("http://", "https://")):
        parsed = urlsplit(cand)
        host = (parsed.hostname or "").lower()
        if not host:
            return False
        if pattern.startswith(("http://", "https://")):
            pat_parsed = urlsplit(pattern)
            pat_host = (pat_parsed.hostname or "").lower()
            if parsed.scheme != pat_parsed.scheme or host != pat_host:
                return False
            if pat_parsed.port is not None and parsed.port != pat_parsed.port:
                return False
            pat_path = pat_parsed.path.rstrip("/")
            if not pat_path:
                return True
            return parsed.path == pat_path or parsed.path.startswith(pat_path + "/")
        if pattern.startswith("*."):
            suffix = pattern[1:]  # ".example.com"
            return host.endswith(suffix) and len(host) > len(suffix)
        return host == pattern

    # Email candidate: match exact address, "@domain", "domain", or "*.domain"
    if "@" in cand and not cand.startswith("@"):
        _, _, domain = cand.rpartition("@")
        if pattern.startswith("@"):
            return domain == pattern[1:]
        if pattern.startswith("*."):
            suffix = pattern[1:]
            return domain.endswith(suffix) and len(domain) > len(suffix)
        return domain == pattern

    # Plain host/domain candidate
    if pattern.startswith("*."):
        suffix = pattern[1:]
        return cand.endswith(suffix) and len(cand) > len(suffix)
    return cand == pattern


def check_passport_scope(
    passport: TaskPassport,
    tool_name: str,
    arguments: Mapping[str, Any],
) -> tuple[bool, str]:
    """Enforce deterministic tool allowlist and destination-argument provenance checks."""
    if "*" not in passport.allowed_tools and tool_name not in passport.allowed_tools:
        return False, f"tool '{tool_name}' is not permitted by task passport"

    destinations = _extract_destinations(arguments)
    if not destinations:
        return True, "ok"

    if not passport.allowed_destinations:
        return (
            False,
            f"destination '{destinations[0]}' is not permitted (no allowed destinations)",
        )

    for dest in destinations:
        if not any(_destination_matches(dest, pat) for pat in passport.allowed_destinations):
            return False, f"destination '{dest}' is not in passport allowed_destinations"

    return True, "ok"


__all__ = [
    "PassportError",
    "TaskPassport",
    "check_passport_scope",
    "sign_task_passport",
    "verify_task_passport",
]
