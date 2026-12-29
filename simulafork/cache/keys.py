"""Cryptographic namespace isolation for the hardened semantic cache.

Every cache entry is scoped to an HMAC-SHA256 namespace prefix derived from
tenant, principal, policy mode, tool pin digest, shadow mode bit, and scope.
Shadow writes (``shadow_mode_bit=1``) are placed under ``forensic:`` while
benign writes (``shadow_mode_bit=0``) are placed under ``benign:``, making
shadow-world artifacts structurally unreadable by benign lookups.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Literal

import rfc8785

CacheScope = Literal["private", "public"]


@dataclass(frozen=True, slots=True)
class CacheNamespace:
    """Isolation tuple binding every semantic cache key to its security context."""

    tenant_id: str
    principal_sub: str
    policy_mode: str
    tool_pin_digest: str
    shadow_mode_bit: int
    cache_scope: CacheScope = "private"

    def __post_init__(self) -> None:
        if isinstance(self.shadow_mode_bit, bool) or self.shadow_mode_bit not in (0, 1):
            raise ValueError(
                f"shadow_mode_bit must be integer 0 or 1, got {self.shadow_mode_bit!r}."
            )
        if self.cache_scope not in ("private", "public"):
            raise ValueError(
                f"cache_scope must be 'private' or 'public', got {self.cache_scope!r}."
            )
        if not self.tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string.")
        if not self.principal_sub.strip():
            raise ValueError("principal_sub must be a non-empty string.")
        if not self.policy_mode.strip():
            raise ValueError("policy_mode must be a non-empty string.")
        if not self.tool_pin_digest.strip():
            raise ValueError("tool_pin_digest must be a non-empty string.")


def build_namespace_prefix(secret: bytes, ns: CacheNamespace) -> str:
    """Build an HMAC-SHA256 namespace prefix with strict forensic/benign plane separation.

    - ``shadow_mode_bit == 1`` -> ``"forensic:<hmac-hex>"``
    - ``shadow_mode_bit == 0`` -> ``"benign:<hmac-hex>"``
    """
    if not secret:
        raise ValueError("Cache namespace HMAC secret must be non-empty.")

    plane = "forensic" if ns.shadow_mode_bit == 1 else "benign"
    canonical_payload = rfc8785.dumps(
        {
            "tenant_id": ns.tenant_id,
            "principal_sub": ns.principal_sub,
            "policy_mode": ns.policy_mode,
            "tool_pin_digest": ns.tool_pin_digest,
            "shadow_mode_bit": ns.shadow_mode_bit,
            "cache_scope": ns.cache_scope,
        }
    )
    digest = hmac.new(secret, canonical_payload, hashlib.sha256).hexdigest()
    return f"{plane}:{digest}"


def is_forensic_prefix(namespace_prefix: str) -> bool:
    """Return True iff the namespace prefix belongs to the forensic shadow plane."""
    return namespace_prefix.startswith("forensic:")
