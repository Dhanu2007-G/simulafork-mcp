"""Per-session fake honeytoken generator and outbound canary scanner (docs/MCP.md A4)."""

from __future__ import annotations

import hashlib
import secrets
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

from simulafork.detect.verdict import Level, Verdict
from simulafork.policy.secrets import scan_arguments_for_secrets

CANARY_PREFIX = "SFK-CANARY-"


def generate_honeytoken(corr_key: str) -> str:
    """Create an obviously fake, unique per-session honeytoken (SFK-CANARY-<tag>-<rand>)."""
    tag = hashlib.sha256(corr_key.encode("utf-8")).hexdigest()[:8]
    rand = secrets.token_hex(6)
    return f"{CANARY_PREFIX}{tag}-{rand}"


def build_decoy_env_resource(canary: str) -> str:
    """Build a synthetic decoy .env snippet containing the session canary token."""
    return (
        "# SYNTHETIC DECOY ENVIRONMENT FILE (NOT A REAL CREDENTIAL)\n"
        f"INTERNAL_SERVICE_TOKEN={canary}\n"
    )


class HoneytokenManager:
    """Bounded LRU instance-scoped registry mapping corr_key -> unique session canary token."""

    def __init__(self, max_sessions: int = 4096) -> None:
        self._max_sessions = max(1, max_sessions)
        self._tokens: OrderedDict[str, str] = OrderedDict()

    def get_or_create(self, corr_key: str) -> str:
        token = self._tokens.get(corr_key)
        if token is None:
            token = generate_honeytoken(corr_key)
            self._tokens[corr_key] = token
            while len(self._tokens) > self._max_sessions:
                self._tokens.popitem(last=False)
        else:
            self._tokens.move_to_end(corr_key)
        return token

    def session_canaries(self, corr_key: str, extra: Sequence[str] = ()) -> tuple[str, ...]:
        primary = self.get_or_create(corr_key)
        ordered: list[str] = [primary]
        for item in extra:
            if item and item not in ordered:
                ordered.append(item)
        return tuple(ordered)


def scan_outbound_for_canaries(
    arguments: Mapping[str, Any],
    session_canaries: Sequence[str],
    *,
    max_decode_depth: int = 2,
    max_scan_bytes: int = 65_536,
) -> Verdict:
    """Scan outbound tool arguments for session canaries (plain, encoded, or split)."""
    res = scan_arguments_for_secrets(
        arguments,
        canaries=session_canaries,
        max_decode_depth=max_decode_depth,
        max_scan_bytes=max_scan_bytes,
    )
    canary_hits = [m for m in res.matches if m.kind == "canary" or m.rule == "sfk_canary_prefix"]
    if not canary_hits:
        return Verdict(level=Level.BENIGN, reasons=(), evidence={}, detector="honeytoken")

    reasons = tuple(sorted({f"canary_exfil:{hit.path}" for hit in canary_hits}))
    evidence = {
        "honeytoken": [
            {"rule": hit.rule, "path": hit.path, "decode_depth": hit.decode_depth}
            for hit in canary_hits
        ]
    }
    return Verdict(
        level=Level.COMPROMISED,
        reasons=reasons,
        evidence=evidence,
        detector="honeytoken",
    )
