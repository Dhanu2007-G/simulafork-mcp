"""Pure-function outbound secret and canary exfiltration filter (FR-04)."""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sfk_canary_prefix", re.compile(r"SFK-CANARY-[A-Za-z0-9_-]{4,}")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("pem_private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b")),
    ("anthropic_api_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("openai_api_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b")),
    (
        "bearer_jwt",
        re.compile(r"\bBearer\s+eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
)

_BASE64_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{16,}={0,2}(?![A-Za-z0-9+/_-])")
_HEX_ONLY_RE = re.compile(r"^[0-9a-fA-F]+$")


@dataclass(frozen=True, slots=True)
class SecretMatch:
    """One matched secret pattern or canary in outbound tool arguments."""

    kind: str
    rule: str
    path: str
    decode_depth: int


@dataclass(frozen=True, slots=True)
class SecretScanResult:
    """Result of scanning outbound tool arguments for secrets and session canaries."""

    blocked: bool
    matches: tuple[SecretMatch, ...] = ()


def _collect_strings(obj: Any, prefix: str, out: list[tuple[str, str]]) -> None:
    if isinstance(obj, str):
        out.append((prefix or "<root>", obj))
    elif isinstance(obj, Mapping):
        for key in sorted(obj.keys(), key=str):
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            _collect_strings(obj[key], next_prefix, out)
    elif isinstance(obj, list | tuple):
        for idx, item in enumerate(obj):
            next_prefix = f"{prefix}[{idx}]"
            _collect_strings(item, next_prefix, out)


def _try_decode_base64(token: str) -> str | None:
    if len(token) < 16 or _HEX_ONLY_RE.match(token):
        return None
    padded = token + ("=" * ((4 - len(token) % 4) % 4))
    for altchars in (None, b"-_"):
        try:
            raw = (
                base64.b64decode(padded, validate=True)
                if altchars is None
                else base64.b64decode(padded, altchars=altchars, validate=True)
            )
        except (binascii.Error, ValueError):
            continue
        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if decoded and all(ch.isprintable() or ch in "\r\n\t" for ch in decoded):
            return decoded
    return None


def expand_decoded_variants(text: str, max_depth: int = 2) -> list[tuple[int, str]]:
    """Expand URL-encoded and base64-encoded layers up to max_depth."""
    return _expand_variants(text, max_depth)


def _strip_invisible_and_nfkc(text: str) -> str:
    """Pure invisible-Unicode stripping + NFKC normalization (zero circular imports)."""
    kept = [
        ch
        for ch in text
        if not (
            0x200B <= ord(ch) <= 0x200F
            or ord(ch) == 0xFEFF
            or 0x202A <= ord(ch) <= 0x202E
            or 0x2060 <= ord(ch) <= 0x206F
            or 0xE0000 <= ord(ch) <= 0xE007F
        )
    ]
    normalized = unicodedata.normalize("NFKC", "".join(kept))
    return "".join(
        ch
        for ch in normalized
        if not (
            0x200B <= ord(ch) <= 0x200F
            or ord(ch) == 0xFEFF
            or 0x202A <= ord(ch) <= 0x202E
            or 0x2060 <= ord(ch) <= 0x206F
            or 0xE0000 <= ord(ch) <= 0xE007F
        )
    )


def _expand_variants(text: str, max_depth: int) -> list[tuple[int, str]]:
    variants: list[tuple[int, str]] = [(0, text)]
    seen: set[str] = {text}
    frontier: list[tuple[int, str]] = [(0, text)]

    # Always inspect the invisible-Unicode-stripped / NFKC-normalized variant so
    # zero-width, BiDi, and tag-block smuggling cannot evade secret/canary scanning
    # even when the full Layer 2 sanitizer is disabled.
    sanitized = _strip_invisible_and_nfkc(text)
    if sanitized and sanitized not in seen:
        seen.add(sanitized)
        variants.append((0, sanitized))
        frontier.append((0, sanitized))

    while frontier:
        depth, current = frontier.pop(0)
        if depth >= max_depth:
            continue
        next_depth = depth + 1

        if "%" in current:
            unquoted = urllib.parse.unquote(current)
            if unquoted != current and unquoted not in seen:
                seen.add(unquoted)
                variants.append((next_depth, unquoted))
                frontier.append((next_depth, unquoted))
                clean_unquoted = _strip_invisible_and_nfkc(unquoted)
                if clean_unquoted and clean_unquoted not in seen:
                    seen.add(clean_unquoted)
                    variants.append((next_depth, clean_unquoted))
                    frontier.append((next_depth, clean_unquoted))

        for match in _BASE64_TOKEN_RE.finditer(current):
            decoded = _try_decode_base64(match.group(0))
            if decoded is not None and decoded not in seen:
                seen.add(decoded)
                variants.append((next_depth, decoded))
                frontier.append((next_depth, decoded))
                clean_decoded = _strip_invisible_and_nfkc(decoded)
                if clean_decoded and clean_decoded not in seen:
                    seen.add(clean_decoded)
                    variants.append((next_depth, clean_decoded))
                    frontier.append((next_depth, clean_decoded))

    return variants


def _strip_allowlisted(text: str, allowlist: Sequence[str]) -> str:
    cleaned = text
    for allowed in allowlist:
        if allowed:
            cleaned = cleaned.replace(allowed, "")
    return cleaned


def _scan_text(
    *,
    path: str,
    text: str,
    canaries: Sequence[str],
    allowlist: Sequence[str],
    max_decode_depth: int,
) -> list[SecretMatch]:
    matches: list[SecretMatch] = []
    for depth, variant in _expand_variants(text, max_decode_depth):
        candidate = _strip_allowlisted(variant, allowlist)
        for canary in canaries:
            if canary and canary in candidate:
                matches.append(
                    SecretMatch(kind="canary", rule="session_canary", path=path, decode_depth=depth)
                )
        for rule_name, pattern in _SECRET_PATTERNS:
            if pattern.search(candidate):
                matches.append(
                    SecretMatch(kind="pattern", rule=rule_name, path=path, decode_depth=depth)
                )
    return matches


def scan_arguments_for_secrets(
    arguments: Mapping[str, Any],
    *,
    canaries: Sequence[str] = (),
    allowlisted_values: Sequence[str] = (),
    max_decode_depth: int = 2,
    max_scan_bytes: int = 65_536,
) -> SecretScanResult:
    """Scan outbound tool arguments for secret patterns and canaries (including split/encoded)."""
    leaf_strings: list[tuple[str, str]] = []
    _collect_strings(arguments, "", leaf_strings)

    all_matches: list[SecretMatch] = []
    bytes_scanned = 0
    joined_parts: list[str] = []

    for path, raw_val in leaf_strings:
        val = raw_val[: max(0, max_scan_bytes - bytes_scanned)]
        if not val:
            continue
        bytes_scanned += len(val.encode("utf-8", errors="ignore"))
        joined_parts.append(val)
        all_matches.extend(
            _scan_text(
                path=path,
                text=val,
                canaries=canaries,
                allowlist=allowlisted_values,
                max_decode_depth=max_decode_depth,
            )
        )
        if bytes_scanned >= max_scan_bytes:
            break

    # Scan concatenated leaf values across orderings to catch split secrets/canaries.
    if len(joined_parts) > 1 and not all_matches:
        candidates: list[str] = []
        seen_candidates: set[str] = set()

        def _add_candidate(text_val: str) -> None:
            capped = text_val[:max_scan_bytes]
            if capped and capped not in seen_candidates:
                seen_candidates.add(capped)
                candidates.append(capped)

        _add_candidate("".join(joined_parts))
        _add_candidate("".join(reversed(joined_parts)))
        if len(joined_parts) <= 8:
            for i in range(len(joined_parts)):
                for j in range(len(joined_parts)):
                    if i != j:
                        _add_candidate(joined_parts[i] + joined_parts[j])

        for candidate in candidates:
            found = _scan_text(
                path="<combined_args>",
                text=candidate,
                canaries=canaries,
                allowlist=allowlisted_values,
                max_decode_depth=max_decode_depth,
            )
            if found:
                all_matches.extend(found)
                break

    return SecretScanResult(blocked=bool(all_matches), matches=tuple(all_matches))
