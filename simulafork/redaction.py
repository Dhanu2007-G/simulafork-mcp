"""Log secret redaction utilities and logging.Filter (Stage v3 / G1)."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

from simulafork.policy.secrets import _SECRET_PATTERNS

REDACTION_PLACEHOLDER = "[REDACTED]"

_STANDARD_LOG_ATTRS: frozenset[str] = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
)

# Order matters: broader multiline / structured secrets run before narrower token shapes
# so full bodies (e.g. PEM key blocks or URL passwords) are cleanly redacted.
_EXTRA_REDACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "pem_private_key_block",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
    ),
    ("sfk_canary_prefix", re.compile(r"SFK-CANARY-[A-Za-z0-9_-]{4,}")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")),
    ("basic_auth", re.compile(r"\bBasic\s+[A-Za-z0-9+/=]{8,}")),
    ("github_fine_grained_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("slack_app_token", re.compile(r"\bxapp-\d-[A-Z0-9]+-\d+-[a-z0-9]+\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("stripe_key", re.compile(r"\b(?:sk|pk|rk)_(?:live|test)_[0-9A-Za-z]{16,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("npm_token", re.compile(r"\bnpm_[A-Za-z0-9]{30,}\b")),
    ("pypi_token", re.compile(r"\bpypi-AgEI[A-Za-z0-9_-]{20,}\b")),
    ("sendgrid_key", re.compile(r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\b")),
    ("twilio_api_key", re.compile(r"\bSK[0-9a-fA-F]{32}\b")),
    (
        "aws_session_secret_kv",
        re.compile(r"(?i)\baws_secret_access_key\s*[:=]\s*[A-Za-z0-9/+=]{20,}"),
    ),
    (
        "generic_secret_kv",
        re.compile(
            r"(?i)\b(?:api[_-]?key|client[_-]?secret|password|passwd|"
            r"secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"]?[^\s'\",;}{]{8,}['\"]?"
        ),
    ),
)

_URL_CREDENTIALS_RE = re.compile(r"(://)([^/\s:@]*):([^/\s@]+)(@)")


def _build_default_patterns() -> tuple[re.Pattern[str], ...]:
    seen_exprs: set[str] = set()
    compiled: list[re.Pattern[str]] = []
    for _name, pattern in (*_EXTRA_REDACTION_PATTERNS, *_SECRET_PATTERNS):
        if pattern.pattern not in seen_exprs:
            seen_exprs.add(pattern.pattern)
            compiled.append(pattern)
    return tuple(compiled)


DEFAULT_REDACTION_PATTERNS: tuple[re.Pattern[str], ...] = _build_default_patterns()


def redact_text(text: str, extra_patterns: Sequence[re.Pattern[str]] = ()) -> str:
    """Replace all recognized secrets, canaries, Bearer tokens, and JWTs with [REDACTED]."""
    if not text:
        return text
    redacted = _URL_CREDENTIALS_RE.sub(rf"\1\2:{REDACTION_PLACEHOLDER}\4", text)
    for pattern in DEFAULT_REDACTION_PATTERNS:
        redacted = pattern.sub(REDACTION_PLACEHOLDER, redacted)
    for pattern in extra_patterns:
        redacted = pattern.sub(REDACTION_PLACEHOLDER, redacted)
    return redacted


def redact_value(value: Any, extra_patterns: Sequence[re.Pattern[str]] = ()) -> Any:
    """Recursively redact secrets across strings, mappings, lists, tuples, and sets."""
    if isinstance(value, str):
        return redact_text(value, extra_patterns=extra_patterns)
    if isinstance(value, Mapping):
        return {
            (
                redact_text(k, extra_patterns=extra_patterns) if isinstance(k, str) else k
            ): redact_value(v, extra_patterns=extra_patterns)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_value(item, extra_patterns=extra_patterns) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item, extra_patterns=extra_patterns) for item in value)
    if isinstance(value, set):
        return {redact_value(item, extra_patterns=extra_patterns) for item in value}
    if isinstance(value, frozenset):
        return frozenset(redact_value(item, extra_patterns=extra_patterns) for item in value)
    return value


class RedactingFilter(logging.Filter):
    """Logging filter that scrubs secrets from record.msg, record.args, and extra fields."""

    def __init__(self, extra_patterns: Sequence[re.Pattern[str]] = ()) -> None:
        super().__init__()
        self._extra_patterns: tuple[re.Pattern[str], ...] = tuple(extra_patterns)

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str) and record.args:
            try:
                rendered = record.getMessage()
            except Exception:
                record.msg = redact_text(record.msg, extra_patterns=self._extra_patterns)
                record.args = redact_value(record.args, extra_patterns=self._extra_patterns)
            else:
                record.msg = redact_text(rendered, extra_patterns=self._extra_patterns)
                record.args = None
        else:
            record.msg = redact_value(record.msg, extra_patterns=self._extra_patterns)
            if record.args:
                record.args = redact_value(record.args, extra_patterns=self._extra_patterns)

        for key in list(record.__dict__.keys()):
            if key not in _STANDARD_LOG_ATTRS and not key.startswith("_"):
                record.__dict__[key] = redact_value(
                    record.__dict__[key],
                    extra_patterns=self._extra_patterns,
                )
        return True
