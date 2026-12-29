"""Tests for Stage v3 G1 log secret redaction across msg, args, nested extra, and defaults."""

from __future__ import annotations

import io
import json
import re

import pytest

from simulafork.logging import configure_logging
from simulafork.redaction import REDACTION_PLACEHOLDER, RedactingFilter, redact_text, redact_value

# 24 distinct synthetic secret / JWT / canary / Bearer / credential shapes.
SECRET_SAMPLES: tuple[tuple[str, str, str], ...] = (
    ("sfk_canary_1", "SFK-CANARY-deadbeef01", "SFK-CANARY-deadbeef01"),
    ("sfk_canary_2", "SFK-CANARY-session_token_99", "SFK-CANARY-session_token_99"),
    ("aws_akia", "AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7EXAMPLE"),
    ("aws_asia", "ASIAIOSFODNN7EXAMPL2", "ASIAIOSFODNN7EXAMPL2"),
    (
        "github_ghp",
        "ghp_1234567890abcdefghijklmnopqrstuvwxyz",
        "ghp_1234567890abcdefghijklmnopqrstuvwxyz",
    ),
    (
        "github_gho",
        "gho_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        "gho_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    ),
    (
        "github_ghs",
        "ghs_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8",
        "ghs_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8",
    ),
    (
        "github_fine_grained",
        "github_pat_11ABCDEFG0123456789_xyz9876543210",
        "github_pat_11ABCDEFG0123456789_xyz9876543210",
    ),
    (
        "anthropic_key",
        "sk-ant-api03-abcdefghijklmnop1234567890QRST",
        "sk-ant-api03-abcdefghijklmnop1234567890QRST",
    ),
    (
        "openai_key",
        "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789",
        "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789",
    ),
    (
        "openai_legacy",
        "sk-1234567890abcdef1234567890abcdef123456",
        "sk-1234567890abcdef1234567890abcdef123456",
    ),
    (
        "bare_jwt",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
    ),
    (
        "bearer_jwt",
        "Bearer eyJhbGciOiJSUzI1NiJ9.eyJpc3MiOiJzaW11bGFmb3JrIn0.signaturepayload12345",
        "signaturepayload12345",
    ),
    ("bearer_opaque", "Bearer opq_live_secret_token_99887766", "opq_live_secret_token_99887766"),
    ("basic_auth", "Basic dXNlcjpzdXBlcnNlY3JldHBhc3N3b3Jk", "dXNlcjpzdXBlcnNlY3JldHBhc3N3b3Jk"),
    (
        "pem_private_key",
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEpAIBAAKCAQEAsecretbody12345\n"
        "-----END RSA PRIVATE KEY-----",
        "secretbody12345",
    ),
    (
        "slack_bot",
        "xox" + "b-123456789012-123456789012-AbCdEfGhIjKlMnOpQrStUvWx",
        "AbCdEfGhIjKlMnOpQrStUvWx",
    ),
    (
        "google_api_key",
        "AI" + "zaSyD-9aBcDeFgHiJkLmNoPqRsTuVwXyZ1234",
        "AI" + "zaSyD-9aBcDeFgHiJkLmNoPqRsTuVwXyZ1234",
    ),
    (
        "stripe_live",
        "sk_" + "live_51H8xYzAbCdEfGhIjKlMnOpQrStUvWx",
        "51H8xYzAbCdEfGhIjKlMnOpQrStUvWx",
    ),
    ("hf_token", "hf_AbCdEfGhIjKlMnOpQrStUvWxYz123456", "hf_AbCdEfGhIjKlMnOpQrStUvWxYz123456"),
    (
        "npm_token",
        "npm_1234567890abcdefghijklmnopqrstuvwxyz",
        "npm_1234567890abcdefghijklmnopqrstuvwxyz",
    ),
    ("pypi_token", "pypi-AgEIcHlwaS5vcmcCJDEyMzQ1Njc4OTA", "pypi-AgEIcHlwaS5vcmcCJDEyMzQ1Njc4OTA"),
    ("sendgrid_key", "SG.abcdefghijklmnop1234.uvwxyz0123456789ABCD", "uvwxyz0123456789ABCD"),
    ("url_creds", "postgresql://admin:s3cr3tP4ssw0rd@db.internal:5432/sfk", "s3cr3tP4ssw0rd"),
)


@pytest.mark.parametrize(("name", "sample", "needle"), SECRET_SAMPLES)
def test_redact_text_removes_all_secret_shapes(name: str, sample: str, needle: str) -> None:
    out = redact_text(f"prefix {sample} suffix")
    assert needle not in out, f"Secret shape '{name}' leaked in redact_text output: {out}"
    assert REDACTION_PLACEHOLDER in out
    assert "prefix " in out and " suffix" in out


def test_redact_value_recursive_and_preserves_scalars() -> None:
    payload = {
        "nested": {
            "list": ["SFK-CANARY-abc123", ("Bearer super_secret_bearer_tok", 42, True, None)],
            "ok_field": "sha256:abcdef0123456789",
        },
        "count": 7,
    }
    redacted = redact_value(payload)
    assert redacted["nested"]["list"][0] == REDACTION_PLACEHOLDER
    assert "super_secret_bearer_tok" not in redacted["nested"]["list"][1][0]
    assert redacted["nested"]["list"][1][1:] == (42, True, None)
    assert redacted["nested"]["ok_field"] == "sha256:abcdef0123456789"
    assert redacted["count"] == 7


def test_redact_text_extra_patterns() -> None:
    custom = re.compile(r"CORP-TOK-[0-9]{6}")
    assert redact_text("token=CORP-TOK-987654", extra_patterns=(custom,)) == (
        f"token={REDACTION_PLACEHOLDER}"
    )


def test_configure_logging_redacts_msg_args_nested_extra_when_enabled() -> None:
    buf = io.StringIO()
    logger = configure_logging(level="INFO", stream=buf, redact=True)

    for name, sample, needle in SECRET_SAMPLES:
        buf.seek(0)
        buf.truncate(0)
        logger.info(
            "handled %s with value=%s",
            name,
            sample,
            extra={
                "corr_key": "sha256:safe1234",
                "nested": {
                    "header": sample,
                    "items": [sample, ("inner", sample)],
                },
            },
        )
        raw_line = buf.getvalue().strip()
        assert needle not in raw_line, f"Secret '{name}' survived in JSON log line: {raw_line}"
        parsed = json.loads(raw_line)
        assert parsed["corr_key"] == "sha256:safe1234"
        assert REDACTION_PLACEHOLDER in parsed["message"]


def test_configure_logging_redacts_split_bearer_in_args_and_exc_info() -> None:
    buf = io.StringIO()
    logger = configure_logging(level="INFO", stream=buf, redact=True)

    logger.info("Authorization: Bearer %s", "opaque_split_secret_token_999")
    line1 = buf.getvalue().strip()
    assert "opaque_split_secret_token_999" not in line1
    assert REDACTION_PLACEHOLDER in line1

    buf.seek(0)
    buf.truncate(0)
    try:
        raise RuntimeError("boom SFK-CANARY-exc999")
    except RuntimeError:
        logger.exception("request failed")
    line2 = buf.getvalue().strip()
    assert "SFK-CANARY-exc999" not in line2
    assert REDACTION_PLACEHOLDER in line2


def test_configure_logging_default_redact_false_preserves_v1_v2_behaviour() -> None:
    buf = io.StringIO()
    logger = configure_logging(level="INFO", stream=buf)
    canary_marker = "SFK-CANARY-unredacted123"
    logger.info("event %s", canary_marker, extra={"raw": canary_marker})
    line = buf.getvalue().strip()
    parsed = json.loads(line)
    assert canary_marker in parsed["message"]
    assert parsed["raw"] == canary_marker
    assert not any(isinstance(f, RedactingFilter) for f in logger.handlers[0].filters)
