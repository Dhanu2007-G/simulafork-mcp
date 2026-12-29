"""Structured JSON logger that writes exclusively to stderr (never stdout)."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any, TextIO

from simulafork.redaction import RedactingFilter, redact_text, redact_value

_STANDARD_LOG_ATTRS = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys())


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line UTF-8 JSON objects."""

    def __init__(self, *, redact: bool = False) -> None:
        super().__init__()
        self._redact = redact

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        if self._redact:
            message = redact_text(message)
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_LOG_ATTRS and not key.startswith("_"):
                payload[key] = redact_value(value) if self._redact else value
        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            payload["exc_info"] = redact_text(exc_text) if self._redact else exc_text
        return json.dumps(payload, separators=(",", ":"), default=str)


def configure_logging(
    level: str = "INFO",
    stream: TextIO | None = None,
    *,
    redact: bool = False,
) -> logging.Logger:
    """Configure and return the SimulaFork logger writing strictly to stderr."""
    target_stream = sys.stderr if stream is None else stream
    logger = logging.getLogger("simulafork")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    handler = logging.StreamHandler(target_stream)
    handler.setFormatter(JsonFormatter(redact=redact))
    if redact:
        handler.addFilter(RedactingFilter())
    logger.handlers.clear()
    logger.addHandler(handler)
    return logger
