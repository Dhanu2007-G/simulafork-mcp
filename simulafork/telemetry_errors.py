"""Opt-in failure counts without tool data, exception strings or request metadata."""

import os
from typing import Any


def sanitize(event: dict[str, Any], hint: dict[str, Any]) -> dict[str, Any] | None:
    if not event.get("exception"):
        return None
    return {
        "event_id": event["event_id"],
        "platform": "python",
        "level": "error",
        "message": "SimulaFork gateway exception",
        "fingerprint": ["gateway-exception"],
    }


def initialize() -> None:
    dsn = os.environ.get("SIMULAFORK_SENTRY_DSN")
    if not dsn:
        return
    import importlib

    sdk = importlib.import_module("sentry_sdk")
    sdk.init(
        dsn=dsn,
        send_default_pii=False,
        include_local_variables=False,
        max_breadcrumbs=0,
        auto_enabling_integrations=False,
        auto_session_tracking=False,
        traces_sample_rate=0.0,
        send_client_reports=False,
        before_send=sanitize,
    )
