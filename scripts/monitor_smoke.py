"""Opt-in synthetic delivery test. Verify the resulting event ID in Sentry."""

import os

import sentry_sdk

from simulafork.telemetry_errors import initialize

if __name__ == "__main__":
    if not os.environ.get("SIMULAFORK_SENTRY_DSN"):
        raise SystemExit("Set SIMULAFORK_SENTRY_DSN privately")
    initialize()
    event_id = sentry_sdk.capture_exception(RuntimeError("synthetic readiness check"))
    sentry_sdk.flush(timeout=10)
    if not event_id:
        raise SystemExit("Event dropped locally")
    print(event_id)
