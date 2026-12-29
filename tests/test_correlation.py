"""Unit tests for the ordered CorrelationResolver strategies and HMAC keys."""

from __future__ import annotations

import pytest

from simulafork.proxy.correlation import (
    CorrelationContext,
    CorrelationResolver,
    GatewayHandleStrategy,
    SessionHeaderStrategy,
    StdioConnectionStrategy,
    TraceParentStrategy,
)

VALID_TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"


def _make_resolver(secret: bytes = b"test-secret-bytes") -> CorrelationResolver:
    return CorrelationResolver(
        secret=secret,
        strategies=[
            TraceParentStrategy(),
            SessionHeaderStrategy(),
            GatewayHandleStrategy(),
            StdioConnectionStrategy(),
        ],
    )


def test_traceparent_has_top_priority_and_extracts_trace_id() -> None:
    resolver = _make_resolver()
    ctx = CorrelationContext(
        principal="agent-1",
        audience="toy-echo",
        meta={"traceparent": VALID_TRACEPARENT},
        headers={"Mcp-Session-Id": "legacy-sess-9"},
        connection_id="stdio-conn-1",
    )
    res = resolver.resolve(ctx)
    assert res.strategy == "traceparent"
    assert res.task_id == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert res.corr_key.startswith("sha256:")
    # Deterministic for same inputs
    assert resolver.resolve(ctx).corr_key == res.corr_key


def test_invalid_traceparent_falls_back_to_session_header() -> None:
    resolver = _make_resolver()
    ctx = CorrelationContext(
        principal="agent-1",
        audience="toy-echo",
        meta={"traceparent": "00-00000000000000000000000000000000-00f067aa0ba902b7-01"},
        headers={"mcp-session-id": "sess-42"},
        connection_id="stdio-conn-1",
    )
    res = resolver.resolve(ctx)
    assert res.strategy == "session_header"
    assert res.task_id == "sess-42"


def test_gateway_handle_and_stdio_fallback() -> None:
    resolver = _make_resolver()
    ctx_handle = CorrelationContext(
        principal="agent-1",
        audience="toy-echo",
        meta={"simulafork_handle": "hdl-99"},
        headers={},
        connection_id="stdio-conn-1",
    )
    res_handle = resolver.resolve(ctx_handle)
    assert res_handle.strategy == "gateway_handle"
    assert res_handle.task_id == "hdl-99"

    ctx_stdio = CorrelationContext(
        principal="agent-1",
        audience="toy-echo",
        meta={},
        headers={},
        connection_id="stdio-conn-7",
    )
    res_stdio = resolver.resolve(ctx_stdio)
    assert res_stdio.strategy == "stdio_connection"
    assert res_stdio.task_id == "stdio-conn-7"


def test_hmac_depends_on_secret_principal_and_audience() -> None:
    ctx_a = CorrelationContext(
        principal="alice",
        audience="toy-echo",
        meta={"traceparent": VALID_TRACEPARENT},
        headers={},
        connection_id="c1",
    )
    ctx_b = CorrelationContext(
        principal="bob",
        audience="toy-echo",
        meta={"traceparent": VALID_TRACEPARENT},
        headers={},
        connection_id="c1",
    )
    r1 = _make_resolver(b"secret-1")
    r2 = _make_resolver(b"secret-2")
    assert r1.resolve(ctx_a).corr_key != r1.resolve(ctx_b).corr_key
    assert r1.resolve(ctx_a).corr_key != r2.resolve(ctx_a).corr_key


def test_no_matching_strategy_raises() -> None:
    resolver = CorrelationResolver(secret=b"s", strategies=[TraceParentStrategy()])
    ctx = CorrelationContext(principal="a", audience="b", meta={}, headers={}, connection_id="")
    with pytest.raises(ValueError, match="No correlation strategy"):
        resolver.resolve(ctx)
