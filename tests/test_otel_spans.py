"""Tests for Stage v3 G6 OpenTelemetry GenAI/MCP span instrumentation."""

from __future__ import annotations

import pytest

from simulafork.telemetry import (
    InMemorySpanRecorder,
    MCPTelemetry,
    TelemetryConfig,
    parse_traceparent,
)


def test_parse_traceparent_valid_and_invalid() -> None:
    valid = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    parsed = parse_traceparent(valid)
    assert parsed == ("4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7")

    assert parse_traceparent(None) is None
    assert parse_traceparent("") is None
    assert parse_traceparent("not-a-traceparent") is None
    assert parse_traceparent("ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01") is None
    assert parse_traceparent("00-" + ("0" * 32) + "-00f067aa0ba902b7-01") is None
    assert parse_traceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-" + ("0" * 16) + "-01") is None


def test_mcp_span_naming_attributes_duration_and_traceparent() -> None:
    recorder = InMemorySpanRecorder()
    telemetry = MCPTelemetry(
        TelemetryConfig(enabled=True, service_name="simulafork-test"),
        recorder=recorder,
    )
    tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"

    with telemetry.start_mcp_span(
        method="tools/call",
        tool_name="read_file",
        mode="deceive",
        traceparent=tp,
    ) as active:
        active.set_result(is_error=False, verdict="suspicious")

    with telemetry.start_mcp_span(
        method="tools/list",
        mode="block",
        verdict="benign",
    ):
        pass

    spans = recorder.spans()
    assert len(spans) == 2

    s0 = spans[0]
    assert s0.name == "tools/call read_file"
    assert s0.trace_id == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert s0.parent_span_id == "00f067aa0ba902b7"
    assert len(s0.span_id) == 16
    assert s0.status == "OK"
    assert s0.attributes["mcp.method.name"] == "tools/call"
    assert s0.attributes["gen_ai.tool.name"] == "read_file"
    assert s0.attributes["simulafork.mode"] == "deceive"
    assert s0.attributes["simulafork.verdict"] == "suspicious"
    assert isinstance(s0.attributes["mcp.server.operation.duration"], float)
    assert s0.attributes["mcp.server.operation.duration"] >= 0.0
    assert s0.duration_sec >= 0.0
    assert s0.end_time_ns is not None and s0.end_time_ns >= s0.start_time_ns

    s1 = spans[1]
    assert s1.name == "tools/list"
    assert "gen_ai.tool.name" not in s1.attributes
    assert s1.parent_span_id is None
    assert s1.attributes["mcp.method.name"] == "tools/list"
    assert s1.attributes["simulafork.mode"] == "block"
    assert s1.attributes["simulafork.verdict"] == "benign"


def test_mcp_span_tool_error_and_exception_attributes() -> None:
    recorder = InMemorySpanRecorder()
    telemetry = MCPTelemetry(TelemetryConfig(enabled=True), recorder=recorder)

    span = telemetry.record_mcp_operation(
        method="tools/call",
        tool_name="send_email",
        mode="block",
        verdict="malicious",
        is_error=True,
        duration_sec=0.042,
    )
    assert span.name == "tools/call send_email"
    assert span.status == "ERROR"
    assert span.error_type == "tool_error"
    assert span.attributes["error.type"] == "tool_error"
    assert span.attributes["mcp.server.operation.duration"] == pytest.approx(0.042)

    with (
        pytest.raises(ValueError, match="boom"),
        telemetry.start_mcp_span(method="tools/call", tool_name="crash_tool", mode="block"),
    ):
        raise ValueError("boom")

    spans = recorder.spans()
    assert len(spans) == 2
    assert spans[1].status == "ERROR"
    assert spans[1].attributes["error.type"] == "ValueError"


def test_mcp_telemetry_disabled_does_not_record_spans() -> None:
    recorder = InMemorySpanRecorder()
    telemetry = MCPTelemetry(TelemetryConfig(enabled=False), recorder=recorder)
    assert telemetry.enabled is False

    with telemetry.start_mcp_span(method="tools/call", tool_name="echo", mode="block") as active:
        active.set_result(is_error=False, verdict="benign")

    assert recorder.spans() == []
