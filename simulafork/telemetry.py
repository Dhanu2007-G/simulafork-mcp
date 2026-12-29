"""OpenTelemetry GenAI/MCP semantic-convention tracing with optional SDK integration (G6)."""

from __future__ import annotations

import contextlib
import importlib
import re
import secrets
import threading
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

SpanAttrValue = str | int | float | bool

_TRACEPARENT_RE = re.compile(r"^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")


def parse_traceparent(header: str | None) -> tuple[str, str] | None:
    """Parse W3C traceparent header and return (trace_id, parent_span_id), or None if invalid."""
    if not header:
        return None
    match = _TRACEPARENT_RE.match(header.strip().lower())
    if match is None:
        return None
    version, trace_id, parent_span_id, _flags = match.groups()
    if version == "ff":
        return None
    if trace_id == "0" * 32 or parent_span_id == "0" * 16:
        return None
    return trace_id, parent_span_id


@dataclass(frozen=True, slots=True)
class TelemetryConfig:
    """Configuration for MCP OpenTelemetry tracing."""

    enabled: bool = False
    service_name: str = "simulafork"
    endpoint: str | None = None


@dataclass
class TelemetrySpan:
    """Lightweight representation of a recorded GenAI/MCP telemetry span."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    start_time_ns: int
    end_time_ns: int | None = None
    duration_sec: float = 0.0
    attributes: dict[str, SpanAttrValue] = field(default_factory=dict)
    status: str = "OK"
    error_type: str | None = None


class InMemorySpanRecorder:
    """Thread-safe in-memory span recorder for deterministic verification and testing."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spans: list[TelemetrySpan] = []

    def record(self, span: TelemetrySpan) -> None:
        with self._lock:
            self._spans.append(span)

    def spans(self) -> list[TelemetrySpan]:
        with self._lock:
            return list(self._spans)

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()


class ActiveSpanHandle:
    """Mutable handle yielded inside MCPTelemetry.start_mcp_span()."""

    def __init__(
        self,
        span: TelemetrySpan,
        otel_span: Any | None = None,
    ) -> None:
        self._span = span
        self._otel_span = otel_span

    @property
    def span(self) -> TelemetrySpan:
        return self._span

    def set_attribute(self, key: str, value: SpanAttrValue) -> None:
        self._span.attributes[key] = value
        if self._otel_span is not None:
            self._otel_span.set_attribute(key, value)

    def set_verdict(self, verdict: str) -> None:
        self.set_attribute("simulafork.verdict", verdict)

    def mark_tool_error(self, error_type: str = "tool_error") -> None:
        self._span.status = "ERROR"
        self._span.error_type = error_type
        self.set_attribute("error.type", error_type)

    def set_result(
        self,
        *,
        is_error: bool = False,
        verdict: str | None = None,
    ) -> None:
        if verdict is not None:
            self.set_verdict(verdict)
        if is_error:
            self.mark_tool_error("tool_error")


def _try_init_otel_tracer(config: TelemetryConfig) -> tuple[Any | None, bool]:
    """Lazily initialize OpenTelemetry SDK tracer when installed and enabled."""
    if not config.enabled:
        return None, False
    try:
        otel_trace = importlib.import_module("opentelemetry.trace")
    except ImportError:
        return None, False

    sdk_active = False
    try:
        sdk_trace = importlib.import_module("opentelemetry.sdk.trace")
        sdk_resources = importlib.import_module("opentelemetry.sdk.resources")
        resource = sdk_resources.Resource.create({"service.name": config.service_name})
        provider = sdk_trace.TracerProvider(resource=resource)
        if config.endpoint:
            try:
                sdk_export = importlib.import_module("opentelemetry.sdk.trace.export")
                otlp_mod = importlib.import_module(
                    "opentelemetry.exporter.otlp.proto.http.trace_exporter"
                )
                exporter = otlp_mod.OTLPSpanExporter(endpoint=config.endpoint)
                provider.add_span_processor(sdk_export.BatchSpanProcessor(exporter))
            except ImportError:
                pass
        tracer = provider.get_tracer("simulafork.mcp")
        sdk_active = True
        return tracer, sdk_active
    except ImportError:
        # API installed without SDK: fall back to no-op/global tracer without crashing.
        return otel_trace.get_tracer("simulafork.mcp"), False


def _build_otel_parent_context(
    trace_id: str,
    parent_span_id: str | None,
) -> Any | None:
    """Construct an OpenTelemetry parent Context from W3C trace_id/parent_span_id if available."""
    if parent_span_id is None:
        return None
    try:
        otel_trace = importlib.import_module("opentelemetry.trace")
        span_context_cls = otel_trace.SpanContext
        trace_flags_cls = otel_trace.TraceFlags
        set_span_in_context = otel_trace.set_span_in_context
        non_recording_cls = otel_trace.NonRecordingSpan
    except (ImportError, AttributeError):
        return None

    parent_ctx = span_context_cls(
        trace_id=int(trace_id, 16),
        span_id=int(parent_span_id, 16),
        is_remote=True,
        trace_flags=trace_flags_cls(0x01),
    )
    return set_span_in_context(non_recording_cls(parent_ctx))


class MCPTelemetry:
    """GenAI/MCP span emitter with optional lazy OpenTelemetry SDK integration."""

    def __init__(
        self,
        config: TelemetryConfig | None = None,
        *,
        recorder: InMemorySpanRecorder | None = None,
    ) -> None:
        self._config = config if config is not None else TelemetryConfig()
        self._recorder = recorder
        self._tracer, self._otel_sdk_active = _try_init_otel_tracer(self._config)

    @property
    def config(self) -> TelemetryConfig:
        return self._config

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    @property
    def recorder(self) -> InMemorySpanRecorder | None:
        return self._recorder

    @property
    def otel_sdk_active(self) -> bool:
        return self._otel_sdk_active

    @contextlib.contextmanager
    def start_mcp_span(
        self,
        *,
        method: str,
        tool_name: str | None = None,
        mode: str = "block",
        verdict: str | None = None,
        traceparent: str | None = None,
        extra_attributes: Mapping[str, SpanAttrValue] | None = None,
    ) -> Iterator[ActiveSpanHandle]:
        """Start and record an MCP operation span following OTel GenAI/MCP semconv."""
        span_name = f"{method} {tool_name}" if tool_name else method
        parsed_parent = parse_traceparent(traceparent)
        trace_id = parsed_parent[0] if parsed_parent is not None else secrets.token_hex(16)
        parent_span_id = parsed_parent[1] if parsed_parent is not None else None
        span_id = secrets.token_hex(8)

        attrs: dict[str, SpanAttrValue] = {
            "mcp.method.name": method,
            "simulafork.mode": mode,
        }
        if tool_name:
            attrs["gen_ai.tool.name"] = tool_name
        if verdict is not None:
            attrs["simulafork.verdict"] = verdict
        if extra_attributes:
            for k, v in extra_attributes.items():
                attrs[k] = v

        start_time_ns = time.time_ns()
        start_perf_ns = time.perf_counter_ns()
        span = TelemetrySpan(
            name=span_name,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            start_time_ns=start_time_ns,
            attributes=attrs,
        )

        otel_span: Any | None = None
        if self._config.enabled and self._tracer is not None:
            parent_ctx = _build_otel_parent_context(trace_id, parent_span_id)
            start_kwargs: dict[str, Any] = {"attributes": dict(attrs)}
            if parent_ctx is not None:
                start_kwargs["context"] = parent_ctx
            otel_span = self._tracer.start_span(span_name, **start_kwargs)

        handle = ActiveSpanHandle(span=span, otel_span=otel_span)
        try:
            yield handle
        except BaseException as exc:
            if span.error_type is None:
                handle.mark_tool_error(type(exc).__name__)
            raise
        finally:
            duration_sec = max(0.0, (time.perf_counter_ns() - start_perf_ns) / 1_000_000_000.0)
            span.end_time_ns = time.time_ns()
            span.duration_sec = duration_sec
            handle.set_attribute("mcp.server.operation.duration", duration_sec)
            if otel_span is not None:
                otel_span.end()
            if self._config.enabled and self._recorder is not None:
                self._recorder.record(span)

    def record_mcp_operation(
        self,
        *,
        method: str,
        tool_name: str | None = None,
        mode: str = "block",
        verdict: str | None = None,
        is_error: bool = False,
        duration_sec: float | None = None,
        traceparent: str | None = None,
        extra_attributes: Mapping[str, SpanAttrValue] | None = None,
    ) -> TelemetrySpan:
        """Record a completed MCP operation span in one call."""
        with self.start_mcp_span(
            method=method,
            tool_name=tool_name,
            mode=mode,
            verdict=verdict,
            traceparent=traceparent,
            extra_attributes=extra_attributes,
        ) as active:
            if is_error:
                active.mark_tool_error("tool_error")
            span = active.span
        if duration_sec is not None:
            clean_dur = max(0.0, float(duration_sec))
            span.duration_sec = clean_dur
            span.attributes["mcp.server.operation.duration"] = clean_dur
        return span
