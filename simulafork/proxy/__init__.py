"""MCP transport adapters, pipeline, and correlation resolver."""

from simulafork.proxy.correlation import (
    CorrelationContext,
    CorrelationResolver,
    CorrelationResult,
    CorrelationStrategy,
    GatewayHandleStrategy,
    SessionHeaderStrategy,
    StdioConnectionStrategy,
    TraceParentStrategy,
)
from simulafork.proxy.http_transport import StreamableHttpProxy, build_http_mcp_app
from simulafork.proxy.pipeline import GatewayPipeline, UpstreamClient
from simulafork.proxy.transport import StdioPassThroughProxy
from simulafork.proxy.upstream_pool import UpstreamPool

__all__ = [
    "CorrelationContext",
    "CorrelationResolver",
    "CorrelationResult",
    "CorrelationStrategy",
    "GatewayHandleStrategy",
    "GatewayPipeline",
    "SessionHeaderStrategy",
    "StdioConnectionStrategy",
    "StdioPassThroughProxy",
    "StreamableHttpProxy",
    "TraceParentStrategy",
    "UpstreamClient",
    "UpstreamPool",
    "build_http_mcp_app",
]
