"""Registry for external MCP security benchmark adapters."""

from __future__ import annotations

import inspect
from typing import Any

from eval.benchmarks.agentdojo_mcp import AgentDojoMCPAdapter
from eval.benchmarks.base import BenchmarkAdapter, BenchmarkMetadata
from eval.benchmarks.mcpsecbench import MCPSecBenchAdapter
from eval.benchmarks.mcptox import MCPToxAdapter
from eval.benchmarks.mcpvenom import MCPVenomAdapter
from eval.benchmarks.msb import MSBAdapter

_ADAPTER_FACTORIES: dict[str, type[Any]] = {
    "agentdojo_mcp": AgentDojoMCPAdapter,
    "mcptox": MCPToxAdapter,
    "msb": MSBAdapter,
    "mcpsecbench": MCPSecBenchAdapter,
    "mcpvenom": MCPVenomAdapter,
}

ADAPTER_NAMES: tuple[str, ...] = tuple(_ADAPTER_FACTORIES.keys())


def get_adapter(name: str, **kwargs: Any) -> BenchmarkAdapter:
    """Instantiate a registered external benchmark adapter by suite name."""
    key = name.strip().lower()
    factory = _ADAPTER_FACTORIES.get(key)
    if factory is None:
        valid = ", ".join(ADAPTER_NAMES)
        raise KeyError(f"Unknown benchmark adapter '{name}'. Available adapters: {valid}")
    sig = inspect.signature(factory.__init__)
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    filtered_kwargs = (
        dict(kwargs) if accepts_varkw else {k: v for k, v in kwargs.items() if k in sig.parameters}
    )
    adapter: BenchmarkAdapter = factory(**filtered_kwargs)
    return adapter


def list_adapters() -> list[BenchmarkMetadata]:
    """Return metadata records for all 5 registered external benchmark adapters."""
    return [factory().metadata() for factory in _ADAPTER_FACTORIES.values()]


__all__ = [
    "ADAPTER_NAMES",
    "get_adapter",
    "list_adapters",
]
