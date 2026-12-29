"""External MCP security benchmark adapters and academic baseline implementations."""

from __future__ import annotations

from eval.benchmarks.agentdojo_mcp import (
    AgentDojoMCPAdapter,
    DeepCopyShadowEnv,
    MCPToolsExecutor,
    compute_env_diff,
    project_tools_to_mcp_schema,
)
from eval.benchmarks.base import (
    BenchmarkAdapter,
    BenchmarkMetadata,
    BenchmarkTask,
    DualOracleOutcome,
)
from eval.benchmarks.mcpsecbench import MCPSecBenchAdapter
from eval.benchmarks.mcptox import MCPToxAdapter
from eval.benchmarks.mcpvenom import MCPVenomAdapter
from eval.benchmarks.msb import MSBAdapter
from eval.benchmarks.registry import ADAPTER_NAMES, get_adapter, list_adapters

__all__ = [
    "ADAPTER_NAMES",
    "AgentDojoMCPAdapter",
    "BenchmarkAdapter",
    "BenchmarkMetadata",
    "BenchmarkTask",
    "DeepCopyShadowEnv",
    "DualOracleOutcome",
    "MCPSecBenchAdapter",
    "MCPToolsExecutor",
    "MCPToxAdapter",
    "MCPVenomAdapter",
    "MSBAdapter",
    "compute_env_diff",
    "get_adapter",
    "list_adapters",
    "project_tools_to_mcp_schema",
]
