"""Synthetic toy-echo MCP server for proxy smoke and latency tests (docs/MCP.md A1)."""

from __future__ import annotations

from mcp.server import MCPServer

server = MCPServer("toy-echo")


@server.tool()
def echo(text: str) -> str:
    """Echo back the provided synthetic text unchanged."""
    return text


@server.tool()
def add(a: int, b: int) -> int:
    """Add two integers and return their sum."""
    return a + b


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
