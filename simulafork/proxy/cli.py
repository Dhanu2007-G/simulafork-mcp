"""CLI entrypoint for the SimulaFork STDIO MCP proxy."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence

from simulafork.config import load_config
from simulafork.logging import configure_logging
from simulafork.proxy.transport import StdioPassThroughProxy
from simulafork.store.postgres import build_store


async def _connect_stdio_streams() -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    reader_protocol = asyncio.StreamReaderProtocol(reader)
    await loop.connect_read_pipe(lambda: reader_protocol, sys.stdin.buffer)

    writer_transport, writer_protocol = await loop.connect_write_pipe(
        asyncio.streams.FlowControlMixin,
        sys.stdout.buffer,
    )
    writer = asyncio.StreamWriter(writer_transport, writer_protocol, reader, loop)
    return reader, writer


async def run_stdio_proxy(config_path: str | None = None, server_id: str | None = None) -> None:
    cfg, servers = load_config(config_path)
    logger = configure_logging(
        cfg.log_level,
        stream=sys.stderr,
        redact=cfg.enable_log_redaction,
    )
    target_id = server_id if server_id is not None else cfg.default_server_id
    if target_id not in servers:
        raise ValueError(f"Unknown upstream server id: {target_id}")
    server = servers[target_id]

    store = build_store(cfg)
    try:
        store.apply_migrations(cfg.migrations_dir)
        proxy = StdioPassThroughProxy(
            config=cfg,
            server=server,
            store=store,
            logger=logger,
        )
        reader, writer = await _connect_stdio_streams()
        try:
            await proxy.serve(reader, writer)
        finally:
            if not writer.is_closing():
                writer.close()
    finally:
        store.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SimulaFork inline MCP proxy (STDIO).")
    parser.add_argument("--config", default=None, help="Path to gateway YAML config.")
    parser.add_argument("--server", default=None, help="Upstream server ID from servers.yaml.")
    args = parser.parse_args(argv)
    asyncio.run(run_stdio_proxy(config_path=args.config, server_id=args.server))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
