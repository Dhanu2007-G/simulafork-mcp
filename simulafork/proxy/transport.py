"""STDIO MCP proxy transport adapter delegating security logic to GatewayPipeline."""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from typing import Any

from mcp.types import (
    JSONRPCError,
    JSONRPCMessage,
    JSONRPCNotification,
    JSONRPCRequest,
    JSONRPCResponse,
    RequestId,
    jsonrpc_message_adapter,
)
from pydantic import ValidationError

from simulafork.config import (
    GatewayConfig,
    UpstreamServerConfig,
    build_child_env,
    resolve_child_command,
)
from simulafork.modes.base import DeceiveHandler
from simulafork.modes.controller import RuntimeModeState
from simulafork.modes.deceive import DeceiveMode
from simulafork.observability import MetricsRegistry
from simulafork.proxy.correlation import CorrelationContext
from simulafork.proxy.pipeline import (
    GATEWAY_OVERLOADED_CODE,
    INTERNAL_FAILCLOSED_CODE,
    PARSE_ERROR_CODE,
    UPSTREAM_UNAVAILABLE_CODE,
    GatewayPipeline,
    extract_meta,
    make_jsonrpc_error,
)
from simulafork.store.base import EventRecord, StoreProtocol

__all__ = [
    "GATEWAY_OVERLOADED_CODE",
    "INTERNAL_FAILCLOSED_CODE",
    "PARSE_ERROR_CODE",
    "StdioPassThroughProxy",
    "UPSTREAM_UNAVAILABLE_CODE",
    "make_jsonrpc_error",
    "read_bounded_line",
    "serialize_wire_message",
]


@dataclass(frozen=True, slots=True)
class _FrameReadResult:
    raw: bytes | None
    oversized: bool = False


async def read_bounded_line(
    reader: asyncio.StreamReader,
    max_bytes: int,
    chunk_size: int = 4096,
) -> _FrameReadResult:
    """Read one newline-delimited frame without buffering unbounded bytes in RAM."""
    buf = bytearray()
    oversized = False
    while True:
        try:
            part = await reader.readuntil(b"\n")
            if oversized:
                return _FrameReadResult(raw=None, oversized=True)
            buf.extend(part)
            if len(buf) > max_bytes:
                return _FrameReadResult(raw=None, oversized=True)
            return _FrameReadResult(raw=bytes(buf).rstrip(b"\r\n"), oversized=False)
        except asyncio.IncompleteReadError as exc:
            if oversized:
                return _FrameReadResult(raw=None, oversized=True)
            if not exc.partial:
                return _FrameReadResult(raw=None, oversized=False)
            buf.extend(exc.partial)
            if len(buf) > max_bytes:
                return _FrameReadResult(raw=None, oversized=True)
            return _FrameReadResult(raw=bytes(buf).rstrip(b"\r\n"), oversized=False)
        except asyncio.LimitOverrunError as exc:
            # Drain consumed bytes up to internal buffer limit and mark oversized if exceeded.
            chunk = await reader.readexactly(min(exc.consumed, chunk_size))
            if not oversized:
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    oversized = True
                    buf.clear()


def serialize_wire_message(message: JSONRPCMessage) -> bytes:
    """Serialize an MCP JSON-RPC model using camelCase aliases as single-line UTF-8 JSON."""
    # mcp 2.3.0 models use snake_case attributes internally; by_alias=True is mandatory for wire.
    wire = message.model_dump_json(by_alias=True, exclude_none=True)
    if "\n" in wire or "\r" in wire:
        raise ValueError("Serialized JSON-RPC frame contains forbidden embedded newline.")
    return (wire + "\n").encode("utf-8")


class StdioPassThroughProxy:
    """STDIO MCP transport adapter handling framing, child lifecycle, and ID correlation."""

    def __init__(
        self,
        *,
        config: GatewayConfig,
        server: UpstreamServerConfig,
        store: StoreProtocol,
        logger: logging.Logger,
        principal: str = "local-stdio",
        mode_state: RuntimeModeState | None = None,
        deceive_mode: DeceiveHandler | None = None,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self._config = config
        self._server = server
        self._store = store
        self._logger = logger
        self._principal = principal
        self._connection_id = f"stdio-{uuid.uuid4().hex[:12]}"
        self._pending: dict[RequestId, asyncio.Future[JSONRPCResponse | JSONRPCError]] = {}
        self._client_write_lock = asyncio.Lock()
        self._upstream_write_lock = asyncio.Lock()
        self._upstream_proc: asyncio.subprocess.Process | None = None
        resolved_deceive: DeceiveHandler = (
            deceive_mode
            if deceive_mode is not None
            else DeceiveMode.from_config(config=config, store=store, logger=logger)
        )
        self._pipeline = GatewayPipeline(
            config=config,
            servers={server.id: server},
            upstream=self,
            store=store,
            logger=logger,
            mode_state=mode_state,
            deceive_mode=resolved_deceive,
            metrics=metrics,
        )

    @property
    def pipeline(self) -> GatewayPipeline:
        return self._pipeline

    def _build_ctx(self, params: dict[str, Any] | None) -> CorrelationContext:
        return CorrelationContext(
            principal=self._principal,
            audience=self._server.id,
            meta=extract_meta(params),
            headers={},
            connection_id=self._connection_id,
        )

    async def send_request(
        self,
        server_id: str,
        msg: JSONRPCRequest,
    ) -> JSONRPCResponse | JSONRPCError:
        """Send one JSON-RPC request to the managed STDIO child and await its reply."""
        if server_id != self._server.id:
            raise ConnectionError(f"Unknown STDIO server_id '{server_id}'.")
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[JSONRPCResponse | JSONRPCError] = loop.create_future()
        self._pending[msg.id] = fut
        try:
            await self._write_to_upstream(msg)
            return await fut
        finally:
            self._pending.pop(msg.id, None)

    async def send_notification(self, server_id: str, msg: JSONRPCNotification) -> None:
        if server_id != self._server.id:
            raise ConnectionError(f"Unknown STDIO server_id '{server_id}'.")
        await self._write_to_upstream(msg)

    async def _write_to_client(
        self,
        writer: asyncio.StreamWriter,
        message: JSONRPCMessage,
    ) -> None:
        frame = serialize_wire_message(message)
        async with self._client_write_lock:
            writer.write(frame)
            await writer.drain()

    async def _write_to_upstream(self, message: JSONRPCMessage) -> None:
        proc = self._upstream_proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise ConnectionError("Upstream MCP server is not running.")
        frame = serialize_wire_message(message)
        async with self._upstream_write_lock:
            proc.stdin.write(frame)
            await proc.stdin.drain()

    async def _drain_upstream_stderr(self, stderr: asyncio.StreamReader) -> None:
        while True:
            line = await stderr.readline()
            if not line:
                return
            self._logger.debug(
                "upstream stderr",
                extra={
                    "server_id": self._server.id,
                    "text": line.decode("utf-8", errors="replace").rstrip(),
                },
            )

    async def _log_unsolicited_upstream(self, msg: JSONRPCMessage) -> None:
        corr = self._pipeline.resolve_correlation(self._build_ctx(None))
        method = (
            msg.method
            if isinstance(msg, (JSONRPCRequest, JSONRPCNotification))
            else "<unsolicited_response>"
        )
        wire = msg.model_dump_json(by_alias=True, exclude_none=True)
        self._store.ensure_session(
            corr.corr_key,
            mode_config=self._pipeline.mode_state.effective_mode(),
            strategy=corr.strategy,
        )
        self._store.record_event(
            EventRecord(
                corr_key=corr.corr_key,
                direction="upstream_to_proxy",
                method=method,
                payload=wire,
            )
        )

    async def _read_upstream_loop(
        self,
        stdout: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        while True:
            frame = await read_bounded_line(stdout, self._config.max_frame_bytes)
            if frame.oversized:
                self._logger.error(
                    "upstream returned oversized frame",
                    extra={"server_id": self._server.id},
                )
                self._fail_all_pending(ConnectionError("Upstream sent oversized frame."))
                return
            if frame.raw is None:
                self._fail_all_pending(ConnectionError("Upstream server closed stdout."))
                return
            if not frame.raw.strip():
                continue
            try:
                msg = jsonrpc_message_adapter.validate_json(frame.raw)
            except ValidationError:
                self._logger.error(
                    "upstream returned malformed JSON-RPC frame",
                    extra={"server_id": self._server.id},
                )
                self._fail_all_pending(ConnectionError("Upstream sent malformed JSON-RPC."))
                return

            if isinstance(msg, (JSONRPCResponse, JSONRPCError)):
                fut = self._pending.pop(msg.id, None) if msg.id is not None else None
                if fut is not None and not fut.done():
                    fut.set_result(msg)
                else:
                    await self._log_unsolicited_upstream(msg)
                    await self._write_to_client(client_writer, msg)
            elif isinstance(msg, (JSONRPCNotification, JSONRPCRequest)):
                await self._log_unsolicited_upstream(msg)
                await self._write_to_client(client_writer, msg)

    def _fail_all_pending(self, exc: Exception) -> None:
        for req_id, fut in list(self._pending.items()):
            self._pending.pop(req_id, None)
            if not fut.done():
                fut.set_exception(exc)

    async def _handle_request(
        self,
        msg: JSONRPCRequest,
        raw_text: str,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        params = msg.params if isinstance(msg.params, dict) else None
        resp = await self._pipeline.handle_request(
            msg,
            raw_text=raw_text,
            ctx=self._build_ctx(params),
            server_id=self._server.id,
        )
        await self._write_to_client(client_writer, resp)

    async def _handle_notification(self, msg: JSONRPCNotification, raw_text: str) -> None:
        params = msg.params if isinstance(msg.params, dict) else None
        await self._pipeline.handle_notification(
            msg,
            raw_text=raw_text,
            ctx=self._build_ctx(params),
            server_id=self._server.id,
        )

    async def _record_frame_error(
        self,
        *,
        client_writer: asyncio.StreamWriter,
        code: int,
        label: str,
        client_message: str,
    ) -> None:
        corr = self._pipeline.resolve_correlation(self._build_ctx(None))
        self._store.ensure_session(
            corr.corr_key,
            mode_config=self._pipeline.mode_state.effective_mode(),
            strategy=corr.strategy,
        )
        self._store.record_event(
            EventRecord(
                corr_key=corr.corr_key,
                direction="proxy_to_client",
                method="<invalid_frame>",
                error=label,
            )
        )
        self._logger.warning("rejected client frame", extra={"error": label})
        err = make_jsonrpc_error(request_id=None, code=code, message=client_message)
        await self._write_to_client(client_writer, err)

    async def serve(
        self,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        """Spawn upstream STDIO child with allow-listed env and proxy until client EOF."""
        child_env = build_child_env(self._server.env_allowlist)
        self._logger.info(
            "starting stdio proxy",
            extra={
                "server_id": self._server.id,
                "mode": self._config.mode,
                "connection_id": self._connection_id,
            },
        )
        cmd = resolve_child_command(self._server.command)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=child_env,
            cwd=self._server.cwd,
        )
        self._upstream_proc = proc
        if proc.stdout is None or proc.stderr is None:
            raise RuntimeError("Upstream STDIO pipes were not attached.")

        upstream_reader_task = asyncio.create_task(
            self._read_upstream_loop(proc.stdout, client_writer)
        )
        stderr_task = asyncio.create_task(self._drain_upstream_stderr(proc.stderr))
        in_flight: set[asyncio.Task[None]] = set()

        try:
            while True:
                frame = await read_bounded_line(client_reader, self._config.max_frame_bytes)
                if frame.oversized:
                    await self._record_frame_error(
                        client_writer=client_writer,
                        code=GATEWAY_OVERLOADED_CODE,
                        label="GATEWAY_OVERLOADED: frame exceeds max_frame_bytes",
                        client_message="Frame exceeds gateway size limit.",
                    )
                    continue
                if frame.raw is None:
                    break
                if not frame.raw.strip():
                    continue
                try:
                    msg = jsonrpc_message_adapter.validate_json(frame.raw)
                except ValidationError:
                    await self._record_frame_error(
                        client_writer=client_writer,
                        code=PARSE_ERROR_CODE,
                        label="PARSE_ERROR: invalid JSON-RPC frame",
                        client_message="Malformed JSON-RPC 2.0 frame.",
                    )
                    continue

                raw_text = frame.raw.decode("utf-8", errors="replace")
                if isinstance(msg, JSONRPCRequest):
                    task = asyncio.create_task(self._handle_request(msg, raw_text, client_writer))
                    in_flight.add(task)
                    task.add_done_callback(in_flight.discard)
                elif isinstance(msg, JSONRPCNotification):
                    await self._handle_notification(msg, raw_text)
                else:
                    await self._write_to_upstream(msg)

            if in_flight:
                await asyncio.gather(*list(in_flight), return_exceptions=True)
        finally:
            for task in list(in_flight):
                task.cancel()
            upstream_reader_task.cancel()
            stderr_task.cancel()
            if proc.stdin is not None and not proc.stdin.is_closing():
                proc.stdin.close()
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except TimeoutError:
                    proc.kill()
                    await proc.wait()
            await asyncio.gather(upstream_reader_task, stderr_task, return_exceptions=True)
