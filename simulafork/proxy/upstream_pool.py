"""Pooled persistent upstream MCP connections for STDIO and Streamable HTTP servers."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections.abc import Callable, Mapping
from typing import Any

import anyio
import httpx2
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.inbound import (
    MCP_METHOD_HEADER,
    MCP_NAME_HEADER,
    MCP_PROTOCOL_VERSION_HEADER,
    NAME_BEARING_METHODS,
)
from mcp.shared.message import ClientMessageMetadata, SessionMessage
from mcp.types import (
    JSONRPCError,
    JSONRPCNotification,
    JSONRPCRequest,
    JSONRPCResponse,
    RequestId,
    jsonrpc_message_adapter,
)
from mcp_types import (
    CLIENT_CAPABILITIES_META_KEY,
    CLIENT_INFO_META_KEY,
    PROTOCOL_VERSION_META_KEY,
)
from mcp_types.version import LATEST_MODERN_VERSION
from pydantic import ValidationError

from simulafork.config import UpstreamServerConfig, build_child_env, resolve_child_command
from simulafork.proxy.transport import read_bounded_line, serialize_wire_message

HttpClientFactory = Callable[[UpstreamServerConfig, dict[str, str]], httpx2.AsyncClient]

_MODERN_ENVELOPE_KEYS = (
    PROTOCOL_VERSION_META_KEY,
    CLIENT_CAPABILITIES_META_KEY,
    CLIENT_INFO_META_KEY,
)


def _normalize_stdio_request_for_era(
    msg: JSONRPCRequest,
    *,
    era: str,
) -> JSONRPCRequest:
    if msg.method in {"initialize", "server/discover"}:
        return msg
    params = dict(msg.params) if isinstance(msg.params, dict) else {}
    raw_meta = params.get("_meta")
    meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
    if era == "modern":
        meta.setdefault(PROTOCOL_VERSION_META_KEY, LATEST_MODERN_VERSION)
        meta.setdefault(CLIENT_CAPABILITIES_META_KEY, {})
        params["_meta"] = meta
        return JSONRPCRequest(jsonrpc="2.0", id=msg.id, method=msg.method, params=params)
    changed = False
    for key in _MODERN_ENVELOPE_KEYS:
        if key in meta:
            meta.pop(key, None)
            changed = True
    if changed:
        if meta:
            params["_meta"] = meta
        else:
            params.pop("_meta", None)
        return JSONRPCRequest(
            jsonrpc="2.0",
            id=msg.id,
            method=msg.method,
            params=params or None,
        )
    return msg


def resolve_upstream_headers(allowlist: Mapping[str, str]) -> dict[str, str]:
    """Resolve upstream HTTP headers strictly from allow-listed host env variable names."""
    headers: dict[str, str] = {}
    for header_name, env_var in allowlist.items():
        val = os.environ.get(env_var)
        if val is not None and val != "":
            headers[header_name] = val
    return headers


def _restore_caller_id(
    reply: JSONRPCResponse | JSONRPCError,
    caller_id: RequestId,
) -> JSONRPCResponse | JSONRPCError:
    if isinstance(reply, JSONRPCResponse):
        return JSONRPCResponse(jsonrpc="2.0", id=caller_id, result=reply.result)
    return JSONRPCError(jsonrpc="2.0", id=caller_id, error=reply.error)


class _StdioUpstreamConn:
    """Persistent pooled STDIO child subprocess with gateway-local request ID remapping."""

    def __init__(
        self,
        server: UpstreamServerConfig,
        *,
        max_frame_bytes: int,
        logger: logging.Logger,
        restart_backoff_sec: float = 0.15,
    ) -> None:
        self._server = server
        self._max_frame_bytes = max_frame_bytes
        self._logger = logger
        self._restart_backoff_sec = restart_backoff_sec
        self._proc: asyncio.subprocess.Process | None = None
        self._pending: dict[RequestId, asyncio.Future[JSONRPCResponse | JSONRPCError]] = {}
        self._start_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._next_id = 0
        self._era: str | None = None
        self._started_once = False
        self._closed = False

    def is_healthy(self) -> bool:
        return not self._closed and self._proc is not None and self._proc.returncode is None

    async def start(self) -> None:
        async with self._start_lock:
            if self._closed:
                raise ConnectionError(f"Upstream '{self._server.id}' is closed.")
            if self._proc is not None and self._proc.returncode is None:
                return
            if self._started_once and self._restart_backoff_sec > 0.0:
                await asyncio.sleep(self._restart_backoff_sec)

            await self._cleanup_tasks_only()
            child_env = build_child_env(self._server.env_allowlist)
            cmd = resolve_child_command(self._server.command)
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=child_env,
                    cwd=self._server.cwd,
                )
            except OSError as exc:
                raise ConnectionError(
                    f"Failed to start STDIO upstream '{self._server.id}': {exc}"
                ) from exc

            self._proc = proc
            self._era = None
            self._started_once = True
            self._reader_task = asyncio.create_task(self._reader_loop(proc))
            self._stderr_task = asyncio.create_task(self._stderr_loop(proc))

    async def _cleanup_tasks_only(self) -> None:
        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._reader_task = None
        self._stderr_task = None

    def _fail_all_pending(self, exc: Exception) -> None:
        for req_id in list(self._pending.keys()):
            fut = self._pending.pop(req_id, None)
            if fut is not None and not fut.done():
                fut.set_exception(exc)

    async def _reader_loop(self, proc: asyncio.subprocess.Process) -> None:
        if proc.stdout is None:
            return
        try:
            while True:
                frame = await read_bounded_line(proc.stdout, self._max_frame_bytes)
                if frame.oversized:
                    self._logger.error(
                        "upstream frame exceeded max_frame_bytes",
                        extra={"server_id": self._server.id},
                    )
                    self._fail_all_pending(ConnectionError("Upstream frame exceeded limit."))
                    with contextlib.suppress(ProcessLookupError):
                        proc.terminate()
                    return
                if frame.raw is None:
                    self._fail_all_pending(
                        ConnectionError(f"Upstream '{self._server.id}' closed stdout.")
                    )
                    return
                if not frame.raw.strip():
                    continue
                try:
                    msg = jsonrpc_message_adapter.validate_json(frame.raw)
                except ValidationError:
                    self._logger.error(
                        "upstream emitted malformed JSON-RPC frame",
                        extra={"server_id": self._server.id},
                    )
                    self._fail_all_pending(ConnectionError("Upstream sent malformed JSON-RPC."))
                    return

                if isinstance(msg, (JSONRPCResponse, JSONRPCError)) and msg.id is not None:
                    fut = self._pending.pop(msg.id, None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._fail_all_pending(ConnectionError(f"Upstream reader failed: {exc}"))

    async def _stderr_loop(self, proc: asyncio.subprocess.Process) -> None:
        if proc.stderr is None:
            return
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    return
                text = line.decode("utf-8", errors="replace").rstrip("\r\n")
                if text:
                    self._logger.debug(
                        "upstream stderr",
                        extra={"server_id": self._server.id, "line": text[:512]},
                    )
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    async def send_request(self, msg: JSONRPCRequest) -> JSONRPCResponse | JSONRPCError:
        await self.start()
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise ConnectionError(f"Upstream '{self._server.id}' is not running.")

        if self._era is None:
            self._era = "legacy" if msg.method == "initialize" else "modern"
        elif self._era == "modern" and msg.method == "initialize":
            return JSONRPCResponse(
                jsonrpc="2.0",
                id=msg.id,
                result={
                    "protocolVersion": "2025-11-25",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": self._server.id, "version": "0.1.0"},
                },
            )

        self._next_id += 1
        upstream_id: RequestId = f"sfk-stdio-{self._next_id}"
        adapted = _normalize_stdio_request_for_era(msg, era=self._era)
        outbound = JSONRPCRequest(
            jsonrpc="2.0",
            id=upstream_id,
            method=adapted.method,
            params=adapted.params,
        )
        wire = serialize_wire_message(outbound)

        fut: asyncio.Future[JSONRPCResponse | JSONRPCError] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending[upstream_id] = fut
        try:
            async with self._write_lock:
                if proc.stdin.is_closing() or proc.returncode is not None:
                    raise ConnectionError(f"Upstream '{self._server.id}' stdin closed.")
                proc.stdin.write(wire)
                await proc.stdin.drain()
            reply = await fut
            return _restore_caller_id(reply, msg.id)
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            raise ConnectionError(
                f"Failed writing to STDIO upstream '{self._server.id}': {exc}"
            ) from exc
        finally:
            self._pending.pop(upstream_id, None)

    async def send_notification(self, msg: JSONRPCNotification) -> None:
        await self.start()
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise ConnectionError(f"Upstream '{self._server.id}' is not running.")
        wire = serialize_wire_message(msg)
        try:
            async with self._write_lock:
                if proc.stdin.is_closing() or proc.returncode is not None:
                    raise ConnectionError(f"Upstream '{self._server.id}' stdin closed.")
                proc.stdin.write(wire)
                await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            raise ConnectionError(
                f"Failed sending notification to '{self._server.id}': {exc}"
            ) from exc

    async def close(self) -> None:
        self._closed = True
        self._fail_all_pending(ConnectionError("Upstream pool closed."))
        await self._cleanup_tasks_only()
        proc = self._proc
        self._proc = None
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()


class _StreamableHttpUpstreamConn:
    """Pooled Streamable HTTP MCP client connection inside a task-affine AnyIO scope."""

    def __init__(
        self,
        server: UpstreamServerConfig,
        *,
        timeout_sec: float,
        logger: logging.Logger,
        http_client_factory: HttpClientFactory | None = None,
    ) -> None:
        self._server = server
        self._timeout_sec = timeout_sec
        self._logger = logger
        self._http_client_factory = http_client_factory
        self._pending: dict[RequestId, asyncio.Future[JSONRPCResponse | JSONRPCError]] = {}
        self._start_lock = asyncio.Lock()
        self._write_stream: Any = None
        self._runner_task: asyncio.Task[None] | None = None
        self._ready_ev: asyncio.Event | None = None
        self._stop_ev: asyncio.Event | None = None
        self._startup_exc: Exception | None = None
        self._next_id = 0
        self._closed = False

    def is_healthy(self) -> bool:
        return (
            not self._closed
            and self._runner_task is not None
            and not self._runner_task.done()
            and self._write_stream is not None
        )

    def _fail_all_pending(self, exc: Exception) -> None:
        for req_id in list(self._pending.keys()):
            fut = self._pending.pop(req_id, None)
            if fut is not None and not fut.done():
                fut.set_exception(exc)

    async def start(self) -> None:
        async with self._start_lock:
            if self._closed:
                raise ConnectionError(f"Upstream '{self._server.id}' is closed.")
            if self._runner_task is not None and not self._runner_task.done():
                return
            if not self._server.url:
                raise ConnectionError(f"HTTP upstream '{self._server.id}' missing url.")

            ready_ev = asyncio.Event()
            stop_ev = asyncio.Event()
            self._ready_ev = ready_ev
            self._stop_ev = stop_ev
            self._startup_exc = None
            self._runner_task = asyncio.create_task(self._session_loop(ready_ev, stop_ev))
            await ready_ev.wait()
            if self._startup_exc is not None:
                raise ConnectionError(
                    f"Failed starting Streamable HTTP upstream '{self._server.id}': "
                    f"{self._startup_exc}"
                ) from self._startup_exc

    async def _session_loop(self, ready_ev: asyncio.Event, stop_ev: asyncio.Event) -> None:
        url = self._server.url
        if not url:
            self._startup_exc = ConnectionError(f"HTTP upstream '{self._server.id}' missing url.")
            ready_ev.set()
            return
        headers = resolve_upstream_headers(self._server.headers_env_allowlist)
        if self._http_client_factory is not None:
            client = self._http_client_factory(self._server, headers)
        else:
            from urllib.parse import urlparse

            parsed_host = (urlparse(url).hostname or "").lower()
            is_local = parsed_host in {"127.0.0.1", "localhost", "::1"}
            client = httpx2.AsyncClient(
                headers=headers,
                timeout=httpx2.Timeout(self._timeout_sec),
                follow_redirects=False,
                trust_env=not is_local,
            )

        try:
            async with (
                client,
                streamable_http_client(
                    url,
                    http_client=client,
                    terminate_on_close=False,
                ) as (read_stream, write_stream),
            ):
                self._write_stream = write_stream
                ready_ev.set()
                read_task = asyncio.create_task(self._consume_stream(read_stream))
                stop_task = asyncio.create_task(stop_ev.wait())
                try:
                    _done, pending = await asyncio.wait(
                        {read_task, stop_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for t in pending:
                        t.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await t
                finally:
                    self._write_stream = None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._startup_exc = exc
            self._fail_all_pending(
                ConnectionError(f"HTTP upstream '{self._server.id}' failed: {exc}")
            )
            self._logger.warning(
                "streamable http upstream closed",
                extra={"server_id": self._server.id, "error": str(exc)},
            )
        finally:
            self._write_stream = None
            ready_ev.set()
            self._fail_all_pending(ConnectionError(f"HTTP upstream '{self._server.id}' closed."))

    async def _consume_stream(self, read_stream: Any) -> None:
        async for item in read_stream:
            if isinstance(item, Exception):
                self._logger.warning(
                    "streamable http upstream read error",
                    extra={"server_id": self._server.id, "error": str(item)},
                )
                if len(self._pending) == 1:
                    self._fail_all_pending(
                        ConnectionError(f"HTTP upstream '{self._server.id}' read error: {item}")
                    )
                continue
            if isinstance(item, SessionMessage):
                msg = item.message
                if isinstance(msg, (JSONRPCResponse, JSONRPCError)) and msg.id is not None:
                    fut = self._pending.pop(msg.id, None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)

    async def send_request(self, msg: JSONRPCRequest) -> JSONRPCResponse | JSONRPCError:
        await self.start()
        if self._write_stream is None:
            raise ConnectionError(f"HTTP upstream '{self._server.id}' unavailable.")

        self._next_id += 1
        upstream_id: RequestId = f"sfk-http-{self._next_id}"
        adapted = _normalize_stdio_request_for_era(msg, era="modern")
        outbound = JSONRPCRequest(
            jsonrpc="2.0",
            id=upstream_id,
            method=adapted.method,
            params=adapted.params,
        )
        req_headers: dict[str, str] = {
            MCP_PROTOCOL_VERSION_HEADER: LATEST_MODERN_VERSION,
            MCP_METHOD_HEADER: adapted.method,
        }
        name_field = NAME_BEARING_METHODS.get(adapted.method)
        if (
            name_field is not None
            and isinstance(adapted.params, dict)
            and isinstance(adapted.params.get(name_field), str)
        ):
            req_headers[MCP_NAME_HEADER] = str(adapted.params[name_field])

        fut: asyncio.Future[JSONRPCResponse | JSONRPCError] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending[upstream_id] = fut
        try:
            await self._write_stream.send(
                SessionMessage(outbound, metadata=ClientMessageMetadata(headers=req_headers))
            )
            reply = await fut
            return _restore_caller_id(reply, msg.id)
        except (anyio.BrokenResourceError, anyio.ClosedResourceError, OSError) as exc:
            raise ConnectionError(
                f"Failed sending request to HTTP upstream '{self._server.id}': {exc}"
            ) from exc
        finally:
            self._pending.pop(upstream_id, None)

    async def send_notification(self, msg: JSONRPCNotification) -> None:
        await self.start()
        if self._write_stream is None:
            raise ConnectionError(f"HTTP upstream '{self._server.id}' unavailable.")
        try:
            await self._write_stream.send(SessionMessage(msg))
        except (anyio.BrokenResourceError, anyio.ClosedResourceError, OSError) as exc:
            raise ConnectionError(
                f"Failed sending notification to HTTP upstream '{self._server.id}': {exc}"
            ) from exc

    async def close(self) -> None:
        self._closed = True
        self._fail_all_pending(ConnectionError("Upstream pool closed."))
        if self._stop_ev is not None:
            self._stop_ev.set()
        if self._runner_task is not None and not self._runner_task.done():
            try:
                await asyncio.wait_for(self._runner_task, timeout=2.0)
            except TimeoutError:
                self._runner_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._runner_task
        self._runner_task = None


class UpstreamPool:
    """Thread/async-safe registry of pooled STDIO and Streamable HTTP upstream MCP servers."""

    def __init__(
        self,
        servers: Mapping[str, UpstreamServerConfig],
        *,
        max_frame_bytes: int = 1_048_576,
        timeout_sec: float = 30.0,
        logger: logging.Logger | None = None,
        http_client_factory: HttpClientFactory | None = None,
    ) -> None:
        self._logger = logger or logging.getLogger("simulafork")
        self._servers = dict(servers)
        self._conns: dict[str, _StdioUpstreamConn | _StreamableHttpUpstreamConn] = {}
        for sid, srv in self._servers.items():
            if srv.transport == "stdio":
                self._conns[sid] = _StdioUpstreamConn(
                    srv,
                    max_frame_bytes=max_frame_bytes,
                    logger=self._logger,
                )
            else:
                self._conns[sid] = _StreamableHttpUpstreamConn(
                    srv,
                    timeout_sec=timeout_sec,
                    logger=self._logger,
                    http_client_factory=http_client_factory,
                )

    def server_ids(self) -> list[str]:
        return list(self._servers.keys())

    async def start(self) -> None:
        """Start all configured upstream connections."""
        if not self._conns:
            return
        await asyncio.gather(*(conn.start() for conn in self._conns.values()))

    def health_snapshot(self) -> dict[str, bool]:
        """Return non-blocking liveness status per configured upstream server ID."""
        return {sid: conn.is_healthy() for sid, conn in self._conns.items()}

    def is_healthy(self) -> bool:
        """Return True when all configured upstreams are currently healthy."""
        return bool(self._conns) and all(conn.is_healthy() for conn in self._conns.values())

    async def send_request(
        self,
        server_id: str,
        msg: JSONRPCRequest,
    ) -> JSONRPCResponse | JSONRPCError:
        conn = self._conns.get(server_id)
        if conn is None:
            raise ConnectionError(f"Unknown upstream server_id: '{server_id}'.")
        return await conn.send_request(msg)

    async def send_notification(self, server_id: str, msg: JSONRPCNotification) -> None:
        conn = self._conns.get(server_id)
        if conn is None:
            raise ConnectionError(f"Unknown upstream server_id: '{server_id}'.")
        await conn.send_notification(msg)

    async def close(self) -> None:
        """Gracefully shut down all pooled upstream connections."""
        if not self._conns:
            return
        await asyncio.gather(*(conn.close() for conn in self._conns.values()))
