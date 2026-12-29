"""Streamable HTTP (MCP 2026-07-28 + 2025 stateless POST) gateway transport."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

import jwt
from mcp.server.streamable_http import check_accept_headers
from mcp.server.transport_security import (
    RequestBodyLimitMiddleware,
    TransportSecurityMiddleware,
    TransportSecuritySettings,
)
from mcp.shared.inbound import (
    ERROR_CODE_HTTP_STATUS,
    MCP_METHOD_HEADER,
    MCP_NAME_HEADER,
    MCP_PROTOCOL_VERSION_HEADER,
    InboundLadderRejection,
    classify_inbound_request,
    find_duplicated_routing_header,
    unsupported_protocol_version_rejection,
    validate_mcp_param_headers,
)
from mcp.types import (
    INVALID_REQUEST,
    JSONRPCError,
    JSONRPCNotification,
    JSONRPCRequest,
    JSONRPCResponse,
    RequestId,
)
from mcp_types import PROTOCOL_VERSION_META_KEY
from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS
from pydantic import ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.types import ASGIApp

from simulafork.auth.oauth import (
    OAuth2TokenVerifier,
    OAuthResourceServerConfig,
    OAuthVerificationError,
    create_oauth_metadata_route,
)
from simulafork.config import GatewayConfig
from simulafork.observability import MetricsRegistry
from simulafork.proxy.correlation import CorrelationContext
from simulafork.proxy.pipeline import (
    HEADER_MISMATCH_CODE,
    PARSE_ERROR_CODE,
    GatewayPipeline,
    extract_meta,
    make_jsonrpc_error,
)

_HMAC_ALGORITHMS: tuple[str, ...] = ("HS256", "HS384", "HS512")
_ASYMMETRIC_ALGORITHMS: tuple[str, ...] = (
    "RS256",
    "RS384",
    "RS512",
    "ES256",
    "ES384",
    "ES512",
    "EdDSA",
)
_HTTP_METHODS = ["GET", "POST", "DELETE", "OPTIONS", "PUT", "PATCH"]


def _jsonrpc_http_response(msg: JSONRPCResponse | JSONRPCError) -> Response:
    status = (
        ERROR_CODE_HTTP_STATUS.get(msg.error.code, 200) if isinstance(msg, JSONRPCError) else 200
    )
    body = msg.model_dump(mode="json", by_alias=True, exclude_none=True)
    if isinstance(msg, JSONRPCError) and msg.id is None:
        body["id"] = None
    return Response(
        content=json.dumps(body, separators=(",", ":")),
        status_code=status,
        media_type="application/json",
    )


def _rejection_response(
    rejection: InboundLadderRejection,
    request_id: RequestId | None,
) -> Response:
    err = make_jsonrpc_error(
        request_id=request_id,
        code=rejection.code,
        message=rejection.message,
        data=rejection.data,
    )
    return _jsonrpc_http_response(err)


class StreamableHttpProxy:
    """HTTP transport exposing /mcp and /mcp/{server_id} over GatewayPipeline."""

    def __init__(
        self,
        *,
        pipeline: GatewayPipeline,
        config: GatewayConfig,
        logger: logging.Logger | None = None,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._config = config
        self._logger = logger or logging.getLogger("simulafork")
        self._metrics = metrics
        self._security = TransportSecurityMiddleware(
            TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=list(config.allowed_hosts),
                allowed_origins=list(config.allowed_origins),
            )
        )
        self._in_flight = 0
        self._drained_ev = asyncio.Event()
        self._drained_ev.set()
        self._oauth_config: OAuthResourceServerConfig | None = None
        self._oauth_verifier: OAuth2TokenVerifier | None = None
        if config.oauth_resource_server or config.client_auth_mode == "oauth2":
            static_keys: dict[str, Any] | None = None
            if config.jwt_public_key_pem:
                static_keys = {"default": config.jwt_public_key_pem}
            elif config.jwt_secret:
                static_keys = {"default": config.jwt_secret}
            self._oauth_config = OAuthResourceServerConfig(
                resource_url=config.oauth_resource_url
                or f"http://{config.http_host}:{config.http_port}/mcp",
                authorization_servers=tuple(config.oauth_authorization_servers),
                jwks_url=config.oauth_jwks_url,
                jwks_static_keys=static_keys,
                audience=config.jwt_audience or config.oauth_resource_url,
                issuer=config.jwt_issuer,
                scope_tool_map=config.oauth_scope_tool_map,
            )
            self._oauth_verifier = OAuth2TokenVerifier(self._oauth_config)

    @property
    def in_flight(self) -> int:
        return self._in_flight

    async def drain(self, timeout_sec: float) -> bool:
        """Wait up to timeout_sec for in-flight HTTP MCP requests to complete."""
        if self._in_flight == 0:
            return True
        try:
            await asyncio.wait_for(self._drained_ev.wait(), timeout=timeout_sec)
            return True
        except TimeoutError:
            return False

    def build_routes(self) -> list[Route]:
        """Return Starlette routes for /mcp, /mcp/{server_id}, and optional OAuth metadata."""
        routes: list[Route] = [
            Route("/mcp", self.handle_default, methods=_HTTP_METHODS),
            Route("/mcp/{server_id}", self.handle_server, methods=_HTTP_METHODS),
        ]
        if self._config.oauth_resource_server and self._oauth_config is not None:
            routes.append(create_oauth_metadata_route(self._oauth_config))
        return routes

    def wrap_with_body_limit(self, app: ASGIApp) -> ASGIApp:
        """Wrap an ASGI app with RequestBodyLimitMiddleware bounded by max_frame_bytes."""
        return RequestBodyLimitMiddleware(app, max_body_size=self._config.max_frame_bytes)

    async def _authenticate_client(
        self, request: Request
    ) -> tuple[str, frozenset[str] | None] | JSONResponse:
        mode = self._config.client_auth_mode
        if mode == "none":
            return ("http-anonymous", None)

        if mode == "oauth2" and self._oauth_verifier is not None:
            try:
                principal = await self._oauth_verifier.verify_authorization_header(
                    request.headers.get("authorization")
                )
            except OAuthVerificationError as exc:
                challenge = self._oauth_verifier.build_challenge(
                    error=exc.error,
                    error_description=str(exc),
                )
                return JSONResponse(
                    {"error": f"Unauthorized: {exc}"},
                    status_code=401,
                    headers={"WWW-Authenticate": challenge},
                )
            scoped_tools: frozenset[str] | None = (
                principal.allowed_tools if self._config.oauth_scope_tool_map else None
            )
            return (f"oauth2:{principal.sub}", scoped_tools)

        auth_header = request.headers.get("authorization", "")
        if not auth_header.startswith("Bearer "):
            return JSONResponse(
                {"error": "Unauthorized: missing Bearer credential."},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        credential = auth_header[7:].strip()
        if not credential:
            return JSONResponse(
                {"error": "Unauthorized: empty Bearer credential."},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )

        if mode == "bearer":
            matched = any(
                hmac.compare_digest(credential, configured)
                for configured in self._config.client_tokens
            )
            if not matched:
                return JSONResponse(
                    {"error": "Unauthorized: invalid bearer credential."},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
            digest = hashlib.sha256(credential.encode("utf-8")).hexdigest()[:12]
            return (f"bearer:{digest}", None)

        # JWT authentication via PyJWT (HS* or asymmetric public key)
        try:
            header = jwt.get_unverified_header(credential)
            alg = str(header.get("alg", ""))
            if self._config.jwt_public_key_pem:
                if alg not in _ASYMMETRIC_ALGORITHMS:
                    raise jwt.InvalidAlgorithmError("Unsupported asymmetric JWT algorithm.")
                key: str = self._config.jwt_public_key_pem
                allowed_algs: list[str] = list(_ASYMMETRIC_ALGORITHMS)
            elif self._config.jwt_secret:
                if alg not in _HMAC_ALGORITHMS:
                    raise jwt.InvalidAlgorithmError("Unsupported symmetric JWT algorithm.")
                key = self._config.jwt_secret
                allowed_algs = list(_HMAC_ALGORITHMS)
            else:
                raise jwt.InvalidKeyError("JWT verification key missing.")

            decode_kwargs: dict[str, Any] = {
                "algorithms": allowed_algs,
                "options": {
                    "verify_aud": bool(self._config.jwt_audience),
                    "verify_iss": bool(self._config.jwt_issuer),
                },
            }
            if self._config.jwt_audience:
                decode_kwargs["audience"] = self._config.jwt_audience
            if self._config.jwt_issuer:
                decode_kwargs["issuer"] = self._config.jwt_issuer

            claims = jwt.decode(credential, key, **decode_kwargs)
        except jwt.PyJWTError:
            return JSONResponse(
                {"error": "Unauthorized: invalid JWT."},
                status_code=401,
                headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
            )

        sub = claims.get("sub")
        principal_id = str(sub).strip() if isinstance(sub, str) and sub.strip() else "jwt-subject"
        return (f"jwt:{principal_id}", None)

    async def handle_default(self, request: Request) -> Response:
        return await self._handle(
            request,
            server_id=self._config.default_server_id,
            namespace_all=self._config.enable_multi_server_namespacing,
        )

    async def handle_server(self, request: Request) -> Response:
        server_id = str(request.path_params.get("server_id", ""))
        if server_id not in self._pipeline.server_ids:
            return JSONResponse({"error": f"Unknown server_id: {server_id}"}, status_code=404)
        return await self._handle(request, server_id=server_id, namespace_all=False)

    async def _handle(
        self,
        request: Request,
        *,
        server_id: str,
        namespace_all: bool,
    ) -> Response:
        sec_err = await self._security.validate_request(
            request,
            is_post=(request.method == "POST"),
        )
        if sec_err is not None:
            return sec_err

        auth_res = await self._authenticate_client(request)
        if isinstance(auth_res, JSONResponse):
            return auth_res
        principal, allowed_tools = auth_res

        if request.method != "POST":
            return Response(status_code=405, headers={"Allow": "POST"})

        has_json, has_sse = check_accept_headers(request)
        if not has_json and not has_sse:
            return Response(status_code=406)

        self._in_flight += 1
        self._drained_ev.clear()
        try:
            return await self._process_post(
                request,
                principal=principal,
                allowed_tools=allowed_tools,
                server_id=server_id,
                namespace_all=namespace_all,
                has_json_accept=has_json,
                has_sse_accept=has_sse,
            )
        finally:
            self._in_flight -= 1
            if self._in_flight == 0:
                self._drained_ev.set()

    async def _process_post(
        self,
        request: Request,
        *,
        principal: str,
        allowed_tools: frozenset[str] | None,
        server_id: str,
        namespace_all: bool,
        has_json_accept: bool = True,
        has_sse_accept: bool = False,
    ) -> Response:
        body = await request.body()
        if len(body) > self._config.max_frame_bytes:
            return Response("Request body too large", status_code=413)

        body_text = body.decode("utf-8", errors="replace")
        try:
            decoded = json.loads(body_text)
        except (ValueError, RecursionError):
            err = make_jsonrpc_error(
                request_id=None,
                code=PARSE_ERROR_CODE,
                message="Parse error",
            )
            return _jsonrpc_http_response(err)

        # Enforce OAuth 2.1 no-token-passthrough: strip client Authorization before pipeline/logs.
        headers_dict = OAuth2TokenVerifier.strip_client_authorization(dict(request.headers))
        pv = headers_dict.get(MCP_PROTOCOL_VERSION_HEADER)

        # Notification POST: single JSON object without an `id` member -> 202 Accepted.
        if isinstance(decoded, dict) and "id" not in decoded:
            try:
                notif = JSONRPCNotification.model_validate(decoded)
            except ValidationError:
                inv = make_jsonrpc_error(
                    request_id=None,
                    code=INVALID_REQUEST,
                    message="Body must be a single JSON-RPC request or notification object",
                )
                return _jsonrpc_http_response(inv)

            if pv is not None and pv not in HANDSHAKE_PROTOCOL_VERSIONS:
                ver_rej = unsupported_protocol_version_rejection(pv)
                if ver_rej is not None:
                    return _rejection_response(ver_rej, None)

            params = notif.params if isinstance(notif.params, dict) else None
            ctx = CorrelationContext(
                principal=principal,
                audience=server_id,
                meta=extract_meta(params),
                headers=headers_dict,
                connection_id=f"http:{uuid.uuid4().hex[:12]}",
            )
            await self._pipeline.handle_notification(
                notif,
                raw_text=body_text,
                ctx=ctx,
                server_id=server_id,
            )
            return Response(status_code=202)

        try:
            req = JSONRPCRequest.model_validate(decoded)
        except ValidationError:
            inv = make_jsonrpc_error(
                request_id=None,
                code=INVALID_REQUEST,
                message="Body must be a single JSON-RPC request or notification object",
            )
            return _jsonrpc_http_response(inv)

        duplicated = find_duplicated_routing_header(request.headers.items())
        if duplicated is not None:
            rej = InboundLadderRejection(
                code=HEADER_MISMATCH_CODE,
                message=f"{duplicated} header appears more than once",
            )
            if self._metrics is not None:
                self._metrics.observe_alert(kind="header_mismatch", severity="medium")
            return _rejection_response(rej, req.id)

        meta_obj = req.params.get("_meta") if isinstance(req.params, dict) else None
        has_modern_envelope = isinstance(meta_obj, dict) and PROTOCOL_VERSION_META_KEY in meta_obj
        has_modern_routing_hdr = (
            MCP_METHOD_HEADER in headers_dict or MCP_NAME_HEADER in headers_dict
        )
        is_modern_path = (
            (pv is not None and pv not in HANDSHAKE_PROTOCOL_VERSIONS)
            or has_modern_envelope
            or has_modern_routing_hdr
        )
        if is_modern_path:
            verdict = classify_inbound_request(decoded, headers=headers_dict)
            if isinstance(verdict, InboundLadderRejection):
                if verdict.code == HEADER_MISMATCH_CODE and self._metrics is not None:
                    self._metrics.observe_alert(kind="header_mismatch", severity="medium")
                return _rejection_response(verdict, req.id)

            if req.method == "tools/call" and isinstance(req.params, dict):
                raw_name = req.params.get("name")
                raw_args = req.params.get("arguments")
                args_map = raw_args if isinstance(raw_args, dict) else {}
                if isinstance(raw_name, str):
                    target_sid, actual_tool = self._pipeline.resolve_target_tool(
                        server_id,
                        raw_name,
                        allow_cross_server=namespace_all,
                    )
                    await self._pipeline.ensure_tool_schemas_loaded(target_sid)
                    schema = self._pipeline.get_tool_schema(target_sid, actual_tool)
                    if schema is not None:
                        param_rej = validate_mcp_param_headers(
                            schema,
                            args_map,
                            request.headers,
                        )
                        if param_rej is not None:
                            if self._metrics is not None:
                                self._metrics.observe_alert(
                                    kind="header_mismatch",
                                    severity="medium",
                                )
                            return _rejection_response(param_rej, req.id)

        params = req.params if isinstance(req.params, dict) else None
        wants_sse_stream = (
            req.method == "subscriptions/listen"
            and has_sse_accept
            and ((isinstance(params, dict) and bool(params.get("stream"))) or not has_json_accept)
        )
        if wants_sse_stream:
            topics_raw = params.get("topics") if isinstance(params, dict) else None
            topics = (
                [str(t) for t in topics_raw]
                if isinstance(topics_raw, list) and topics_raw
                else ["notifications/tools/list_changed"]
            )
            max_events = (
                int(params["maxEvents"])
                if isinstance(params, dict) and isinstance(params.get("maxEvents"), int)
                else 0
            )
            timeout_sec = (
                float(params["timeoutSec"])
                if isinstance(params, dict)
                and isinstance(params.get("timeoutSec"), int | float)
                and float(params["timeoutSec"]) > 0.0
                else 15.0
            )

            async def _sse_subscription_stream() -> AsyncIterator[str]:
                async with self._pipeline.subscriptions.listen(topics=topics) as sub:
                    ack = JSONRPCResponse(
                        jsonrpc="2.0",
                        id=req.id,
                        result={
                            "subscriptionId": sub.subscriber_id,
                            "topics": sorted(sub.topics),
                            "status": "listening",
                        },
                    )
                    ack_json = ack.model_dump_json(by_alias=True, exclude_none=True)
                    yield f"event: message\ndata: {ack_json}\n\n"
                    delivered = 0
                    while True:
                        if await request.is_disconnected():
                            break
                        if max_events > 0 and delivered >= max_events:
                            break
                        try:
                            ev = await sub.next_event(timeout=timeout_sec)
                        except TimeoutError:
                            if max_events > 0:
                                break
                            yield ": keepalive\n\n"
                            continue
                        delivered += 1
                        frame = json.dumps(ev.to_jsonrpc_notification(), separators=(",", ":"))
                        yield f"event: message\ndata: {frame}\n\n"

            return StreamingResponse(
                _sse_subscription_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        if not has_json_accept:
            return Response(status_code=406)

        ctx = CorrelationContext(
            principal=principal,
            audience=server_id,
            meta=extract_meta(params),
            headers=headers_dict,
            connection_id=f"http:{uuid.uuid4().hex[:12]}",
        )
        reply = await self._pipeline.handle_request(
            req,
            raw_text=body_text,
            ctx=ctx,
            server_id=server_id,
            namespace_all=namespace_all,
            allowed_tools=allowed_tools,
        )
        return _jsonrpc_http_response(reply)


def build_http_mcp_app(proxy: StreamableHttpProxy) -> ASGIApp:
    """Create a standalone Starlette ASGI app protected by RequestBodyLimitMiddleware."""
    from starlette.applications import Starlette

    app = Starlette(routes=proxy.build_routes())
    return proxy.wrap_with_body_limit(app)


__all__ = ["StreamableHttpProxy", "build_http_mcp_app"]
