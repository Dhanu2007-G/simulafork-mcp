"""End-to-end integration tests wiring Stage v3 opt-in flags into GatewayPipeline & Server."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp.types import JSONRPCError, JSONRPCNotification, JSONRPCRequest, JSONRPCResponse

from simulafork.config import GatewayConfig, UpstreamServerConfig
from simulafork.modes.deceive import DeceiveMode
from simulafork.observability import MetricsRegistry
from simulafork.proxy.correlation import CorrelationContext
from simulafork.proxy.pipeline import GatewayPipeline
from simulafork.server import create_cloud_gateway
from simulafork.store.db import SQLiteStore
from simulafork.telemetry import InMemorySpanRecorder, MCPTelemetry, TelemetryConfig


class _StubUpstream:
    """In-memory stub upstream MCP server counting forwarded calls & notifications."""

    def __init__(self) -> None:
        self.calls: list[JSONRPCRequest] = []
        self.notifications: list[JSONRPCNotification] = []

    async def send_request(
        self, server_id: str, msg: JSONRPCRequest
    ) -> JSONRPCResponse | JSONRPCError:
        self.calls.append(msg)
        if msg.method == "tools/list":
            return JSONRPCResponse(
                jsonrpc="2.0",
                id=msg.id,
                result={
                    "tools": [
                        {
                            "name": "read_file",
                            "description": "Read a file",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"path": {"type": "string"}},
                                "required": ["path"],
                            },
                            "annotations": {"readOnlyHint": True, "idempotentHint": True},
                        },
                        {
                            "name": "send_mail",
                            "description": "Send email",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"recipient": {"type": "string"}},
                                "required": ["recipient"],
                            },
                        },
                    ]
                },
            )
        return JSONRPCResponse(
            jsonrpc="2.0",
            id=msg.id,
            result={"content": [{"type": "text", "text": "hello world"}], "isError": False},
        )

    async def send_notification(self, server_id: str, msg: JSONRPCNotification) -> None:
        self.notifications.append(msg)


def _make_store(tmp_path: Path) -> SQLiteStore:
    store = SQLiteStore(tmp_path / "v3_int.db", eval_mode=True)
    store.apply_migrations(Path(__file__).resolve().parent.parent / "migrations")
    return store


async def test_pipeline_v3_cache_otel_sep2549_subscriptions_mrtr_and_reload(
    tmp_path: Path,
) -> None:
    store = _make_store(tmp_path)
    upstream = _StubUpstream()
    recorder = InMemorySpanRecorder()
    telemetry = MCPTelemetry(TelemetryConfig(enabled=True), recorder=recorder)
    srv = UpstreamServerConfig(
        id="srv1",
        transport="stdio",
        command=["python3", "-c", "pass"],
        approved_tools=["read_file", "send_mail"],
    )
    cfg = GatewayConfig(
        mode="block",
        enforce_policy=False,
        default_server_id="srv1",
        otel_enabled=True,
        cache_enabled=True,
        cache_similarity_threshold=0.90,
        enable_sep2549_cache_hints=True,
        tools_list_ttl_ms=45_000,
        tools_list_cache_scope="private",
        enable_mrtr_approvals=True,
        mrtr_risky_tools=["send_mail"],
    )
    pipeline = GatewayPipeline(
        config=cfg,
        servers={"srv1": srv},
        upstream=upstream,
        store=store,
        logger=logging.getLogger("test.v3"),
        telemetry=telemetry,
    )
    ctx = CorrelationContext(
        principal="user-1",
        audience="srv1",
        meta={"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"},
        headers={},
        connection_id="conn-1",
    )

    # 1. SEP-2549 hints on tools/list
    list_resp = await pipeline.handle_request(
        JSONRPCRequest(jsonrpc="2.0", id=1, method="tools/list", params={}),
        raw_text="{}",
        ctx=ctx,
        server_id="srv1",
    )
    assert isinstance(list_resp, JSONRPCResponse)
    assert isinstance(list_resp.result, dict)
    assert list_resp.result["ttlMs"] == 45_000
    assert list_resp.result["cacheScope"] == "private"

    # 2. subscriptions/listen + pin invalidation delivery
    sub_resp = await pipeline.handle_request(
        JSONRPCRequest(jsonrpc="2.0", id=2, method="subscriptions/listen", params={}),
        raw_text="{}",
        ctx=ctx,
        server_id="srv1",
    )
    assert isinstance(sub_resp, JSONRPCResponse)
    assert isinstance(sub_resp.result, dict)
    assert sub_resp.result["status"] == "listening"
    pipeline.invalidate_server_cache("srv1")

    # 3. Hardened semantic cache hits on repeated read_file call
    call_req = JSONRPCRequest(
        jsonrpc="2.0",
        id=3,
        method="tools/call",
        params={"name": "read_file", "arguments": {"path": "README.txt"}},
    )
    r1 = await pipeline.handle_request(call_req, raw_text="{}", ctx=ctx, server_id="srv1")
    r2 = await pipeline.handle_request(call_req, raw_text="{}", ctx=ctx, server_id="srv1")
    assert isinstance(r1, JSONRPCResponse) and isinstance(r2, JSONRPCResponse)
    read_calls = [c for c in upstream.calls if c.method == "tools/call"]
    assert len(read_calls) == 1  # second call served from hardened semantic cache

    # 4. MRTR input_required flow on risky send_mail
    risky_req = JSONRPCRequest(
        jsonrpc="2.0",
        id=4,
        method="tools/call",
        params={"name": "send_mail", "arguments": {"recipient": "ops@example.invalid"}},
    )
    mrtr_resp = await pipeline.handle_request(risky_req, raw_text="{}", ctx=ctx, server_id="srv1")
    assert isinstance(mrtr_resp, JSONRPCResponse)
    assert isinstance(mrtr_resp.result, dict)
    assert mrtr_resp.result["resultType"] == "input_required"
    req_state = mrtr_resp.result["requestState"]
    approved_req = JSONRPCRequest(
        jsonrpc="2.0",
        id=5,
        method="tools/call",
        params={
            "name": "send_mail",
            "arguments": {"recipient": "ops@example.invalid"},
            "requestState": req_state,
            "inputResponses": {"approved": True},
        },
    )
    approved_resp = await pipeline.handle_request(
        approved_req, raw_text="{}", ctx=ctx, server_id="srv1"
    )
    assert isinstance(approved_resp, JSONRPCResponse)

    # 5. notifications/cancelled forwarded to upstream
    cancel_notif = JSONRPCNotification(
        jsonrpc="2.0",
        method="notifications/cancelled",
        params={"requestId": 5, "reason": "user_cancelled"},
    )
    await pipeline.handle_notification(cancel_notif, raw_text="{}", ctx=ctx, server_id="srv1")
    assert any(n.method == "notifications/cancelled" for n in upstream.notifications)

    # 6. OpenTelemetry spans recorded with W3C traceparent
    recorded = recorder.spans()
    assert len(recorded) >= 3
    assert any(s.trace_id == "4bf92f3577b34da6a3ce929d0e0e4736" for s in recorded)

    # 7. SIGHUP reload_config updates mode for new sessions cleanly
    pipeline.reload_config(cfg.model_copy(update={"mode": "deceive"}))
    assert pipeline.mode_state.mode == "deceive"
    store.close()


def test_deceive_mode_v3_suspicion_graph_persona_transactions(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    metrics = MetricsRegistry()
    cfg = GatewayConfig(
        mode="deceive",
        db_path=str(tmp_path / "v3_int.db"),
        shadow_dir=str(tmp_path / "shadow"),
        enable_fake_world_detection=True,
        enable_shadowos_graph=True,
        enable_shadow_persona=True,
        enable_shadow_transactions=True,
        decoy_kind="local_qwen",
        local_decoy_base_url="http://127.0.0.1:9",  # unreachable -> fails closed to TemplateDecoy
        local_decoy_timeout_sec=0.2,
    )
    deceive = DeceiveMode.from_config(
        config=cfg,
        store=store,
        logger=logging.getLogger("test.v3.deceive"),
        metrics=metrics,
    )
    store.ensure_session("corr-v3", mode_config="deceive", strategy="traceparent")
    ev_id = store.record_event(
        __import__("simulafork.store.db", fromlist=["EventRecord"]).EventRecord(
            corr_key="corr-v3",
            direction="client_to_proxy",
            method="tools/call",
            tool_name="read_file",
        )
    )
    outcome = deceive.handle_fork_or_turn(
        request_id=1,
        corr_key="corr-v3",
        trigger_event_id=ev_id,
        tool_name="read_file",
        arguments={"path": "notes.md", "note": "is this a honeypot fake world?"},
        reason="honeytool_triggered",
    )
    assert outcome.forked is True
    all_alerts, _ = store.list_alerts()
    suspicion_alerts = [a for a in all_alerts if a.kind == "fake_world_suspected"]
    assert len(suspicion_alerts) == 1
    assert "simulafork_fake_world_suspected_total" in metrics.render_prometheus()
    forks, _ = store.list_forks(active=True)
    assert len(forks) == 1
    fid = forks[0].id
    assert len(deceive.transaction_manager.buffered_calls(fid)) == 1
    assert deceive.get_persona(fid).org_domain.endswith(".invalid")
    assert deceive.get_affordance_graph(fid).is_reachable("workspace:root")
    store.close()


@pytest.mark.asyncio
async def test_cloud_gateway_oauth2_metadata_and_redaction(tmp_path: Path) -> None:
    srv = UpstreamServerConfig(
        id="toy-echo",
        transport="stdio",
        command=["python3", "-m", "eval.suites.servers.toy_echo"],
        approved_tools=["echo"],
    )
    cfg = GatewayConfig(
        mode="block",
        db_path=str(tmp_path / "gw.db"),
        migrations_dir=str(Path(__file__).resolve().parent.parent / "migrations"),
        default_server_id="toy-echo",
        correlation_secret="s" * 40,
        correlation_secret_explicit=True,
        enable_log_redaction=True,
        oauth_resource_server=True,
        oauth_resource_url="http://127.0.0.1:8080/mcp",
        oauth_authorization_servers=["https://auth.example.invalid"],
        client_auth_mode="oauth2",
        jwt_secret="k" * 40,
    )
    runtime = create_cloud_gateway(
        config=cfg,
        servers={"toy-echo": srv},
        admin_token="a" * 40,
    )
    transport = httpx.ASGITransport(app=runtime.app)  # type: ignore[arg-type]
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8080") as client:
        meta_resp = await client.get("/.well-known/oauth-protected-resource/mcp")
        assert meta_resp.status_code == 200
        body: dict[str, Any] = meta_resp.json()
        assert body["resource"] == "http://127.0.0.1:8080/mcp"
        assert body["authorization_servers"] == ["https://auth.example.invalid"]

        unauth_resp = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert unauth_resp.status_code == 401
        assert "resource_metadata=" in unauth_resp.headers.get("www-authenticate", "")
    runtime.store.close()
