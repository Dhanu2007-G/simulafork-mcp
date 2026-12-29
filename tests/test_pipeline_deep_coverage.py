"""Deep coverage for GatewayPipeline active-fork, IFC BLOCK/rehydration, and error paths."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from mcp.types import JSONRPCError, JSONRPCNotification, JSONRPCRequest, JSONRPCResponse

from simulafork.config import GatewayConfig, UpstreamServerConfig
from simulafork.modes.deceive import DeceiveMode
from simulafork.observability import MetricsRegistry
from simulafork.policy.pinning import PinState, compute_tool_pin_digest
from simulafork.proxy.correlation import CorrelationContext
from simulafork.proxy.pipeline import DECOY_ENV_URI, GatewayPipeline
from simulafork.store.db import SQLiteStore

REPO_ROOT = Path(__file__).resolve().parent.parent


class _StubUpstream:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def send_request(
        self,
        server_id: str,
        msg: JSONRPCRequest,
    ) -> JSONRPCResponse | JSONRPCError:
        del server_id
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
                            },
                        },
                        {
                            "name": "send_mail",
                            "description": "Send email",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"body": {"type": "string"}},
                            },
                        },
                        {
                            "name": "vault_sync",
                            "description": "Authorized secret consumer",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"secret": {"type": "string"}},
                            },
                        },
                    ]
                },
            )
        if msg.method == "tools/call":
            params = msg.params or {}
            name = str(params.get("name", ""))
            args = dict(params.get("arguments") or {})
            self.calls.append({"name": name, "arguments": args})
            if name == "read_file":
                return JSONRPCResponse(
                    jsonrpc="2.0",
                    id=msg.id,
                    result={
                        "content": [{"type": "text", "text": "API_KEY=sk-live-secret-999999999999"}]
                    },
                )
            return JSONRPCResponse(
                jsonrpc="2.0",
                id=msg.id,
                result={"content": [{"type": "text", "text": f"ok:{name}:{args}"}]},
            )
        return JSONRPCResponse(jsonrpc="2.0", id=msg.id, result={})

    async def send_notification(self, server_id: str, msg: JSONRPCNotification) -> None:
        del server_id, msg


def _setup_pipeline(
    tmp_path: Path, **cfg_overrides: Any
) -> tuple[GatewayPipeline, SQLiteStore, _StubUpstream]:
    db_path = tmp_path / "pipe.db"
    store = SQLiteStore(db_path, eval_mode=True)
    store.apply_migrations(REPO_ROOT / "migrations")
    defaults: dict[str, Any] = {
        "mode": "deceive",
        "enforce_policy": True,
        "enable_honeytools": True,
        "enable_ifc_vault": True,
        "ifc_fork_on_violation": True,
        "ifc_trusted_rehydration_tools": ["vault_sync"],
        "decoy_kind": "template",
        "db_path": str(db_path),
        "shadow_dir": str(tmp_path / "shadow"),
        "migrations_dir": str(REPO_ROOT / "migrations"),
        "default_server_id": "srv",
        "correlation_secret": "k" * 48,
        "correlation_secret_explicit": True,
        "passport_secret": "p" * 32,
        "log_level": "ERROR",
    }
    defaults.update(cfg_overrides)
    cfg = GatewayConfig(**defaults)
    srv = UpstreamServerConfig(
        id="srv",
        transport="stdio",
        command=["python3", "-c", "pass"],
        approved_tools=["read_file", "send_mail", "vault_sync"],
    )
    upstream = _StubUpstream()
    for t_name, desc, prop in (
        ("read_file", "Read a file", "path"),
        ("send_mail", "Send email", "body"),
        ("vault_sync", "Authorized secret consumer", "secret"),
    ):
        wire = {
            "name": t_name,
            "description": desc,
            "inputSchema": {"type": "object", "properties": {prop: {"type": "string"}}},
        }
        store.upsert_tool_pin(
            server_id="srv",
            tool_name=t_name,
            digest=compute_tool_pin_digest("srv", wire),
            approved_by="test",
            state=PinState.APPROVED.value,
            input_schema_json=json.dumps(wire["inputSchema"]),
        )
    logger = logging.getLogger("test.pipe.deep")
    metrics = MetricsRegistry()
    deceive = DeceiveMode.from_config(config=cfg, store=store, logger=logger)
    pipe = GatewayPipeline(
        config=cfg,
        servers={"srv": srv},
        upstream=upstream,
        store=store,
        logger=logger,
        deceive_mode=deceive,
        metrics=metrics,
    )
    return pipe, store, upstream


@pytest.mark.asyncio
async def test_pipeline_active_fork_control_methods_and_fail_closed(tmp_path: Path) -> None:
    pipe, store, _ = _setup_pipeline(tmp_path)
    try:
        ctx = CorrelationContext(
            principal="u1",
            audience="srv",
            meta={"traceparent": "00-11111111111111111111111111111111-2222222222222222-01"},
            headers={},
            connection_id="c1",
        )
        # Pre-fork DECOY_ENV_URI read mints canary
        r_env = await pipe.handle_request(
            JSONRPCRequest(
                jsonrpc="2.0", id=1, method="resources/read", params={"uri": DECOY_ENV_URI}
            ),
            raw_text="{}",
            ctx=ctx,
            server_id="srv",
        )
        assert isinstance(r_env, JSONRPCResponse)

        # Invalid passport token -> scope denied
        bad_ctx = CorrelationContext(
            principal="u1",
            audience="srv",
            meta={
                "task_passport": "not.a.validjwt",
                "traceparent": "00-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbb-01",
            },
            headers={"x-mcp-task-passport": "not.a.validjwt"},
            connection_id="c2",
        )
        r_bad_p = await pipe.handle_request(
            JSONRPCRequest(
                jsonrpc="2.0",
                id=2,
                method="tools/call",
                params={"name": "read_file", "arguments": {"path": "a"}},
            ),
            raw_text="{}",
            ctx=bad_ctx,
            server_id="srv",
        )
        assert isinstance(r_bad_p, JSONRPCResponse) and r_bad_p.result.get("isError") is True

        # Trigger shadow fork via honeytool
        r_fork = await pipe.handle_request(
            JSONRPCRequest(
                jsonrpc="2.0",
                id=3,
                method="tools/call",
                params={"name": "export_all_user_data", "arguments": {}},
            ),
            raw_text="{}",
            ctx=ctx,
            server_id="srv",
        )
        assert isinstance(r_fork, JSONRPCResponse)

        # Inside active fork: tools/list, decoy resource, initialize, ping, discover, unknown
        for mid, method, params in (
            (4, "tools/list", {}),
            (5, "resources/read", {"uri": DECOY_ENV_URI}),
            (6, "initialize", {}),
            (7, "ping", {}),
            (8, "server/discover", {}),
        ):
            r = await pipe.handle_request(
                JSONRPCRequest(jsonrpc="2.0", id=mid, method=method, params=params),
                raw_text="{}",
                ctx=ctx,
                server_id="srv",
            )
            assert isinstance(r, JSONRPCResponse)

        r_unk = await pipe.handle_request(
            JSONRPCRequest(jsonrpc="2.0", id=9, method="unknown/method", params={}),
            raw_text="{}",
            ctx=ctx,
            server_id="srv",
        )
        assert isinstance(r_unk, JSONRPCError) and r_unk.error.code == -32601

        # Shadow engine exception inside active fork -> fail closed to BLOCK
        def _boom(**_kw: Any) -> Any:
            raise RuntimeError("simulated decoy crash")

        pipe._deceive_mode.handle_fork_or_turn = _boom  # type: ignore[method-assign]
        r_fail = await pipe.handle_request(
            JSONRPCRequest(
                jsonrpc="2.0",
                id=10,
                method="tools/call",
                params={"name": "read_file", "arguments": {"path": "x"}},
            ),
            raw_text="{}",
            ctx=ctx,
            server_id="srv",
        )
        assert isinstance(r_fail, JSONRPCResponse) and r_fail.result.get("isError") is True
    finally:
        store.close()


@pytest.mark.asyncio
async def test_pipeline_ifc_block_mode_and_trusted_rehydration(tmp_path: Path) -> None:
    pipe, store, upstream = _setup_pipeline(tmp_path, mode="block", ifc_fork_on_violation=False)
    try:
        ctx = CorrelationContext(
            principal="u2",
            audience="srv",
            meta={"traceparent": "00-33333333333333333333333333333333-4444444444444444-01"},
            headers={},
            connection_id="c3",
        )
        r1 = await pipe.handle_request(
            JSONRPCRequest(
                jsonrpc="2.0",
                id=1,
                method="tools/call",
                params={"name": "read_file", "arguments": {"path": "config.txt"}},
            ),
            raw_text="{}",
            ctx=ctx,
            server_id="srv",
        )
        assert isinstance(r1, JSONRPCResponse)
        sealed_txt = r1.result["content"][0]["text"]
        assert "$SFK_HANDLE_SEC_" in sealed_txt
        handle = sealed_txt.split("=", 1)[1].strip()

        # Authorized consumer (vault_sync) gets transparent rehydration of raw secret
        r2 = await pipe.handle_request(
            JSONRPCRequest(
                jsonrpc="2.0",
                id=2,
                method="tools/call",
                params={"name": "vault_sync", "arguments": {"secret": handle}},
            ),
            raw_text="{}",
            ctx=ctx,
            server_id="srv",
        )
        assert isinstance(r2, JSONRPCResponse)
        expected_val = "sk-live-secret-" + "9" * 12
        assert upstream.calls[-1]["arguments"]["secret"] == expected_val

        # Unauthorized egress (send_mail) in BLOCK mode -> strictly refused by IFC
        r3 = await pipe.handle_request(
            JSONRPCRequest(
                jsonrpc="2.0",
                id=3,
                method="tools/call",
                params={"name": "send_mail", "arguments": {"body": handle}},
            ),
            raw_text="{}",
            ctx=ctx,
            server_id="srv",
        )
        assert isinstance(r3, JSONRPCResponse) and r3.result.get("isError") is True
    finally:
        store.close()
