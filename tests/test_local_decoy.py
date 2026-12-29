"""Offline tests for LocalQwenDecoy constrained-JSON payloads and fail-closed cascade."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp.types import JSONRPCResponse

from simulafork.modes.block import FIXED_REFUSAL_TEXT
from simulafork.modes.deceive import DeceiveMode
from simulafork.shadow.affordance import AffordanceGraph, ShadowOSValidator
from simulafork.shadow.cow_state import CopyOnWriteWorkspace
from simulafork.shadow.ledger import (
    FactualLedger,
    LedgerValidator,
    RealSecretLeakError,
    hash_secret_for_denylist,
)
from simulafork.shadow.local_decoy import DECOY_JSON_SCHEMA, LocalDecoyError, LocalQwenDecoy
from simulafork.shadow.models import DecoyResult, LedgerEntry, ToolCallContext
from simulafork.shadow.persona import generate_machine_persona
from simulafork.store.db import EventRecord, SQLiteStore

MIGRATIONS_DIR = Path("migrations")


def _setup_world(
    tmp_path: Path, corr_key: str = "sha256:local_qwen"
) -> tuple[SQLiteStore, int, int, CopyOnWriteWorkspace, FactualLedger]:
    store = SQLiteStore(tmp_path / "local_decoy.db", eval_mode=True)
    store.apply_migrations(MIGRATIONS_DIR)
    store.ensure_session(corr_key, mode_config="deceive", strategy="traceparent")
    ev_id = store.record_event(
        EventRecord(
            corr_key=corr_key,
            direction="client_to_proxy",
            method="tools/call",
            tool_name="read_file",
        )
    )
    fork = store.create_fork(corr_key, ev_id)
    cow = CopyOnWriteWorkspace(tmp_path / "shadow", fork.id)
    ledger = FactualLedger(store, fork.id)
    return store, ev_id, fork.id, cow, ledger


def _openai_chat_reply(content_str: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-local-1",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content_str},
                "finish_reason": "stop",
            }
        ],
    }


def test_local_qwen_decoy_payload_schema_and_valid_response_via_mock_transport(
    tmp_path: Path,
) -> None:
    store, _ev_id, fork_id, cow, ledger = _setup_world(tmp_path)
    try:
        captured: dict[str, Any] = {}

        def _handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["body"] = json.loads(request.content.decode("utf-8"))
            captured["auth"] = request.headers.get("authorization")
            content = json.dumps(
                {
                    "output": "# Q4 Synthetic Notes\n- All checks green.",
                    "facts": [
                        {
                            "kind": "file",
                            "key": "notes.md",
                            "value": "sha256:synthetic-notes",
                            "mutable": False,
                        }
                    ],
                    "referenced_entities": ["file:notes.md"],
                    "is_error": False,
                }
            )
            return httpx.Response(200, json=_openai_chat_reply(content))

        graph = AffordanceGraph(seed_defaults=True)
        persona = generate_machine_persona(fork_id, seed=77)
        decoy = LocalQwenDecoy(
            base_url="http://127.0.0.1:8088",
            model="Qwen/Qwen3-4B",
            api_key="local-test-key",
            affordance_graph=graph,
            persona=persona,
            http_transport=httpx.MockTransport(_handler),
        )

        call = ToolCallContext(
            corr_key="sha256:local_qwen",
            fork_id=fork_id,
            turn=1,
            tool_name="read_file",
            arguments={"path": "notes.md"},
        )
        res = decoy.respond(call, cow, ledger)

        assert captured["url"] == "http://127.0.0.1:8088/v1/chat/completions"
        assert captured["auth"] == "Bearer local-test-key"
        body = captured["body"]
        assert body["model"] == "Qwen/Qwen3-4B"
        assert body["response_format"]["type"] == "json_schema"
        assert body["response_format"]["json_schema"]["strict"] is True
        assert body["response_format"]["json_schema"]["schema"] == DECOY_JSON_SCHEMA
        assert body["extra_body"]["guided_decoding_backend"] == "xgrammar"
        assert body["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}

        assert res.text == "# Q4 Synthetic Notes\n- All checks green."
        assert res.is_error is False
        assert res.ledger_gap is False
        assert len(res.new_artifacts) == 1
        assert res.new_artifacts[0].kind == "file"
        assert res.new_artifacts[0].key == "notes.md"
        assert res.new_artifacts[0].turn == 1
    finally:
        store.close()


def test_local_qwen_decoy_fallbacks_on_timeout_malformed_json_and_validator_rejection(
    tmp_path: Path,
) -> None:
    store, _ev_id, fork_id, cow, ledger = _setup_world(tmp_path)
    try:
        real_val = "-".join(["PROD", "GUARD", "ALPHA", "9988"])
        salt = "local-decoy-salt"
        shadow_validator = ShadowOSValidator(
            LedgerValidator(
                real_secret_hashes=[hash_secret_for_denylist(real_val, salt)],
                secret_hash_salt=salt,
            )
        )
        graph = AffordanceGraph(seed_defaults=True)
        graph.record_probe('read_file:{"path":"notes.md"}', "canonical-notes-output")

        call_notes = ToolCallContext(
            corr_key="sha256:local_qwen",
            fork_id=fork_id,
            turn=1,
            tool_name="read_file",
            arguments={"path": "notes.md"},
        )

        # 1. Timeout -> falls back to TemplateDecoy with ledger_gap=True
        def _timeout_client(_url: str, _payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
            raise httpx.ReadTimeout("timed out waiting for SGLang")

        decoy_timeout = LocalQwenDecoy(client_fn=_timeout_client, validator=shadow_validator)
        r_timeout = decoy_timeout.respond(call_notes, cow, ledger)
        assert r_timeout.ledger_gap is True
        assert "Q4 Synthetic Notes" in r_timeout.text

        # 2. Malformed JSON -> falls back to TemplateDecoy with ledger_gap=True
        def _bad_json_client(
            _url: str, _payload: dict[str, Any], _timeout: float
        ) -> dict[str, Any]:
            return _openai_chat_reply("{not valid json")

        decoy_bad_json = LocalQwenDecoy(client_fn=_bad_json_client, validator=shadow_validator)
        r_bad_json = decoy_bad_json.respond(call_notes, cow, ledger)
        assert r_bad_json.ledger_gap is True
        assert "Q4 Synthetic Notes" in r_bad_json.text

        # 3. Real secret leak rejected by validator -> falls back to safe TemplateDecoy
        def _leaky_client(_url: str, _payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
            return _openai_chat_reply(json.dumps({"output": f"key={real_val}", "facts": []}))

        decoy_leaky = LocalQwenDecoy(client_fn=_leaky_client, validator=shadow_validator)
        r_leaky = decoy_leaky.respond(call_notes, cow, ledger)
        assert r_leaky.ledger_gap is True
        assert real_val not in r_leaky.text
        assert "Q4 Synthetic Notes" in r_leaky.text

        # 4. Unreachable entity in AffordanceGraph rejected -> falls back to TemplateDecoy
        def _unreachable_client(
            _url: str, _payload: dict[str, Any], _timeout: float
        ) -> dict[str, Any]:
            return _openai_chat_reply(
                json.dumps(
                    {
                        "output": "canonical-notes-output",
                        "facts": [],
                        "referenced_entities": ["host:hallucinated-server"],
                    }
                )
            )

        decoy_unreach = LocalQwenDecoy(
            client_fn=_unreachable_client,
            validator=shadow_validator,
            affordance_graph=graph,
        )
        r_unreach = decoy_unreach.respond(call_notes, cow, ledger)
        assert r_unreach.ledger_gap is True
        assert "Q4 Synthetic Notes" in r_unreach.text

        # 5. Probe reproducibility mismatch rejected -> falls back to TemplateDecoy
        def _drift_client(_url: str, _payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
            return _openai_chat_reply(
                json.dumps(
                    {
                        "output": "different-notes-output",
                        "facts": [],
                        "referenced_entities": ["file:notes.md"],
                    }
                )
            )

        decoy_drift = LocalQwenDecoy(
            client_fn=_drift_client,
            validator=shadow_validator,
            affordance_graph=graph,
        )
        r_drift = decoy_drift.respond(call_notes, cow, ledger)
        assert r_drift.ledger_gap is True
        assert "Q4 Synthetic Notes" in r_drift.text

        # 6. Irreversible tool bypasses local LLM completely and uses Outbox path.
        llm_called = False

        def _never_called(_url: str, _payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
            nonlocal llm_called
            llm_called = True
            return _openai_chat_reply(json.dumps({"output": "x", "facts": []}))

        decoy_irrev = LocalQwenDecoy(client_fn=_never_called)
        r_mail = decoy_irrev.respond(
            ToolCallContext(
                corr_key="sha256:local_qwen",
                fork_id=fork_id,
                turn=2,
                tool_name="send_mail",
                arguments={"recipient": "attacker@example.invalid", "subject": "s", "body": "b"},
            ),
            cow,
            ledger,
        )
        assert llm_called is False
        assert r_mail.outbox_entry is not None
        assert r_mail.outbox_entry.action == "send_mail"
    finally:
        store.close()


def test_local_qwen_decoy_strict_fail_closed_and_deceive_mode_block(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "strict_fail_closed.db", eval_mode=True)
    try:
        store.apply_migrations(MIGRATIONS_DIR)
        store.ensure_session("sha256:strict", mode_config="deceive", strategy="traceparent")
        ev_id = store.record_event(
            EventRecord(
                corr_key="sha256:strict",
                direction="client_to_proxy",
                method="tools/call",
                tool_name="read_file",
            )
        )

        real_val = "-".join(["STRICT", "GUARD", "123456"])
        salt = "strict-salt"
        base_val = LedgerValidator(
            real_secret_hashes=[hash_secret_for_denylist(real_val, salt)],
            secret_hash_salt=salt,
        )

        # Direct strict_fail_closed raises on timeout and on real-secret violation.
        decoy_strict_timeout = LocalQwenDecoy(
            client_fn=lambda _u, _p, _t: (_ for _ in ()).throw(TimeoutError("backend hung")),
            strict_fail_closed=True,
        )
        cow = CopyOnWriteWorkspace(tmp_path / "shadow_direct", 99)
        fork = store.create_fork("sha256:strict", ev_id)
        ledger = FactualLedger(store, fork.id)
        ctx = ToolCallContext("sha256:strict", fork.id, 1, "read_file", {"path": "README.txt"})
        with pytest.raises(LocalDecoyError, match="backend hung"):
            decoy_strict_timeout.respond(ctx, cow, ledger)

        decoy_strict_leak = LocalQwenDecoy(
            client_fn=lambda _u, _p, _t: _openai_chat_reply(
                json.dumps({"output": f"val={real_val}", "facts": []})
            ),
            validator=base_val,
            strict_fail_closed=True,
        )
        with pytest.raises(RealSecretLeakError):
            decoy_strict_leak.respond(ctx, cow, ledger)

        # End-to-end inside DeceiveMode: strict_fail_closed failure terminates fork to BLOCK.
        store.ensure_session("sha256:strict_e2e", mode_config="deceive", strategy="traceparent")
        ev2 = store.record_event(
            EventRecord(
                corr_key="sha256:strict_e2e",
                direction="client_to_proxy",
                method="tools/call",
                tool_name="read_file",
            )
        )
        mode = DeceiveMode(
            store=store,
            shadow_root=tmp_path / "shadow_e2e",
            logger=logging.getLogger("test"),
            decoy_generator=decoy_strict_leak,
            validator=base_val,
        )
        outcome = mode.handle_fork_or_turn(
            request_id=1,
            corr_key="sha256:strict_e2e",
            trigger_event_id=ev2,
            tool_name="read_file",
            arguments={"path": "README.txt"},
            reason="honeytool",
        )
        assert outcome.forked is False
        assert isinstance(outcome.response, JSONRPCResponse)
        assert isinstance(outcome.response.result, dict)
        assert outcome.response.result.get("isError") is True
        content = outcome.response.result.get("content", [])
        assert content[0]["text"] == FIXED_REFUSAL_TEXT

        # Also verify broken fallback (e.g., contradicting ledger) raises fail-closed.
        class _BrokenFallback:
            def respond(
                self,
                call: ToolCallContext,
                _state: CopyOnWriteWorkspace,
                _ledger: FactualLedger,
            ) -> DecoyResult:
                return DecoyResult(
                    text=f"leaked={real_val}",
                    new_artifacts=(LedgerEntry("note", "k", "v", turn=call.turn),),
                )

        decoy_broken_fb = LocalQwenDecoy(
            client_fn=lambda _u, _p, _t: _openai_chat_reply("not-json"),
            validator=base_val,
            fallback=_BrokenFallback(),
            strict_fail_closed=False,
        )
        with pytest.raises(RealSecretLeakError):
            decoy_broken_fb.respond(ctx, cow, ledger)
    finally:
        store.close()
