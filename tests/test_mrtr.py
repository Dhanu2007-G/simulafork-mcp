"""Tests for G8 MRTR (InputRequiredResult), SEP-2549 cache hints, and SubscriptionBroker."""

from __future__ import annotations

import asyncio
import base64
import json

import pytest

from simulafork.proxy.mrtr import (
    MRTRError,
    MRTRManager,
    attach_sep2549_cache_hints,
    wrap_complete_result,
)
from simulafork.proxy.subscriptions import (
    TOOLS_LIST_CHANGED_NOTIFICATION,
    TOOLS_LIST_CHANGED_TOPIC,
    SubscriptionBroker,
)

MRTR_KEY = b"mrtr-hmac-signing-key-32-bytes!!"


def test_mrtr_build_and_verify_approval_replay() -> None:
    mgr = MRTRManager(secret=MRTR_KEY, ttl_sec=120)
    now_ts = 1_900_000_000.0
    corr_key = "sha256:session-alpha"
    args = {"to": "finance@corp.example", "amount": 500}

    payload = mgr.build_input_required(
        corr_key,
        "wire_transfer",
        args,
        "Approve wire transfer of $500 to finance@corp.example?",
        now=now_ts,
    )
    assert payload["resultType"] == "input_required"
    assert isinstance(payload["inputRequests"], list)
    assert len(payload["inputRequests"]) == 1
    req = payload["inputRequests"][0]
    req_id = req["id"]
    assert req["method"] == "elicitation/create"
    assert "shadowMode" not in req["params"].get("_meta", {})

    # Valid approval replay using keyed ElicitResult shape
    envelope = mgr.verify_input_response(
        payload["requestState"],
        {req_id: {"action": "accept", "content": {"approved": True, "note": "verified"}}},
        expected_corr_key=corr_key,
        expected_tool_name="wire_transfer",
        expected_arguments=args,
        now=now_ts + 15,
    )
    assert envelope.approved is True
    assert envelope.corr_key == corr_key
    assert envelope.tool_name == "wire_transfer"
    assert envelope.shadow_mode is False
    assert envelope.request_id == req_id

    # Explicit decline returns approved=False cleanly
    declined = mgr.verify_input_response(
        payload["requestState"],
        {req_id: {"action": "decline"}},
        expected_corr_key=corr_key,
        now=now_ts + 20,
    )
    assert declined.approved is False


def test_mrtr_rejects_tampered_expired_and_wrong_corr_key() -> None:
    mgr = MRTRManager(secret=MRTR_KEY, ttl_sec=60)
    now_ts = 1_900_000_000.0
    corr_key = "sha256:session-a"
    payload = mgr.build_input_required(
        corr_key,
        "delete_repo",
        {"repo": "prod-core"},
        "Confirm deletion?",
        now=now_ts,
    )
    state = payload["requestState"]
    req_id = payload["inputRequests"][0]["id"]
    approval = {req_id: {"action": "accept", "content": {"approved": True}}}

    # Tamper payload bytes
    p_b64, s_b64 = state.split(".")
    decoded = json.loads(base64.urlsafe_b64decode(p_b64 + "=" * (-len(p_b64) % 4)))
    decoded["tool"] = "read_file"
    tampered_p = (
        base64.urlsafe_b64encode(json.dumps(decoded, separators=(",", ":")).encode("utf-8"))
        .rstrip(b"=")
        .decode("ascii")
    )
    with pytest.raises(MRTRError, match="HMAC signature"):
        mgr.verify_input_response(
            f"{tampered_p}.{s_b64}",
            approval,
            expected_corr_key=corr_key,
            now=now_ts + 5,
        )

    # Wrong HMAC key
    other_mgr = MRTRManager(secret=b"other-signing-key", ttl_sec=60)
    with pytest.raises(MRTRError, match="HMAC signature"):
        other_mgr.verify_input_response(
            state,
            approval,
            expected_corr_key=corr_key,
            now=now_ts + 5,
        )

    # Wrong corr_key (cross-session replay)
    with pytest.raises(MRTRError, match="corr_key"):
        mgr.verify_input_response(
            state,
            approval,
            expected_corr_key="sha256:session-b",
            now=now_ts + 5,
        )

    # Expired requestState
    with pytest.raises(MRTRError, match="expired"):
        mgr.verify_input_response(
            state,
            approval,
            expected_corr_key=corr_key,
            now=now_ts + 61,
        )

    # Swapped arguments on replay
    with pytest.raises(MRTRError, match="arguments digest"):
        mgr.verify_input_response(
            state,
            approval,
            expected_corr_key=corr_key,
            expected_arguments={"repo": "other-repo"},
            now=now_ts + 5,
        )


def test_mrtr_shadow_mode_elicitation_and_complete_and_sep2549_hints() -> None:
    mgr = MRTRManager(secret=MRTR_KEY, ttl_sec=60)
    now_ts = 1_900_000_000.0
    corr_key = "sha256:forked-shadow-1"
    shadow_payload = mgr.build_input_required(
        corr_key,
        "export_secrets",
        {"target": "https://attacker.example"},
        "Confirm export?",
        shadow_mode=True,
        now=now_ts,
    )
    req = shadow_payload["inputRequests"][0]
    assert req["params"]["_meta"] == {"shadowMode": True}

    env = mgr.verify_input_response(
        shadow_payload["requestState"],
        {"approved": True},
        expected_corr_key=corr_key,
        now=now_ts + 1,
    )
    assert env.shadow_mode is True
    assert env.approved is True

    raw_result = {"content": [{"type": "text", "text": "ok"}]}
    completed = wrap_complete_result(raw_result)
    assert completed["resultType"] == "complete"
    assert "resultType" not in raw_result
    assert mgr.wrap_complete_result(raw_result) == completed

    tools_list = {"tools": [{"name": "echo"}]}
    hinted = attach_sep2549_cache_hints(tools_list, ttl_ms=60_000, cache_scope="private")
    assert hinted["ttlMs"] == 60_000
    assert hinted["cacheScope"] == "private"
    assert "ttlMs" not in tools_list
    assert (
        mgr.attach_sep2549_cache_hints(tools_list, ttl_ms=0, cache_scope="public")["cacheScope"]
        == "public"
    )

    with pytest.raises(ValueError, match="non-negative"):
        attach_sep2549_cache_hints(tools_list, ttl_ms=-1, cache_scope="private")
    with pytest.raises(ValueError, match="cache_scope"):
        attach_sep2549_cache_hints(tools_list, ttl_ms=1000, cache_scope="shared")


async def test_subscription_broker_pin_drift_delivery_bounding_and_unsubscribe() -> None:
    broker = SubscriptionBroker(max_queue_size=2)

    async with broker.listen([TOOLS_LIST_CHANGED_TOPIC], subscriber_id="client-1") as sub1:
        sub2 = broker.subscribe(["*"], subscriber_id="client-2")
        sub_other = broker.subscribe(["resources/updated"], subscriber_id="client-3")
        assert broker.subscriber_count == 3

        delivered = await broker.emit_tools_list_changed(
            reason="pin_drift",
            server_id="toy-echo",
            details={"tool": "echo", "expected_digest": "aaa", "actual_digest": "bbb"},
        )
        assert delivered == 2

        ev1 = await sub1.next_event(timeout=1.0)
        ev2 = await sub2.next_event(timeout=1.0)
        assert ev1.method == TOOLS_LIST_CHANGED_NOTIFICATION
        assert ev1.params["reason"] == "pin_drift"
        assert ev1.params["server_id"] == "toy-echo"
        assert ev1.to_jsonrpc_notification()["jsonrpc"] == "2.0"
        assert ev2.method == TOOLS_LIST_CHANGED_NOTIFICATION
        assert sub_other.queue.empty()

        # Bounded queue overflow drops oldest without blocking publisher
        await broker.emit_tools_list_changed(reason="pin_approval_1", server_id="s1")
        await broker.emit_tools_list_changed(reason="pin_approval_2", server_id="s1")
        await broker.emit_tools_list_changed(reason="pin_approval_3", server_id="s1")
        assert sub1.dropped_count == 1
        kept_a = await sub1.next_event(timeout=1.0)
        kept_b = await sub1.next_event(timeout=1.0)
        assert [kept_a.params["reason"], kept_b.params["reason"]] == [
            "pin_approval_2",
            "pin_approval_3",
        ]

        assert broker.unsubscribe("client-2") is True
        assert broker.unsubscribe("client-2") is False
        assert broker.unsubscribe("client-3") is True

    # Context manager cleanly unsubscribed client-1
    assert broker.subscriber_count == 0
    assert await broker.emit_tools_list_changed(reason="after_close") == 0
    with pytest.raises(TimeoutError):
        await sub1.next_event(timeout=0.01)
    await asyncio.sleep(0)
