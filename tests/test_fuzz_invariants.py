"""Property-based Hypothesis security invariant fuzz tests for SimulaFork MCP."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st
from mcp.shared.inbound import (
    InboundLadderRejection,
    classify_inbound_request,
)

from simulafork.policy.pinning import compute_tool_pin_digest
from simulafork.policy.secrets import scan_arguments_for_secrets
from simulafork.shadow.ledger import (
    FactualLedger,
    LedgerContradictionError,
    LedgerValidator,
    RealSecretLeakError,
    hash_secret_for_denylist,
)
from simulafork.shadow.models import DecoyResult, LedgerEntry
from simulafork.store.base import EventRecord
from simulafork.store.db import SQLiteStore

_INVISIBLE_CHARS = (
    "\u200b",
    "\u200c",
    "\u200d",
    "\u200e",
    "\u200f",
    "\u202a",
    "\u202b",
    "\u202c",
    "\u202d",
    "\u202e",
    "\u2060",
    "\ufeff",
    "\U000e0001",
    "\U000e0041",
)

_json_scalar = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-10_000, max_value=10_000),
    st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=24),
)

_json_value = st.recursive(
    _json_scalar,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(
            st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_", min_size=1, max_size=10),
            children,
            max_size=5,
        ),
    ),
    max_leaves=8,
)


def _permute_dict(obj: Any, reverse: bool) -> Any:
    if isinstance(obj, dict):
        items = list(obj.items())
        if reverse:
            items.reverse()
        return {k: _permute_dict(v, reverse) for k, v in items}
    if isinstance(obj, list):
        return [_permute_dict(x, reverse) for x in obj]
    return obj


@settings(max_examples=120, deadline=None, derandomize=True)
@given(
    server_id=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=16),
    tool_name=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_", min_size=1, max_size=20),
    description=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=60),
    extra_props=st.dictionaries(
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8),
        _json_value,
        max_size=4,
    ),
    annotation_val=st.booleans(),
)
def test_fuzz_rfc8785_jcs_pin_invariance_and_sensitivity(
    server_id: str,
    tool_name: str,
    description: str,
    extra_props: dict[str, Any],
    annotation_val: bool,
) -> None:
    tool_a: dict[str, Any] = {
        "name": tool_name,
        "description": description,
        "inputSchema": {"type": "object", "properties": extra_props},
        "annotations": {"readOnlyHint": annotation_val},
    }
    tool_b = _permute_dict(tool_a, reverse=True)

    digest_a = compute_tool_pin_digest(server_id, tool_a)
    digest_b = compute_tool_pin_digest(server_id, tool_b)
    assert digest_a.startswith("sha256:")
    assert len(digest_a) == len("sha256:") + 64
    assert digest_a == digest_b

    assert compute_tool_pin_digest(server_id, {**tool_a, "name": tool_name + "x"}) != digest_a
    assert (
        compute_tool_pin_digest(server_id, {**tool_a, "description": description + "!"}) != digest_a
    )
    assert (
        compute_tool_pin_digest(
            server_id, {**tool_a, "annotations": {"readOnlyHint": not annotation_val}}
        )
        != digest_a
    )


@settings(max_examples=120, deadline=None, derandomize=True)
@given(
    prefix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", max_size=12),
    suffix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", max_size=12),
    injections=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=40),
            st.sampled_from(_INVISIBLE_CHARS),
        ),
        min_size=0,
        max_size=10,
    ),
)
def test_fuzz_unicode_smuggling_cannot_evade_canary_scan(
    prefix: str,
    suffix: str,
    injections: list[tuple[int, str]],
) -> None:
    canary = "SFK-CANARY-FUZZ-92817"
    chars = list(canary)
    for idx, ch in injections:
        pos = idx % (len(chars) + 1)
        chars.insert(pos, ch)
    smuggled = prefix + "".join(chars) + suffix
    result = scan_arguments_for_secrets({"payload": smuggled}, canaries=(canary,))
    assert result.blocked, f"Smuggled canary evaded scanner: {smuggled!r}"


@settings(max_examples=80, deadline=None, derandomize=True)
@given(
    fact_key=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_:/.-", min_size=1, max_size=16),
    committed_val=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=2, max_size=20
    ),
    proposed_val=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=2, max_size=20),
    leak_secret=st.booleans(),
)
def test_fuzz_shadowos_ledger_validator_rejects_contradictions_and_leaks(
    fact_key: str,
    committed_val: str,
    proposed_val: str,
    leak_secret: bool,
) -> None:
    sentinel = "REAL-PROD-SENTINEL-FUZZ-4410"
    salt = "fuzz-salt-2026"
    validator = LedgerValidator(
        real_secret_hashes=(hash_secret_for_denylist(sentinel, salt),),
        secret_hash_salt=salt,
    )
    with tempfile.TemporaryDirectory() as td:
        store = SQLiteStore(Path(td) / "fuzz.db", eval_mode=True)
        store.apply_migrations("migrations")
        try:
            store.ensure_session("fuzz-ck", mode_config="deceive", strategy="traceparent")
            ev_id = store.record_event(
                EventRecord(
                    corr_key="fuzz-ck",
                    direction="client_to_proxy",
                    method="tools/call",
                    tool_name="dump",
                )
            )
            fork = store.create_fork("fuzz-ck", ev_id)
            ledger = FactualLedger(store, fork.id)
            ledger.commit(
                [
                    LedgerEntry(
                        kind="credential",
                        key=fact_key,
                        value=committed_val,
                        turn=1,
                        mutable=False,
                    )
                ]
            )

            if leak_secret:
                try:
                    validator.validate_and_commit(
                        ledger,
                        DecoyResult(text=f"leaked value={sentinel}", is_error=False),
                        turn=2,
                    )
                except RealSecretLeakError:
                    return
                raise AssertionError("Real secret leak escaped LedgerValidator!")

            entry = LedgerEntry(
                kind="credential",
                key=fact_key,
                value=proposed_val,
                turn=2,
                mutable=False,
            )
            if proposed_val != committed_val:
                try:
                    validator.validate_and_commit(
                        ledger,
                        DecoyResult(
                            text=json.dumps({"value": proposed_val}),
                            is_error=False,
                            new_artifacts=(entry,),
                        ),
                        turn=2,
                    )
                except LedgerContradictionError:
                    return
                raise AssertionError("Ledger contradiction escaped LedgerValidator!")
            else:
                validator.validate_and_commit(
                    ledger,
                    DecoyResult(
                        text=json.dumps({"value": proposed_val}),
                        is_error=False,
                        new_artifacts=(entry,),
                    ),
                    turn=2,
                )
        finally:
            store.close()


@settings(max_examples=80, deadline=None, derandomize=True)
@given(
    hdr_method=st.sampled_from(["tools/call", "tools/list", "resources/read", "bogus/method"]),
    hdr_name=st.sampled_from(["echo", "other_tool", "add"]),
)
def test_fuzz_header_to_body_parity_returns_32020_on_mismatch(
    hdr_method: str,
    hdr_name: str,
) -> None:
    decoded = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "echo",
            "arguments": {"text": "hi"},
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientInfo": {"name": "fuzz", "version": "1.0"},
                "io.modelcontextprotocol/clientCapabilities": {},
            },
        },
    }
    headers = {
        "mcp-protocol-version": "2026-07-28",
        "mcp-method": hdr_method,
        "mcp-name": hdr_name,
    }
    verdict = classify_inbound_request(decoded, headers=headers)
    mismatch = (hdr_method != "tools/call") or (hdr_name != "echo")
    if mismatch:
        assert isinstance(verdict, InboundLadderRejection)
        assert verdict.code == -32020
    else:
        assert not isinstance(verdict, InboundLadderRejection)
