"""Multi-Round-Trip Request (MRTR) approvals and SEP-2549 cache hints.

[VERIFY] Wire-format note for MCP 2026-07-28 conformance:
- Exact wire field names (`resultType`, `inputRequests`, `requestState`,
  `inputResponses`, and SEP-2549 `ttlMs` / `cacheScope`) must be checked against
  the upstream MCP 2026-07-28 conformance test suite before freezing wire schemas.
- Specifically, verify whether `inputRequests` is serialized as an ordered list
  of request objects (as produced here) or as a request-id-keyed object map as
  typed in ``mcp-types`` 2.3.0 (`InputRequiredResult.inputRequests`).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

CacheScope = Literal["private", "public"]
_VALID_CACHE_SCOPES: frozenset[str] = frozenset({"private", "public"})


class MRTRError(ValueError):
    """Raised when an MRTR requestState or inputResponses payload fails verification."""


@dataclass(frozen=True, slots=True)
class InputRequestSpec:
    """Single elicitation / approval request embedded inside ``InputRequiredPayload``."""

    request_id: str
    method: str
    prompt: str
    requested_schema: dict[str, Any]
    shadow_mode: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize to an MCP MRTR input request entry."""
        entry: dict[str, Any] = {
            "id": self.request_id,
            "method": self.method,
            "params": {
                "mode": "form",
                "message": self.prompt,
                "requestedSchema": dict(self.requested_schema),
            },
        }
        if self.shadow_mode:
            entry["params"]["_meta"] = {"shadowMode": True}
        return entry


@dataclass(frozen=True, slots=True)
class InputRequiredPayload:
    """MRTR ``input_required`` response payload."""

    input_requests: tuple[InputRequestSpec, ...]
    request_state: str
    result_type: Literal["input_required"] = "input_required"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the wire dictionary returned on ``tools/call``."""
        return {
            "resultType": self.result_type,
            "inputRequests": [req.to_dict() for req in self.input_requests],
            "requestState": self.request_state,
        }


@dataclass(frozen=True, slots=True)
class RequestStateEnvelope:
    """Verified, tamper-evident MRTR request state and decoded user decision."""

    state_id: str
    request_id: str
    corr_key: str
    tool_name: str
    arguments_digest: str
    issued_at: float
    expires_at: float
    shadow_mode: bool = False
    approved: bool = False
    response_data: Mapping[str, Any] = field(default_factory=dict)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    if not segment:
        raise MRTRError("Empty base64url segment in requestState.")
    padding = "=" * (-len(segment) % 4)
    try:
        return base64.urlsafe_b64decode(segment + padding)
    except (ValueError, TypeError) as exc:
        raise MRTRError(f"Invalid base64url encoding in requestState: {exc}") from exc


def _canonical_args_digest(arguments: Mapping[str, Any]) -> str:
    canonical = json.dumps(dict(arguments), separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _extract_approval_decision(
    input_responses: Mapping[str, Any],
    request_id: str,
) -> tuple[bool, dict[str, Any]]:
    """Extract a boolean approval decision from keyed or flat ``inputResponses``."""
    entry_raw: Any
    if request_id in input_responses:
        entry_raw = input_responses[request_id]
    elif any(key in input_responses for key in ("action", "approved", "content")):
        entry_raw = input_responses
    else:
        raise MRTRError(f"Missing response for input request '{request_id}'.")

    if not isinstance(entry_raw, Mapping):
        raise MRTRError("Input response entry must be a mapping.")

    entry = dict(entry_raw)
    action = entry.get("action")
    if action is not None:
        if not isinstance(action, str):
            raise MRTRError("Input response 'action' must be a string.")
        action_norm = action.strip().lower()
        if action_norm in {"decline", "cancel", "reject", "deny"}:
            return False, entry
        if action_norm != "accept":
            raise MRTRError(f"Unsupported input response action: '{action}'.")

    content = entry.get("content")
    if isinstance(content, Mapping) and "approved" in content:
        approved_val = content["approved"]
        if not isinstance(approved_val, bool):
            raise MRTRError("Input response 'content.approved' must be a boolean.")
        return approved_val, entry

    if "approved" in entry:
        approved_val = entry["approved"]
        if not isinstance(approved_val, bool):
            raise MRTRError("Input response 'approved' must be a boolean.")
        return approved_val, entry

    if isinstance(action, str) and action.strip().lower() == "accept":
        return True, entry

    raise MRTRError("Input response did not specify an approval decision.")


def wrap_complete_result(result: dict[str, Any]) -> dict[str, Any]:
    """Attach ``resultType: 'complete'`` to a completed MCP result object."""
    wrapped = dict(result)
    wrapped["resultType"] = "complete"
    return wrapped


def attach_sep2549_cache_hints(
    result: dict[str, Any],
    *,
    ttl_ms: int,
    cache_scope: str,
) -> dict[str, Any]:
    """Attach SEP-2549 ``ttlMs`` and ``cacheScope`` metadata to a cacheable MCP result."""
    if isinstance(ttl_ms, bool) or ttl_ms < 0:
        raise ValueError("ttl_ms must be a non-negative integer.")
    if cache_scope not in _VALID_CACHE_SCOPES:
        raise ValueError(f"cache_scope must be one of {sorted(_VALID_CACHE_SCOPES)}.")
    annotated = dict(result)
    annotated["ttlMs"] = ttl_ms
    annotated["cacheScope"] = cache_scope
    return annotated


class MRTRManager:
    """Issues and verifies HMAC-bound MRTR ``InputRequiredResult`` envelopes."""

    def __init__(self, secret: bytes, ttl_sec: int = 300, max_consumed_cache: int = 4096) -> None:
        if not secret:
            raise ValueError("MRTR HMAC secret must be non-empty.")
        if ttl_sec <= 0:
            raise ValueError("MRTR ttl_sec must be positive.")
        self._secret = bytes(secret)
        self._ttl_sec = ttl_sec
        self._max_consumed_cache = max(16, int(max_consumed_cache))
        self._consumed_state_ids: OrderedDict[str, float] = OrderedDict()

    def _prune_consumed(self, now: float) -> None:
        expired = [sid for sid, exp in self._consumed_state_ids.items() if now >= exp]
        for sid in expired:
            self._consumed_state_ids.pop(sid, None)

    def _sign_state(self, state_payload: Mapping[str, Any]) -> str:
        raw = json.dumps(state_payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        payload_b64 = _b64url_encode(raw)
        mac = hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
        return f"{payload_b64}.{_b64url_encode(mac)}"

    def build_input_required(
        self,
        corr_key: str,
        tool_name: str,
        arguments: Mapping[str, Any],
        prompt: str,
        *,
        shadow_mode: bool = False,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Build an ``input_required`` payload with an HMAC-signed ``requestState``."""
        if not corr_key.strip():
            raise ValueError("corr_key must be non-empty.")
        if not tool_name.strip():
            raise ValueError("tool_name must be non-empty.")
        if not prompt.strip():
            raise ValueError("prompt must be non-empty.")

        issued_at = time.time() if now is None else now
        expires_at = issued_at + float(self._ttl_sec)
        state_id = f"mrtr-{secrets.token_hex(12)}"
        request_id = f"elicit-{secrets.token_hex(8)}"
        args_digest = _canonical_args_digest(arguments)

        state_obj: dict[str, Any] = {
            "v": 1,
            "sid": state_id,
            "rid": request_id,
            "ck": corr_key,
            "tool": tool_name,
            "ad": args_digest,
            "iat": issued_at,
            "exp": expires_at,
            "sh": shadow_mode,
        }
        request_state = self._sign_state(state_obj)

        approval_schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "approved": {
                    "type": "boolean",
                    "description": f"Approve execution of tool '{tool_name}'.",
                },
                "note": {
                    "type": "string",
                    "description": "Optional reviewer rationale.",
                },
            },
            "required": ["approved"],
        }
        req_spec = InputRequestSpec(
            request_id=request_id,
            method="elicitation/create",
            prompt=prompt,
            requested_schema=approval_schema,
            shadow_mode=shadow_mode,
        )
        payload = InputRequiredPayload(
            input_requests=(req_spec,),
            request_state=request_state,
        )
        return payload.to_dict()

    def verify_input_response(
        self,
        request_state: str,
        input_responses: Mapping[str, Any],
        *,
        expected_corr_key: str,
        expected_tool_name: str | None = None,
        expected_arguments: Mapping[str, Any] | None = None,
        now: float | None = None,
        consume: bool = False,
    ) -> RequestStateEnvelope:
        """Verify HMAC integrity, ``corr_key`` binding, expiry, and approval decision."""
        if not isinstance(request_state, str) or "." not in request_state:
            raise MRTRError("Malformed requestState token.")
        parts = request_state.split(".")
        if len(parts) != 2:
            raise MRTRError("Malformed requestState token.")

        payload_b64, sig_b64 = parts
        expected_mac = hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
        provided_mac = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_mac, provided_mac):
            raise MRTRError("requestState HMAC signature verification failed.")

        try:
            state_obj = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise MRTRError(f"requestState payload JSON decode failed: {exc}") from exc

        if not isinstance(state_obj, Mapping) or state_obj.get("v") != 1:
            raise MRTRError("Unsupported requestState envelope version.")

        try:
            state_id = str(state_obj["sid"])
            request_id = str(state_obj["rid"])
            corr_key = str(state_obj["ck"])
            tool_name = str(state_obj["tool"])
            args_digest = str(state_obj["ad"])
            issued_at = float(state_obj["iat"])
            expires_at = float(state_obj["exp"])
            shadow_mode = bool(state_obj.get("sh", False))
        except (KeyError, TypeError, ValueError) as exc:
            raise MRTRError(f"Incomplete requestState envelope: {exc}") from exc

        if not hmac.compare_digest(corr_key, expected_corr_key):
            raise MRTRError("requestState corr_key does not match current session.")

        current_time = time.time() if now is None else now
        if current_time >= expires_at:
            raise MRTRError("requestState has expired.")

        self._prune_consumed(current_time)
        if state_id in self._consumed_state_ids:
            raise MRTRError("requestState has already been consumed.")

        if expected_tool_name is not None and tool_name != expected_tool_name:
            raise MRTRError(
                f"requestState tool '{tool_name}' does not match '{expected_tool_name}'."
            )
        if expected_arguments is not None:
            actual_digest = _canonical_args_digest(expected_arguments)
            if not hmac.compare_digest(args_digest, actual_digest):
                raise MRTRError("requestState arguments digest mismatch.")

        approved, response_data = _extract_approval_decision(input_responses, request_id)
        if consume:
            self._consumed_state_ids[state_id] = expires_at
            while len(self._consumed_state_ids) > self._max_consumed_cache:
                self._consumed_state_ids.popitem(last=False)
        return RequestStateEnvelope(
            state_id=state_id,
            request_id=request_id,
            corr_key=corr_key,
            tool_name=tool_name,
            arguments_digest=args_digest,
            issued_at=issued_at,
            expires_at=expires_at,
            shadow_mode=shadow_mode,
            approved=approved,
            response_data=response_data,
        )

    @staticmethod
    def wrap_complete_result(result: dict[str, Any]) -> dict[str, Any]:
        """Attach ``resultType: 'complete'`` to a completed MCP result object."""
        return wrap_complete_result(result)

    @staticmethod
    def attach_sep2549_cache_hints(
        result: dict[str, Any],
        *,
        ttl_ms: int,
        cache_scope: str,
    ) -> dict[str, Any]:
        """Attach SEP-2549 ``ttlMs`` and ``cacheScope`` metadata to a cacheable MCP result."""
        return attach_sep2549_cache_hints(result, ttl_ms=ttl_ms, cache_scope=cache_scope)


__all__ = [
    "CacheScope",
    "InputRequestSpec",
    "InputRequiredPayload",
    "MRTRError",
    "MRTRManager",
    "RequestStateEnvelope",
    "attach_sep2549_cache_hints",
    "wrap_complete_result",
]
