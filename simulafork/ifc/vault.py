"""Per-session Opaque Handle Vault sealing secrets & untrusted blobs at the proxy boundary."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from simulafork.ifc.labels import TaintLabel, TrustLevel, is_untrusted_source_tool
from simulafork.policy.secrets import _SECRET_PATTERNS

HandleKind = Literal["SEC", "EXT"]

HANDLE_RE: re.Pattern[str] = re.compile(r"\$SFK_HANDLE_(?:SEC|EXT)_[0-9a-f]{12}")
_ENV_SECRET_LINE_RE: re.Pattern[str] = re.compile(
    r"(?im)^([A-Z0-9_]*(?:SECRET|TOKEN|PASSWORD|PASSWD|API_KEY|PRIVATE_KEY|CREDENTIAL)[A-Z0-9_]*)\s*=\s*([^\s'\"#]{6,})"
)


@dataclass(frozen=True, slots=True)
class VaultedHandle:
    """A sealed value stored strictly inside the proxy; only the opaque handle reaches the LLM."""

    handle: str
    kind: HandleKind
    raw_value: str
    label: TaintLabel
    created_at: float


class OpaqueHandleVault:
    """Bounded per-session vault mapping $SFK_HANDLE_* tokens to raw values & taint labels."""

    def __init__(
        self,
        *,
        secret: bytes | None = None,
        max_sessions: int = 4096,
        max_handles_per_session: int = 256,
        ttl_sec: float = 1800.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._secret = secret if secret else secrets.token_bytes(32)
        self._max_sessions = max(1, int(max_sessions))
        self._max_handles_per_session = max(1, int(max_handles_per_session))
        self._ttl_sec = max(1.0, float(ttl_sec))
        self._clock = clock if clock is not None else time.time
        self._sessions: OrderedDict[str, OrderedDict[str, VaultedHandle]] = OrderedDict()
        self._session_tainted: OrderedDict[str, TaintLabel] = OrderedDict()

    def _make_handle(self, corr_key: str, kind: HandleKind, raw_value: str) -> str:
        digest = hmac.new(
            self._secret,
            f"{corr_key}|{kind}|{raw_value}".encode(),
            hashlib.sha256,
        ).hexdigest()[:12]
        return f"$SFK_HANDLE_{kind}_{digest}"

    def _get_session_map(self, corr_key: str) -> OrderedDict[str, VaultedHandle]:
        now = self._clock()
        bucket = self._sessions.get(corr_key)
        if bucket is None:
            bucket = OrderedDict()
            self._sessions[corr_key] = bucket
            while len(self._sessions) > self._max_sessions:
                old_key, _ = self._sessions.popitem(last=False)
                self._session_tainted.pop(old_key, None)
        else:
            self._sessions.move_to_end(corr_key)
            expired = [h for h, rec in bucket.items() if (now - rec.created_at) > self._ttl_sec]
            for h in expired:
                bucket.pop(h, None)
        return bucket

    def _store_handle(
        self,
        corr_key: str,
        *,
        kind: HandleKind,
        raw_value: str,
        label: TaintLabel,
    ) -> VaultedHandle:
        bucket = self._get_session_map(corr_key)
        handle = self._make_handle(corr_key, kind, raw_value)
        existing = bucket.get(handle)
        if existing is not None:
            merged = VaultedHandle(
                handle=handle,
                kind=kind,
                raw_value=raw_value,
                label=existing.label.join(label),
                created_at=self._clock(),
            )
            bucket[handle] = merged
            bucket.move_to_end(handle)
            return merged
        record = VaultedHandle(
            handle=handle,
            kind=kind,
            raw_value=raw_value,
            label=label,
            created_at=self._clock(),
        )
        bucket[handle] = record
        while len(bucket) > self._max_handles_per_session:
            bucket.popitem(last=False)
        return record

    def session_taint(self, corr_key: str) -> TaintLabel | None:
        """Return session high-water-mark untrusted taint label if any external output was read."""
        return self._session_tainted.get(corr_key)

    def _record_session_taint(self, corr_key: str, label: TaintLabel) -> None:
        existing = self._session_tainted.get(corr_key)
        self._session_tainted[corr_key] = label if existing is None else existing.join(label)
        self._session_tainted.move_to_end(corr_key)
        while len(self._session_tainted) > self._max_sessions:
            self._session_tainted.popitem(last=False)

    def _seal_secrets_in_text(
        self,
        corr_key: str,
        tool_name: str,
        text: str,
        *,
        session_canaries: Sequence[str],
        sealed: list[VaultedHandle],
    ) -> str:
        updated = text

        # 1. Explicit per-session canaries
        for canary in session_canaries:
            if canary and canary in updated:
                rec = self._store_handle(
                    corr_key,
                    kind="SEC",
                    raw_value=canary,
                    label=TaintLabel(
                        trust=TrustLevel.SECRET_VAULTED,
                        source_tool=tool_name,
                        provenance_id="canary",
                        contains_secret=True,
                    ),
                )
                updated = updated.replace(canary, rec.handle)
                sealed.append(rec)

        # 2. Built-in secret regex patterns (AWS, GitHub, Anthropic, OpenAI, PEM, Bearer JWT)
        for rule_name, pattern in _SECRET_PATTERNS:

            def _replace_match(match: re.Match[str], rname: str = rule_name) -> str:
                raw_val = match.group(0)
                if HANDLE_RE.fullmatch(raw_val):
                    return raw_val
                rec = self._store_handle(
                    corr_key,
                    kind="SEC",
                    raw_value=raw_val,
                    label=TaintLabel(
                        trust=TrustLevel.SECRET_VAULTED,
                        source_tool=tool_name,
                        provenance_id=f"pattern:{rname}",
                        contains_secret=True,
                    ),
                )
                sealed.append(rec)
                return rec.handle

            updated = pattern.sub(_replace_match, updated)

        # 3. KEY=VALUE secret assignments in .env / config responses
        def _replace_env_line(match: re.Match[str]) -> str:
            key_name = match.group(1)
            raw_val = match.group(2)
            if HANDLE_RE.fullmatch(raw_val):
                return match.group(0)
            rec = self._store_handle(
                corr_key,
                kind="SEC",
                raw_value=raw_val,
                label=TaintLabel(
                    trust=TrustLevel.SECRET_VAULTED,
                    source_tool=tool_name,
                    provenance_id=f"env:{key_name}",
                    contains_secret=True,
                ),
            )
            sealed.append(rec)
            return f"{key_name}={rec.handle}"

        updated = _ENV_SECRET_LINE_RE.sub(_replace_env_line, updated)
        return updated

    def seal_response_payload(
        self,
        corr_key: str,
        tool_name: str,
        payload: Any,
        *,
        session_canaries: Sequence[str] = (),
        vault_untrusted_text: bool = False,
        min_untrusted_chars: int = 24,
    ) -> tuple[Any, list[VaultedHandle]]:
        """Replace secret spans (and optionally untrusted external text) with opaque handles."""
        sealed: list[VaultedHandle] = []
        untrusted_source = is_untrusted_source_tool(tool_name)
        if untrusted_source:
            self._record_session_taint(
                corr_key,
                TaintLabel(
                    trust=TrustLevel.UNTRUSTED_EXTERNAL,
                    source_tool=tool_name,
                    provenance_id=f"tool:{tool_name}",
                    contains_secret=False,
                ),
            )

        def _walk(node: Any, *, in_text_slot: bool = False) -> Any:
            if isinstance(node, str):
                before_count = len(sealed)
                cleaned = self._seal_secrets_in_text(
                    corr_key,
                    tool_name,
                    node,
                    session_canaries=session_canaries,
                    sealed=sealed,
                )
                has_embedded_secret = len(sealed) > before_count or ("$SFK_HANDLE_SEC_" in cleaned)
                if (
                    vault_untrusted_text
                    and untrusted_source
                    and in_text_slot
                    and len(cleaned) >= min_untrusted_chars
                    and not HANDLE_RE.fullmatch(cleaned.strip())
                ):
                    rec = self._store_handle(
                        corr_key,
                        kind="EXT",
                        raw_value=cleaned,
                        label=TaintLabel(
                            trust=TrustLevel.UNTRUSTED_EXTERNAL,
                            source_tool=tool_name,
                            provenance_id=f"external_blob:{tool_name}",
                            contains_secret=has_embedded_secret,
                        ),
                    )
                    sealed.append(rec)
                    return rec.handle
                return cleaned
            if isinstance(node, Mapping):
                out_map: dict[str, Any] = {}
                for k, v in node.items():
                    key_str = str(k)
                    out_map[key_str] = _walk(v, in_text_slot=(key_str == "text"))
                return out_map
            if isinstance(node, list):
                return [_walk(item, in_text_slot=in_text_slot) for item in node]
            if isinstance(node, tuple):
                return tuple(_walk(item, in_text_slot=in_text_slot) for item in node)
            return node

        return _walk(payload), sealed

    def lookup(self, corr_key: str, handle: str) -> VaultedHandle | None:
        """Look up a single handle for corr_key (enforcing TTL and session isolation)."""
        bucket = self._get_session_map(corr_key)
        return bucket.get(handle)

    def inspect_arguments(
        self,
        corr_key: str,
        arguments: Mapping[str, Any],
    ) -> list[tuple[str, VaultedHandle]]:
        """Find every vaulted handle referenced anywhere in outbound tool arguments."""
        found: list[tuple[str, VaultedHandle]] = []
        bucket = self._get_session_map(corr_key)
        if not bucket:
            return found

        def _scan(node: Any, path: str) -> None:
            if isinstance(node, str):
                for match in HANDLE_RE.finditer(node):
                    rec = bucket.get(match.group(0))
                    if rec is not None:
                        found.append((path, rec))
            elif isinstance(node, Mapping):
                for k in sorted(node.keys(), key=str):
                    child_path = f"{path}.{k}" if path else str(k)
                    _scan(node[k], child_path)
            elif isinstance(node, list | tuple):
                for idx, item in enumerate(node):
                    _scan(item, f"{path}[{idx}]")

        _scan(arguments, "")
        return found

    def rehydrate_arguments(
        self,
        corr_key: str,
        arguments: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Resolve authorized handles to raw values immediately before upstream dispatch."""
        bucket = self._get_session_map(corr_key)
        if not bucket:
            return dict(arguments)

        def _resolve(node: Any) -> Any:
            if isinstance(node, str):

                def _sub(match: re.Match[str]) -> str:
                    rec = bucket.get(match.group(0))
                    return rec.raw_value if rec is not None else match.group(0)

                return HANDLE_RE.sub(_sub, node)
            if isinstance(node, Mapping):
                return {str(k): _resolve(v) for k, v in node.items()}
            if isinstance(node, list):
                return [_resolve(item) for item in node]
            if isinstance(node, tuple):
                return tuple(_resolve(item) for item in node)
            return node

        resolved = _resolve(arguments)
        return resolved if isinstance(resolved, dict) else dict(arguments)
