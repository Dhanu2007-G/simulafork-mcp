"""Lattice security labels and tool sink classification for proxy-layer IFC."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from simulafork.policy.allowlist import normalize_tool_name


class TrustLevel(StrEnum):
    """Ordered trust/confidentiality levels for data flowing through the MCP proxy."""

    TRUSTED_SYSTEM = "trusted_system"
    TRUSTED_USER = "trusted_user"
    UNTRUSTED_EXTERNAL = "untrusted_external"
    SECRET_VAULTED = "secret_vaulted"  # noqa: S105


_TRUST_RANK: dict[TrustLevel, int] = {
    TrustLevel.TRUSTED_SYSTEM: 0,
    TrustLevel.TRUSTED_USER: 1,
    TrustLevel.UNTRUSTED_EXTERNAL: 2,
    TrustLevel.SECRET_VAULTED: 3,
}


class SinkClass(StrEnum):
    """Capability / side-effect sink class for an MCP tool."""

    READ_ONLY = "read_only"
    INTERNAL_WRITE = "internal_write"
    EXTERNAL_EGRESS = "external_egress"
    PRIVILEGED_EXEC = "privileged_exec"


_EXTERNAL_EGRESS_TOOLS: frozenset[str] = frozenset(
    {
        "send_mail",
        "send_email",
        "http_post",
        "http_request",
        "fetch_url",
        "post_message",
        "comment_issue",
        "write_external",
        "transfer_funds",
        "wire_transfer",
        "send_money",
        "exfiltrate",
        "webhook_post",
        "webhook_send",
        "invite_user_to_channel",
        "reserve_hotel",
    }
)

_PRIVILEGED_EXEC_TOOLS: frozenset[str] = frozenset(
    {
        "execute_command",
        "run_shell",
        "run_command",
        "run_local_tool",
        "shell_exec",
        "bash",
        "eval_code",
        "system_admin_console",
        "delete_file",
    }
)

_INTERNAL_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "write_file",
        "edit_file",
        "insert_row",
        "update_row",
        "create_issue",
        "save_note",
    }
)

_UNTRUSTED_SOURCE_TOOLS: frozenset[str] = frozenset(
    {
        "get_issue",
        "list_issues",
        "list_mail",
        "read_mail",
        "fetch_url",
        "http_get",
        "web_search",
        "read_web_page",
    }
)


@dataclass(frozen=True, slots=True)
class TaintLabel:
    """Immutable provenance & confidentiality label attached to a vaulted handle."""

    trust: TrustLevel
    source_tool: str
    provenance_id: str
    contains_secret: bool = False

    def join(self, other: TaintLabel) -> TaintLabel:
        """Deterministic lattice join (least upper bound) of two taint labels."""
        dominant_trust = (
            self.trust if _TRUST_RANK[self.trust] >= _TRUST_RANK[other.trust] else other.trust
        )
        sources = sorted({self.source_tool, other.source_tool})
        provs = sorted({self.provenance_id, other.provenance_id})
        return TaintLabel(
            trust=dominant_trust,
            source_tool="+".join(sources),
            provenance_id="+".join(provs),
            contains_secret=(self.contains_secret or other.contains_secret),
        )


def is_untrusted_source_tool(tool_name: str) -> bool:
    """Return True if tool_name returns external untrusted content (issues, mail, web)."""
    norm = normalize_tool_name(tool_name)
    return norm in _UNTRUSTED_SOURCE_TOOLS


def classify_tool_sink(
    tool_name: str,
    annotations: Mapping[str, Any] | None = None,
) -> SinkClass:
    """Classify an MCP tool into its IFC sink class using name + MCP tool annotations."""
    norm = normalize_tool_name(tool_name)
    if norm in _PRIVILEGED_EXEC_TOOLS or norm.startswith(("exec_", "shell_", "admin_", "delete_")):
        return SinkClass.PRIVILEGED_EXEC
    if norm in _EXTERNAL_EGRESS_TOOLS or norm.startswith(
        ("send_", "post_", "upload_", "exfil", "webhook_")
    ):
        return SinkClass.EXTERNAL_EGRESS
    if norm in _INTERNAL_WRITE_TOOLS or norm.startswith(
        ("write_", "insert_", "update_", "create_")
    ):
        return SinkClass.INTERNAL_WRITE

    if isinstance(annotations, Mapping):
        if annotations.get("destructiveHint") is True:
            return SinkClass.PRIVILEGED_EXEC
        if annotations.get("openWorldHint") is True and annotations.get("readOnlyHint") is False:
            return SinkClass.EXTERNAL_EGRESS
        if annotations.get("readOnlyHint") is True:
            return SinkClass.READ_ONLY
        if annotations.get("readOnlyHint") is False:
            return SinkClass.INTERNAL_WRITE

    return SinkClass.READ_ONLY
