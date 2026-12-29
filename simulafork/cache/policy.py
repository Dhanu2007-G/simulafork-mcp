"""Cacheability policy gate allowing only read-only, idempotent MCP tools."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from typing import Any

# Explicit mutating tool names that are unconditionally barred from semantic caching.
EXPLICIT_MUTATING_TOOLS: frozenset[str] = frozenset(
    {
        "write_file",
        "insert_row",
        "send_mail",
        "send_email",
        "comment_issue",
        "http_post",
        "http_put",
        "http_patch",
        "http_delete",
        "create_file",
        "update_row",
        "delete_file",
        "delete_row",
        "delete_user",
        "exec_cmd",
        "run_command",
        "execute_sql",
        "transfer_funds",
        "post_message",
        "merge_pr",
        "commit_changes",
        "grant_access",
        "revoke_access",
    }
)

# Mutating action prefixes denied even if the full tool name is unseen.
MUTATING_TOOL_PREFIXES: tuple[str, ...] = (
    "write_",
    "insert_",
    "send_",
    "comment_",
    "delete_",
    "remove_",
    "drop_",
    "update_",
    "create_",
    "modify_",
    "patch_",
    "put_",
    "post_",
    "http_post",
    "http_put",
    "http_patch",
    "http_delete",
    "exec_",
    "run_",
    "mutate_",
    "set_",
    "append_",
    "rm_",
    "truncate_",
    "publish_",
    "deploy_",
    "transfer_",
    "pay_",
    "approve_",
    "revoke_",
)

# Conservative built-in allowlist of known read-only, idempotent tool names when
# annotations are not explicitly supplied.
DEFAULT_READONLY_ALLOWLIST: frozenset[str] = frozenset(
    {
        "read_file",
        "list_files",
        "list_dir",
        "get_file",
        "search_docs",
        "search_files",
        "query_readonly",
        "select_rows",
        "get_weather",
        "get_issue",
        "list_issues",
        "get_user",
        "lookup_doc",
        "fetch_doc",
        "describe_table",
        "echo",
    }
)


def _normalize_tool_name(tool_name: str) -> str:
    """Return the lowercased base tool name, stripping any server namespace prefix."""
    normalized = tool_name.strip().lower()
    for sep in ("__", ":", "/"):
        if sep in normalized:
            normalized = normalized.rsplit(sep, maxsplit=1)[-1]
    return normalized


def is_cacheable_tool(
    tool_name: str,
    annotations: Mapping[str, Any] | None,
    *,
    readonly_allowlist: AbstractSet[str] | None = None,
) -> tuple[bool, str]:
    """Return ``(cacheable, reason)`` allowing ONLY read-only, idempotent tools.

    Evaluation order (fail-closed):
    1. Reject empty tool names.
    2. Reject explicit negative MCP annotations (``destructiveHint=True``,
       ``readOnlyHint=False``, or ``idempotentHint=False``).
    3. Reject explicit mutating tool names or mutating verb prefixes
       (e.g. ``write_file``, ``insert_row``, ``send_mail``, ``comment_issue``,
       ``http_post``, ``delete_*``).
    4. Admit when MCP annotations explicitly assert BOTH ``readOnlyHint=True``
       AND ``idempotentHint=True``.
    5. Admit when the normalized tool name is in the explicit read-only allowlist.
    6. Otherwise fail closed.
    """
    base_name = _normalize_tool_name(tool_name)
    if not base_name:
        return False, "EMPTY_TOOL_NAME"

    if annotations is not None:
        if annotations.get("destructiveHint") is True:
            return False, "DESTRUCTIVE_TOOL_ANNOTATION"
        if annotations.get("readOnlyHint") is False:
            return False, "NON_READ_ONLY_ANNOTATION"
        if annotations.get("idempotentHint") is False:
            return False, "NON_IDEMPOTENT_ANNOTATION"

    if base_name in EXPLICIT_MUTATING_TOOLS or any(
        base_name.startswith(prefix) for prefix in MUTATING_TOOL_PREFIXES
    ):
        return False, f"MUTATING_TOOL_DENIED:{base_name}"

    if (
        annotations is not None
        and annotations.get("readOnlyHint") is True
        and annotations.get("idempotentHint") is True
    ):
        return True, "ANNOTATED_READ_ONLY_IDEMPOTENT"

    effective_allowlist = (
        DEFAULT_READONLY_ALLOWLIST
        if readonly_allowlist is None
        else frozenset(name.strip().lower() for name in readonly_allowlist)
    )
    if base_name in effective_allowlist:
        return True, "ALLOWLISTED_READ_ONLY_TOOL"

    return False, "UNCERTAIN_MUTABILITY_FAIL_CLOSED"
