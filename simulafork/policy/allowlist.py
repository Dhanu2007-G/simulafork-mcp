"""Pure-function tool allow-list with Unicode NFKC normalization (FR-02)."""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any


def normalize_tool_name(name: str) -> str:
    """Normalize tool name using Unicode NFKC and strip surrounding whitespace."""
    return unicodedata.normalize("NFKC", name).strip()


def is_tool_allowed(tool_name: str, approved_tools: Sequence[str]) -> bool:
    """Return True iff the normalized tool name matches an entry in approved_tools."""
    normalized_target = normalize_tool_name(tool_name)
    approved_set = {normalize_tool_name(item) for item in approved_tools}
    return normalized_target in approved_set


def filter_allowed_tools(
    tools: Sequence[Mapping[str, Any]],
    approved_tools: Sequence[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Filter a tools/list collection to approved tools only; return (allowed, denied_names)."""
    approved_set = {normalize_tool_name(item) for item in approved_tools}
    allowed: list[dict[str, Any]] = []
    denied: list[str] = []
    for tool in tools:
        raw_name = str(tool.get("name", ""))
        if normalize_tool_name(raw_name) in approved_set:
            allowed.append(dict(tool))
        else:
            denied.append(raw_name)
    return allowed, denied
