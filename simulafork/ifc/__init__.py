"""Proxy-layer Opaque-Handle Information-Flow Control (IFC) package."""

from simulafork.ifc.labels import (
    SinkClass,
    TaintLabel,
    TrustLevel,
    classify_tool_sink,
    is_untrusted_source_tool,
)
from simulafork.ifc.policy import IFCDecision, evaluate_ifc_flow
from simulafork.ifc.vault import HANDLE_RE, HandleKind, OpaqueHandleVault, VaultedHandle

__all__ = [
    "HANDLE_RE",
    "HandleKind",
    "IFCDecision",
    "OpaqueHandleVault",
    "SinkClass",
    "TaintLabel",
    "TrustLevel",
    "VaultedHandle",
    "classify_tool_sink",
    "evaluate_ifc_flow",
    "is_untrusted_source_tool",
]
