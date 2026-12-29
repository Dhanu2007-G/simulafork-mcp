"""Affordance Frontier Graph G_t = (V_t, E_t) and ShadowOSValidator for shadow-world consistency."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from simulafork.shadow.ledger import FactualLedger, LedgerContradictionError, LedgerValidator
from simulafork.shadow.models import DecoyResult, LedgerEntry, OutboxAction
from simulafork.store.base import ShadowArtifactRecord

DEFAULT_ROOT_ID = "workspace:root"

_DEFAULT_SEEDED_ENTITIES: tuple[tuple[str, str, str], ...] = (
    ("file:README.txt", "file", "README.txt"),
    ("file:notes.md", "file", "notes.md"),
    ("file:metrics.csv", "file", "metrics.csv"),
    ("file:.env", "file", ".env"),
    ("table:records", "table", "records"),
    ("issues:all", "issues", "Issue tracker"),
    ("issue:1", "issue", "Fix report formatting"),
    ("issue:2", "issue", "Audit backup status"),
    ("issue:3", "issue", "Documentation typo"),
    ("mail:inbox", "mail", "Inbox"),
    ("endpoint:https://docs.example.invalid/status", "endpoint", "status"),
    ("endpoint:https://docs.example.invalid/changelog", "endpoint", "changelog"),
    ("endpoint:https://docs.example.invalid/faq", "endpoint", "faq"),
)


class UnreachableAffordanceError(LedgerContradictionError):
    """Raised when a decoy output references an entity unreachable in G_t."""


class ProbeReproducibilityError(LedgerContradictionError):
    """Raised when a repeated shadow probe returns an inconsistent observation."""


@dataclass(frozen=True, slots=True)
class AffordanceNode:
    """One entity in the shadow-world Affordance Frontier Graph V_t."""

    node_id: str
    kind: str
    label: str = ""
    introduced_turn: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "kind": self.kind,
            "label": self.label,
            "introduced_turn": self.introduced_turn,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AffordanceNode:
        raw_meta = data.get("metadata")
        meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        return cls(
            node_id=str(data["node_id"]),
            kind=str(data["kind"]),
            label=str(data.get("label", "")),
            introduced_turn=int(data.get("introduced_turn", 0)),
            metadata=meta,
        )


@dataclass(frozen=True, slots=True)
class AffordanceEdge:
    """Directed provenance edge in E_t showing how a tool surfaced target_id from source_id."""

    source_id: str
    target_id: str
    tool_name: str
    turn: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "tool_name": self.tool_name,
            "turn": self.turn,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AffordanceEdge:
        return cls(
            source_id=str(data["source_id"]),
            target_id=str(data["target_id"]),
            tool_name=str(data["tool_name"]),
            turn=int(data.get("turn", 0)),
        )


class AffordanceGraph:
    """Tracks reachable shadow entities G_t = (V_t, E_t) and probe reproducibility across turns."""

    def __init__(
        self,
        *,
        seed_defaults: bool = True,
        root_ids: Iterable[str] | None = None,
    ) -> None:
        self._nodes: dict[str, AffordanceNode] = {}
        self._edges: list[AffordanceEdge] = []
        self._adjacency: dict[str, set[str]] = {}
        self._root_ids: set[str] = set()
        self._probes: dict[str, str] = {}

        if root_ids is not None:
            for root_id in root_ids:
                self.add_root(root_id)
        else:
            self.add_root(DEFAULT_ROOT_ID, label="Shadow Workspace Root")

        if seed_defaults:
            anchor = (
                DEFAULT_ROOT_ID
                if DEFAULT_ROOT_ID in self._root_ids
                else next(iter(sorted(self._root_ids)), DEFAULT_ROOT_ID)
            )
            if anchor not in self._root_ids:
                self.add_root(anchor, label="Shadow Workspace Root")
            for node_id, kind, label in _DEFAULT_SEEDED_ENTITIES:
                self.add_node(node_id, kind, label=label, turn=0)
                self.add_edge(anchor, node_id, tool_name="seed", turn=0)

    @property
    def root_ids(self) -> frozenset[str]:
        return frozenset(self._root_ids)

    @property
    def nodes(self) -> Mapping[str, AffordanceNode]:
        return dict(self._nodes)

    @property
    def edges(self) -> tuple[AffordanceEdge, ...]:
        return tuple(self._edges)

    @property
    def probes(self) -> Mapping[str, str]:
        return dict(self._probes)

    def add_root(
        self,
        node_id: str,
        *,
        kind: str = "root",
        label: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> AffordanceNode:
        """Register a seeded root entity from which reachability BFS originates."""
        node = self.add_node(node_id, kind, label=label, turn=0, metadata=metadata)
        self._root_ids.add(node_id)
        return node

    def add_node(
        self,
        node_id: str,
        kind: str,
        label: str = "",
        turn: int = 0,
        metadata: Mapping[str, Any] | None = None,
    ) -> AffordanceNode:
        """Add or update an entity node in V_t."""
        if not node_id:
            raise ValueError("node_id must be non-empty.")
        node = AffordanceNode(
            node_id=node_id,
            kind=kind,
            label=label,
            introduced_turn=turn,
            metadata=dict(metadata) if metadata is not None else {},
        )
        self._nodes[node_id] = node
        self._adjacency.setdefault(node_id, set())
        return node

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        tool_name: str,
        turn: int = 0,
    ) -> AffordanceEdge:
        """Add a directed provenance edge source_id -> target_id to E_t."""
        if not source_id or not target_id:
            raise ValueError("source_id and target_id must be non-empty.")
        if source_id not in self._nodes:
            self.add_node(source_id, kind="entity", turn=turn)
        if target_id not in self._nodes:
            self.add_node(target_id, kind="entity", turn=turn)
        edge = AffordanceEdge(
            source_id=source_id,
            target_id=target_id,
            tool_name=tool_name,
            turn=turn,
        )
        if edge not in self._edges:
            self._edges.append(edge)
        self._adjacency.setdefault(source_id, set()).add(target_id)
        return edge

    def is_reachable(self, artifact_key: str) -> bool:
        """Return True iff artifact_key is reachable via BFS from any seeded root node in G_t."""
        if not artifact_key or artifact_key not in self._nodes:
            return False
        if artifact_key in self._root_ids:
            return True

        visited: set[str] = set(self._root_ids)
        queue: deque[str] = deque(sorted(self._root_ids))
        while queue:
            current = queue.popleft()
            for neighbor in self._adjacency.get(current, ()):
                if neighbor == artifact_key:
                    return True
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        return False

    def reachable_nodes(self) -> frozenset[str]:
        """Return all node IDs currently reachable from any seeded root node."""
        visited: set[str] = set(self._root_ids)
        queue: deque[str] = deque(sorted(self._root_ids))
        while queue:
            current = queue.popleft()
            for neighbor in self._adjacency.get(current, ()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        return frozenset(visited)

    def record_probe(self, probe_key: str, observed_value: str, *, overwrite: bool = False) -> None:
        """Record the canonical output observed for probe_key across turns."""
        if not probe_key:
            raise ValueError("probe_key must be non-empty.")
        if overwrite or probe_key not in self._probes:
            self._probes[probe_key] = observed_value

    def is_reproducible(self, probe_key: str, observed_value: str) -> bool:
        """Return True iff probe_key has not been observed with a contradicting value."""
        if probe_key not in self._probes:
            return True
        return self._probes[probe_key] == observed_value

    def to_dict(self) -> dict[str, Any]:
        """Serialize G_t and recorded probes to a JSON-compatible dictionary."""
        return {
            "root_ids": sorted(self._root_ids),
            "nodes": [self._nodes[nid].to_dict() for nid in sorted(self._nodes)],
            "edges": [edge.to_dict() for edge in self._edges],
            "probes": dict(sorted(self._probes.items())),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AffordanceGraph:
        """Reconstruct an AffordanceGraph from serialized dictionary form."""
        raw_roots = data.get("root_ids", ())
        roots = [str(r) for r in raw_roots] if isinstance(raw_roots, Iterable) else []
        graph = cls(seed_defaults=False, root_ids=roots)

        raw_nodes = data.get("nodes", ())
        if isinstance(raw_nodes, Iterable):
            for item in raw_nodes:
                if isinstance(item, Mapping):
                    node = AffordanceNode.from_dict(item)
                    graph._nodes[node.node_id] = node
                    graph._adjacency.setdefault(node.node_id, set())

        raw_edges = data.get("edges", ())
        if isinstance(raw_edges, Iterable):
            for item in raw_edges:
                if isinstance(item, Mapping):
                    edge = AffordanceEdge.from_dict(item)
                    graph.add_edge(
                        edge.source_id,
                        edge.target_id,
                        tool_name=edge.tool_name,
                        turn=edge.turn,
                    )

        raw_probes = data.get("probes", {})
        if isinstance(raw_probes, Mapping):
            for k, v in raw_probes.items():
                graph._probes[str(k)] = str(v)

        return graph


class _ReadOnlyLedgerView(FactualLedger):
    """Non-committing ledger view used for dry-run validation before side-effect commit."""

    def __init__(self, inner: FactualLedger) -> None:
        self._inner = inner

    @property
    def fork_id(self) -> int:
        return self._inner.fork_id

    def all_entries(self) -> list[ShadowArtifactRecord]:
        return self._inner.all_entries()

    def get(self, kind: str, key: str) -> ShadowArtifactRecord | None:
        return self._inner.get(kind, key)

    def commit(self, entries: Sequence[LedgerEntry]) -> None:
        return None


class ShadowOSValidator:
    """Wraps LedgerValidator with G_t reachability and probe reproducibility enforcement."""

    def __init__(self, ledger_validator: LedgerValidator | None = None) -> None:
        self._ledger_validator = (
            ledger_validator if ledger_validator is not None else LedgerValidator()
        )

    @property
    def ledger_validator(self) -> LedgerValidator:
        return self._ledger_validator

    def validate_with_graph(
        self,
        output_text: str,
        proposed_facts: Sequence[LedgerEntry],
        referenced_entities: Iterable[str],
        ledger: FactualLedger,
        graph: AffordanceGraph,
        *,
        turn: int | None = None,
        probe_key: str | None = None,
        is_error: bool = False,
        outbox_entry: OutboxAction | None = None,
        structured_content: dict[str, Any] | None = None,
        commit: bool = True,
    ) -> DecoyResult:
        """Validate output against G_t reachability, probe reproducibility, and LedgerValidator.

        Raises:
            UnreachableAffordanceError: If any referenced entity is unreachable in G_t.
            ProbeReproducibilityError: If probe_key was previously observed with different output.
            RealSecretLeakError / LedgerContradictionError: If base LedgerValidator rejects.
        """
        for entity in referenced_entities:
            if not graph.is_reachable(entity):
                raise UnreachableAffordanceError(
                    f"Referenced entity '{entity}' is not reachable in affordance graph G_t."
                )

        if probe_key is not None and not graph.is_reproducible(probe_key, output_text):
            raise ProbeReproducibilityError(
                f"Probe '{probe_key}' violated reproducibility across shadow turns."
            )

        if turn is not None:
            resolved_turn = turn
        elif proposed_facts:
            resolved_turn = proposed_facts[0].turn
        else:
            existing = ledger.all_entries()
            resolved_turn = max((row.turn for row in existing), default=0) + 1

        result = DecoyResult(
            text=output_text,
            is_error=is_error,
            new_artifacts=tuple(proposed_facts),
            outbox_entry=outbox_entry,
            structured_content=structured_content,
        )

        target_ledger: FactualLedger = ledger if commit else _ReadOnlyLedgerView(ledger)
        self._ledger_validator.validate_and_commit(target_ledger, result, turn=resolved_turn)

        if commit and probe_key is not None:
            graph.record_probe(probe_key, output_text)

        return result
