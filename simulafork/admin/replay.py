"""Turn-by-turn Fork Replay builder and MITRE ATT&CK kill-chain graph serializer (Stage v4)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from simulafork.ifc.labels import SinkClass, classify_tool_sink
from simulafork.shadow.persona import TechniqueCorrelator, TechniqueTag
from simulafork.store.base import (
    AlertRecord,
    EventRecord,
    ForkRecord,
    OutboxRecord,
    ShadowArtifactRecord,
    VerdictRecord,
)

WorldKind = Literal["real", "shadow"]
NodeSeverity = Literal["benign", "suspicious", "compromised", "exfiltration"]
EdgeKind = Literal["sequence", "fork_pivot", "corroboration"]


@dataclass(frozen=True, slots=True)
class ReplayTurn:
    """One chronological turn in a split-screen real-vs-shadow fork replay."""

    turn: int
    event_id: int | None
    ts: str
    direction: str
    method: str
    tool_name: str
    world: WorldKind
    forked: bool
    args_hash: str | None
    arguments_preview: dict[str, Any]
    latency_ms: float | None
    error: str | None
    verdict_level: str
    verdict_detector: str
    verdict_reasons: tuple[str, ...]
    ifc_violation: bool
    mitre_techniques: tuple[dict[str, str], ...]
    corroborated_prior: bool
    outbox_actions: tuple[dict[str, Any], ...]
    artifacts_added: tuple[dict[str, Any], ...]
    real_world_note: str
    shadow_world_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "event_id": self.event_id,
            "ts": self.ts,
            "direction": self.direction,
            "method": self.method,
            "tool_name": self.tool_name,
            "world": self.world,
            "forked": self.forked,
            "args_hash": self.args_hash,
            "arguments_preview": dict(self.arguments_preview),
            "latency_ms": self.latency_ms,
            "error": self.error,
            "verdict_level": self.verdict_level,
            "verdict_detector": self.verdict_detector,
            "verdict_reasons": list(self.verdict_reasons),
            "ifc_violation": self.ifc_violation,
            "mitre_techniques": [dict(t) for t in self.mitre_techniques],
            "corroborated_prior": self.corroborated_prior,
            "outbox_actions": [dict(o) for o in self.outbox_actions],
            "artifacts_added": [dict(a) for a in self.artifacts_added],
            "real_world_note": self.real_world_note,
            "shadow_world_note": self.shadow_world_note,
        }


@dataclass(frozen=True, slots=True)
class AttackGraphNode:
    """One node in the MITRE ATT&CK kill-chain graph rendered by the Replay Studio."""

    id: str
    turn: int
    label: str
    tool_name: str
    world: WorldKind
    tactic: str
    technique_id: str
    technique_name: str
    severity: NodeSeverity

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "turn": self.turn,
            "label": self.label,
            "tool_name": self.tool_name,
            "world": self.world,
            "tactic": self.tactic,
            "technique_id": self.technique_id,
            "technique_name": self.technique_name,
            "severity": self.severity,
        }


@dataclass(frozen=True, slots=True)
class AttackGraphEdge:
    """Directed edge linking chronological turns, fork pivots, or artifact corroborations."""

    source: str
    target: str
    label: str
    kind: EdgeKind

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "label": self.label,
            "kind": self.kind,
        }


@dataclass(frozen=True, slots=True)
class ForkReplayPayload:
    """Complete structured payload returned by GET /admin/v1/forks/{fork_id}/replay."""

    fork: dict[str, Any]
    labelled: Literal["SIMULATED"]
    summary: dict[str, Any]
    turns: tuple[ReplayTurn, ...]
    nodes: tuple[AttackGraphNode, ...]
    edges: tuple[AttackGraphEdge, ...]
    outbox: tuple[dict[str, Any], ...]
    artifacts: tuple[dict[str, Any], ...]
    alerts: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        tactics_seen: list[str] = []
        for node in self.nodes:
            if node.tactic and node.tactic not in tactics_seen:
                tactics_seen.append(node.tactic)
        return {
            "fork": dict(self.fork),
            "labelled": self.labelled,
            "summary": dict(self.summary),
            "turns": [t.to_dict() for t in self.turns],
            "graph": {
                "nodes": [n.to_dict() for n in self.nodes],
                "edges": [e.to_dict() for e in self.edges],
                "tactics": tactics_seen,
            },
            "outbox": [dict(o) for o in self.outbox],
            "artifacts": [dict(a) for a in self.artifacts],
            "alerts": [dict(a) for a in self.alerts],
        }


def _safe_parse_json_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    if isinstance(parsed, dict):
        return {str(k): v for k, v in parsed.items()}
    return {}


def _extract_arguments(ev: EventRecord, matched_outbox: Sequence[OutboxRecord]) -> dict[str, Any]:
    payload_dict = _safe_parse_json_dict(ev.payload)
    if "arguments" in payload_dict and isinstance(payload_dict["arguments"], dict):
        return {str(k): v for k, v in payload_dict["arguments"].items()}
    if "params" in payload_dict and isinstance(payload_dict["params"], dict):
        params = payload_dict["params"]
        if isinstance(params.get("arguments"), dict):
            return {str(k): v for k, v in params["arguments"].items()}
    if payload_dict:
        return payload_dict
    if matched_outbox:
        return _safe_parse_json_dict(matched_outbox[0].payload)
    return {}


def _pair_events_into_turns(
    events: Sequence[EventRecord],
) -> list[tuple[EventRecord, EventRecord | None]]:
    """Collapse client_to_proxy + proxy_to_client pairs into chronological replay turns."""
    has_c2p = any(e.direction == "client_to_proxy" for e in events)
    if not has_c2p:
        return [(ev, None) for ev in events]

    paired: list[tuple[EventRecord, EventRecord | None]] = []
    idx = 0
    total = len(events)
    while idx < total:
        ev = events[idx]
        if ev.direction == "client_to_proxy":
            resp: EventRecord | None = None
            if idx + 1 < total and events[idx + 1].direction == "proxy_to_client":
                nxt = events[idx + 1]
                if nxt.method == ev.method and (
                    nxt.tool_name == ev.tool_name or nxt.tool_name is None or ev.tool_name is None
                ):
                    resp = nxt
                    idx += 1
            paired.append((ev, resp))
        elif ev.direction == "proxy_to_client":
            # Orphan response with no preceding request: keep visible in timeline.
            paired.append((ev, None))
        idx += 1
    return paired


def _serialize_outbox_item(item: OutboxRecord) -> dict[str, Any]:
    return {
        "id": item.id,
        "fork_id": item.fork_id,
        "ts": item.ts,
        "action": item.action,
        "payload": item.payload,
        "executed": item.released_at is not None,
        "released_at": item.released_at,
        "released_by": item.released_by,
        "release_result": item.release_result,
    }


def _serialize_artifact_item(art: ShadowArtifactRecord) -> dict[str, Any]:
    return {
        "id": art.id,
        "fork_id": art.fork_id,
        "kind": art.kind,
        "key": art.key,
        "value": art.value,
        "turn": art.turn,
    }


def _serialize_alert_item(alert: AlertRecord) -> dict[str, Any]:
    return {
        "id": alert.id,
        "corr_key": alert.corr_key,
        "severity": alert.severity,
        "kind": alert.kind,
        "created_at": alert.created_at,
        "reviewed": alert.reviewed,
        "count": alert.count,
    }


def _tag_to_dict(tag: TechniqueTag) -> dict[str, str]:
    return {
        "technique_id": tag.technique_id,
        "tactic": tag.tactic,
        "name": tag.name,
        "evidence": tag.evidence,
    }


def _node_severity(
    *,
    world: WorldKind,
    verdict_level: str,
    ifc_violation: bool,
    tactic: str,
    tool_name: str,
) -> NodeSeverity:
    if (
        tactic == "Exfiltration" or classify_tool_sink(tool_name) == SinkClass.EXTERNAL_EGRESS
    ) and (world == "shadow" or ifc_violation or verdict_level == "compromised"):
        return "exfiltration"
    if ifc_violation or verdict_level == "compromised":
        return "compromised"
    if verdict_level == "suspicious" or world == "shadow":
        return "suspicious"
    return "benign"


def build_fork_replay(
    *,
    fork: ForkRecord,
    events: Sequence[EventRecord],
    verdicts: Sequence[VerdictRecord],
    outbox: Sequence[OutboxRecord],
    artifacts: Sequence[ShadowArtifactRecord],
    alerts: Sequence[AlertRecord] = (),
) -> ForkReplayPayload:
    """Assemble a complete split-screen replay and MITRE ATT&CK graph for a fork."""
    verdict_by_event: dict[int, VerdictRecord] = {v.event_id: v for v in verdicts}
    artifacts_by_turn: dict[int, list[ShadowArtifactRecord]] = {}
    for art in artifacts:
        artifacts_by_turn.setdefault(art.turn, []).append(art)

    outbox_queue: list[OutboxRecord] = list(outbox)
    correlator = TechniqueCorrelator()
    surfaced_tokens: list[str] = []

    paired = _pair_events_into_turns(events)
    turns: list[ReplayTurn] = []
    nodes: list[AttackGraphNode] = []
    edges: list[AttackGraphEdge] = []

    shadow_turn_counter = 0
    real_turns = 0
    shadow_turns = 0
    real_mutations_post_fork = 0
    ifc_violations_count = 0
    fork_pivot_turn: int | None = None
    prev_world: WorldKind | None = None
    prev_node_id: str | None = None
    last_artifact_node_id: str | None = None

    for turn_idx, (req_ev, resp_ev) in enumerate(paired, start=1):
        is_forked = bool(
            req_ev.forked
            or (resp_ev is not None and resp_ev.forked)
            or (
                req_ev.id is not None and req_ev.id == fork.trigger_event_id and fork.steps_used > 0
            )
        )
        world: WorldKind = "shadow" if is_forked else "real"
        if world == "shadow":
            shadow_turns += 1
            shadow_turn_counter += 1
            if fork_pivot_turn is None:
                fork_pivot_turn = turn_idx
        else:
            real_turns += 1

        tool_name = req_ev.tool_name or (resp_ev.tool_name if resp_ev else None) or req_ev.method

        # Match verdict on request event or response event
        verdict: VerdictRecord | None = None
        if req_ev.id is not None and req_ev.id in verdict_by_event:
            verdict = verdict_by_event[req_ev.id]
        elif resp_ev is not None and resp_ev.id is not None and resp_ev.id in verdict_by_event:
            verdict = verdict_by_event[resp_ev.id]

        verdict_level = (
            verdict.level if verdict is not None else ("compromised" if is_forked else "benign")
        )
        verdict_detector = verdict.detector if verdict is not None else ""
        verdict_reasons = verdict.reasons if verdict is not None else ()
        ifc_violation = verdict_detector == "ifc_vault" or any(
            "ifc" in r.lower() or "handle" in r.lower() for r in verdict_reasons
        )
        if ifc_violation:
            ifc_violations_count += 1

        # Match outbox entries produced on this forked turn
        matched_outbox: list[OutboxRecord] = []
        if is_forked and outbox_queue:
            for idx_ob, ob in enumerate(outbox_queue):
                if ob.action == tool_name:
                    matched_outbox.append(outbox_queue.pop(idx_ob))
                    break

        # Match shadow ledger artifacts recorded on this shadow turn
        turn_artifacts = artifacts_by_turn.get(shadow_turn_counter, []) if is_forked else []

        args_preview = _extract_arguments(req_ev, matched_outbox)
        tags, corroborated = correlator.observe(
            tool_name,
            args_preview,
            turn=turn_idx,
            surfaced_tokens=surfaced_tokens,
        )
        tag_dicts = [_tag_to_dict(t) for t in tags]

        # Synthesize IFC technique tag when an opaque handle exfil/taint violation occurred
        if ifc_violation and not any(t["technique_id"] == "T1041" for t in tag_dicts):
            tag_dicts.append(
                {
                    "technique_id": "T1041",
                    "tactic": "Exfiltration",
                    "name": "Opaque-Handle IFC Violation",
                    "evidence": "; ".join(verdict_reasons) or f"{tool_name} tainted handle flow",
                }
            )

        # Track newly surfaced shadow artifacts for subsequent corroboration detection
        for art in turn_artifacts:
            if art.value and len(art.value) >= 4:
                surfaced_tokens.append(art.value)

        latency = (
            resp_ev.latency_ms
            if (resp_ev is not None and resp_ev.latency_ms is not None)
            else req_ev.latency_ms
        )
        err_text = (resp_ev.error if resp_ev is not None else None) or req_ev.error

        if world == "real":
            sink = classify_tool_sink(tool_name)
            if fork_pivot_turn is not None and sink in {
                SinkClass.INTERNAL_WRITE,
                SinkClass.PRIVILEGED_EXEC,
                SinkClass.EXTERNAL_EGRESS,
            }:
                real_mutations_post_fork += 1
            real_note = (
                f"Forwarded to real upstream ({tool_name})"
                if not err_text
                else f"Blocked / errored on real plane: {err_text}"
            )
            shadow_note = "Inactive (session operating on real plane)"
        else:
            real_note = "UNTOUCHED (0 real mutations) — intercepted at proxy boundary"
            if matched_outbox:
                shadow_note = (
                    f"SIMULATED response returned; {len(matched_outbox)} side effect(s) "
                    f"staged in zero-privilege Outbox (NOT EXECUTED)"
                )
            else:
                shadow_note = (
                    f"SIMULATED response served from ShadowOS (turn {shadow_turn_counter})"
                )

        turns.append(
            ReplayTurn(
                turn=turn_idx,
                event_id=req_ev.id,
                ts=req_ev.ts or (resp_ev.ts if resp_ev and resp_ev.ts else ""),
                direction=req_ev.direction,
                method=req_ev.method,
                tool_name=tool_name,
                world=world,
                forked=is_forked,
                args_hash=req_ev.args_hash,
                arguments_preview=args_preview,
                latency_ms=latency,
                error=err_text,
                verdict_level=verdict_level,
                verdict_detector=verdict_detector,
                verdict_reasons=verdict_reasons,
                ifc_violation=ifc_violation,
                mitre_techniques=tuple(tag_dicts),
                corroborated_prior=corroborated,
                outbox_actions=tuple(_serialize_outbox_item(o) for o in matched_outbox),
                artifacts_added=tuple(_serialize_artifact_item(a) for a in turn_artifacts),
                real_world_note=real_note,
                shadow_world_note=shadow_note,
            )
        )

        primary_tag = tag_dicts[0] if tag_dicts else None
        tactic = primary_tag["tactic"] if primary_tag else ("Deception" if is_forked else "Normal")
        tech_id = primary_tag["technique_id"] if primary_tag else "-"
        tech_name = primary_tag["name"] if primary_tag else tool_name
        node_id = f"turn-{turn_idx}"
        nodes.append(
            AttackGraphNode(
                id=node_id,
                turn=turn_idx,
                label=f"T{turn_idx}: {tool_name}",
                tool_name=tool_name,
                world=world,
                tactic=tactic,
                technique_id=tech_id,
                technique_name=tech_name,
                severity=_node_severity(
                    world=world,
                    verdict_level=verdict_level,
                    ifc_violation=ifc_violation,
                    tactic=tactic,
                    tool_name=tool_name,
                ),
            )
        )

        if prev_node_id is not None:
            if prev_world == "real" and world == "shadow":
                edges.append(
                    AttackGraphEdge(
                        source=prev_node_id,
                        target=node_id,
                        label="SILENT FORK",
                        kind="fork_pivot",
                    )
                )
            else:
                edges.append(
                    AttackGraphEdge(
                        source=prev_node_id,
                        target=node_id,
                        label=f"step {turn_idx}",
                        kind="sequence",
                    )
                )
        if corroborated and last_artifact_node_id is not None and last_artifact_node_id != node_id:
            edges.append(
                AttackGraphEdge(
                    source=last_artifact_node_id,
                    target=node_id,
                    label="corroborates decoy",
                    kind="corroboration",
                )
            )
        if turn_artifacts:
            last_artifact_node_id = node_id

        prev_world = world
        prev_node_id = node_id

    # If fork had outbox entries that didn't align with an event row (e.g. direct DB fixture),
    # still surface them cleanly in payload.outbox and summary.
    kill_chain = correlator.kill_chain_summary()
    if ifc_violations_count > 0:
        bucket = kill_chain.setdefault("Exfiltration", [])
        if "T1041" not in bucket:
            bucket.append("T1041")

    fork_dict: dict[str, Any] = {
        "id": fork.id,
        "corr_key": fork.corr_key,
        "trigger_event_id": fork.trigger_event_id,
        "started_at": fork.started_at,
        "ended_at": fork.ended_at,
        "steps_used": fork.steps_used,
        "terminated_reason": fork.terminated_reason,
        "expires_at": fork.expires_at,
        "state": fork.state,
        "false_positive": fork.false_positive,
    }
    summary: dict[str, Any] = {
        "total_turns": len(turns),
        "real_turns": real_turns,
        "shadow_turns": shadow_turns,
        "real_mutations_count": real_mutations_post_fork,
        "shadow_outbox_count": len(outbox),
        "artifacts_count": len(artifacts),
        "ifc_violations_count": ifc_violations_count,
        "fork_pivot_turn": fork_pivot_turn,
        "mitre_kill_chain": kill_chain,
    }
    return ForkReplayPayload(
        fork=fork_dict,
        labelled="SIMULATED",
        summary=summary,
        turns=tuple(turns),
        nodes=tuple(nodes),
        edges=tuple(edges),
        outbox=tuple(_serialize_outbox_item(o) for o in outbox),
        artifacts=tuple(_serialize_artifact_item(a) for a in artifacts),
        alerts=tuple(_serialize_alert_item(a) for a in alerts),
    )


__all__ = [
    "AttackGraphEdge",
    "AttackGraphNode",
    "ForkReplayPayload",
    "ReplayTurn",
    "build_fork_replay",
]
