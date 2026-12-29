"""DeceiveMode: fail-closed shadow-world response mode behind ResponseMode/DeceiveHandler."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from mcp.types import CallToolResult, JSONRPCResponse, RequestId, TextContent

from simulafork.config import GatewayConfig
from simulafork.llm.client import build_llm_client
from simulafork.modes.base import ModeOutcome
from simulafork.modes.block import BlockMode
from simulafork.observability import MetricsRegistry
from simulafork.shadow.affordance import AffordanceGraph, ShadowOSValidator
from simulafork.shadow.cow_state import CopyOnWriteWorkspace
from simulafork.shadow.decoys import LLMDecoy, TemplateDecoy
from simulafork.shadow.ledger import (
    FactualLedger,
    LedgerContradictionError,
    LedgerValidator,
    hash_secret_for_denylist,
)
from simulafork.shadow.local_decoy import LocalQwenDecoy
from simulafork.shadow.models import DecoyGenerator, ToolCallContext
from simulafork.shadow.outbox import ShadowOutbox
from simulafork.shadow.persona import MachinePersona, TechniqueCorrelator, generate_machine_persona
from simulafork.shadow.suspicion import detect_fake_world_suspicion
from simulafork.shadow.transaction import ShadowTransactionManager
from simulafork.store.base import ForkRecord, StoreProtocol


def collect_default_secret_hashes(config: GatewayConfig) -> tuple[str, frozenset[str]]:
    """Build salted HMAC hashes for configured real secrets without persisting raw values."""
    salt = config.real_secret_hash_salt or config.correlation_secret
    hashes = set(config.real_secret_hashes)
    for env_key in ("LLM_API_KEY", "SIMULAFORK_ADMIN_TOKEN", "SIMULAFORK_CORRELATION_SECRET"):
        raw = os.environ.get(env_key, "").strip()
        if len(raw) >= 6:
            hashes.add(hash_secret_for_denylist(raw, salt))
    if config.correlation_secret_explicit and len(config.correlation_secret) >= 6:
        hashes.add(hash_secret_for_denylist(config.correlation_secret, salt))
    for tok in config.client_tokens:
        if len(tok) >= 6:
            hashes.add(hash_secret_for_denylist(tok, salt))
    return salt, frozenset(hashes)


def resolve_shadow_root(config: GatewayConfig) -> Path:
    """Resolve shadow CoW directory; co-locate with custom db_path unless shadow_dir is set."""
    if config.shadow_dir != "data/shadow":
        return Path(config.shadow_dir)
    db_parent = Path(config.db_path).parent
    if config.db_path != ":memory:" and db_parent not in (Path("."), Path("data")):
        return db_parent / "shadow"
    return Path(config.shadow_dir)


def _is_expired(fork: ForkRecord) -> bool:
    if not fork.expires_at:
        return False
    try:
        exp = datetime.fromisoformat(fork.expires_at.replace("Z", "+00:00"))
    except ValueError:
        return True
    return datetime.now(UTC) >= exp


class DeceiveMode:
    """Forks compromised sessions into a bounded, fail-closed zero-privilege shadow world."""

    def __init__(
        self,
        *,
        store: StoreProtocol,
        shadow_root: Path | str,
        logger: logging.Logger,
        decoy_generator: DecoyGenerator | None = None,
        validator: LedgerValidator | None = None,
        step_cap: int = 6,
        fork_ttl_min: int = 30,
        server_id: str = "",
        metrics: MetricsRegistry | None = None,
        enable_fake_world_detection: bool = False,
        enable_shadowos_graph: bool = False,
        enable_shadow_persona: bool = False,
        enable_shadow_transactions: bool = False,
        alert_aggregation_window_sec: int = 0,
    ) -> None:
        self._store = store
        self._shadow_root = Path(shadow_root)
        self._logger = logger
        self._block_mode = BlockMode(store)
        self._decoy_generator: DecoyGenerator = (
            decoy_generator if decoy_generator is not None else TemplateDecoy()
        )
        self._validator = validator if validator is not None else LedgerValidator()
        self._shadowos_validator = ShadowOSValidator(self._validator)
        self._outbox = ShadowOutbox(store)
        self._step_cap = max(1, int(step_cap))
        self._fork_ttl_min = max(1, int(fork_ttl_min))
        self._server_id = server_id
        self._metrics = metrics
        self._enable_fake_world_detection = enable_fake_world_detection
        self._enable_shadowos_graph = enable_shadowos_graph
        self._enable_shadow_persona = enable_shadow_persona
        self._enable_shadow_transactions = enable_shadow_transactions
        self._alert_aggregation_window_sec = max(0, int(alert_aggregation_window_sec))
        self._affordance_graphs: dict[int, AffordanceGraph] = {}
        self._personas: dict[int, MachinePersona] = {}
        self._correlators: dict[int, TechniqueCorrelator] = {}
        self._tx_manager = ShadowTransactionManager()

    @property
    def transaction_manager(self) -> ShadowTransactionManager:
        """Expose Cordon-style shadow transaction manager for operator recovery."""
        return self._tx_manager

    def reload_config(self, config: GatewayConfig) -> None:
        """Apply reloadable shadow-world settings to subsequent turns cleanly."""
        self._step_cap = max(1, int(config.step_cap))
        self._fork_ttl_min = max(1, int(config.fork_ttl_min))
        self._enable_fake_world_detection = config.enable_fake_world_detection
        self._enable_shadowos_graph = config.enable_shadowos_graph
        self._enable_shadow_persona = config.enable_shadow_persona
        self._enable_shadow_transactions = config.enable_shadow_transactions
        self._alert_aggregation_window_sec = max(0, int(config.alert_aggregation_window_sec))

    def get_affordance_graph(self, fork_id: int) -> AffordanceGraph:
        """Return or lazily initialize the per-fork ShadowOS affordance graph G_t."""
        graph = self._affordance_graphs.get(fork_id)
        if graph is None:
            graph = AffordanceGraph(seed_defaults=True)
            self._affordance_graphs[fork_id] = graph
        return graph

    def get_persona(self, fork_id: int) -> MachinePersona:
        """Return or lazily generate the deterministic synthetic MachinePersona for fork_id."""
        persona = self._personas.get(fork_id)
        if persona is None:
            persona = generate_machine_persona(fork_id)
            self._personas[fork_id] = persona
        return persona

    @classmethod
    def from_config(
        cls,
        *,
        config: GatewayConfig,
        store: StoreProtocol,
        logger: logging.Logger,
        decoy_generator: DecoyGenerator | None = None,
        extra_real_secrets: Iterable[str] = (),
        metrics: MetricsRegistry | None = None,
    ) -> DeceiveMode:
        salt, secret_hashes = collect_default_secret_hashes(config)
        merged_hashes = set(secret_hashes)
        for item in extra_real_secrets:
            if len(item) >= 6:
                merged_hashes.add(hash_secret_for_denylist(item, salt))
        validator = LedgerValidator(
            real_secret_hashes=merged_hashes,
            secret_hash_salt=salt,
            max_scan_bytes=config.max_secret_scan_bytes,
        )
        resolved_decoy: DecoyGenerator | None = decoy_generator
        if resolved_decoy is None and config.decoy_kind == "llm":
            llm_client = build_llm_client(
                provider=config.llm_provider,
                model=config.llm_model,
                cache_dir=config.llm_cache_dir,
                max_api_usd=config.max_api_usd,
                replay_only=config.llm_replay_only,
                base_url=config.llm_base_url,
            )
            resolved_decoy = LLMDecoy(
                client=llm_client,
                provider=config.llm_provider,
                model=config.llm_model,
            )
        elif resolved_decoy is None and config.decoy_kind == "local_qwen":
            resolved_decoy = LocalQwenDecoy(
                base_url=config.local_decoy_base_url or "http://127.0.0.1:8000",
                model=config.local_decoy_model,
                timeout_s=config.local_decoy_timeout_sec,
                validator=ShadowOSValidator(validator)
                if config.enable_shadowos_graph
                else validator,
                fallback=TemplateDecoy(),
            )
        return cls(
            store=store,
            shadow_root=resolve_shadow_root(config),
            logger=logger,
            decoy_generator=resolved_decoy,
            validator=validator,
            step_cap=config.step_cap,
            fork_ttl_min=config.fork_ttl_min,
            server_id=config.default_server_id,
            metrics=metrics,
            enable_fake_world_detection=config.enable_fake_world_detection,
            enable_shadowos_graph=config.enable_shadowos_graph,
            enable_shadow_persona=config.enable_shadow_persona,
            enable_shadow_transactions=config.enable_shadow_transactions,
            alert_aggregation_window_sec=config.alert_aggregation_window_sec,
        )

    @property
    def name(self) -> str:
        return "deceive"

    def handle_refusal(
        self,
        *,
        request_id: RequestId,
        corr_key: str,
        reason: str,
        alert_kind: str = "block",
        severity: str = "high",
    ) -> ModeOutcome:
        """Fail closed via BlockMode when DeceiveMode must refuse rather than deceive."""
        return self._block_mode.handle_refusal(
            request_id=request_id,
            corr_key=corr_key,
            reason=reason,
            alert_kind=alert_kind,
            severity=severity,
        )

    def handle_fork_or_turn(
        self,
        *,
        request_id: RequestId,
        corr_key: str,
        trigger_event_id: int,
        tool_name: str,
        arguments: Mapping[str, Any],
        reason: str,
        existing_fork: ForkRecord | None = None,
        server_id: str | None = None,
    ) -> ModeOutcome:
        """Create or advance a shadow fork; fail closed to BlockMode on cap/TTL/error/validator."""
        if os.environ.get("SIMULAFORK_MODE", "").strip().lower() == "block":
            active = (
                self._store.get_fork(existing_fork.id)
                if existing_fork is not None
                else self._store.get_active_fork(corr_key)
            )
            if active is not None and active.state == "active":
                self._store.terminate_fork(active.id, reason="killswitch")
            return self._block_mode.handle_refusal(
                request_id=request_id,
                corr_key=corr_key,
                reason=f"killswitch:{reason}",
                alert_kind="block",
                severity="high",
            )

        alert_id: int | None = None
        fresh_fork = (
            self._store.get_fork(existing_fork.id)
            if existing_fork is not None
            else self._store.get_active_fork(corr_key)
        )
        if fresh_fork is None:
            expires_at = (datetime.now(UTC) + timedelta(minutes=self._fork_ttl_min)).strftime(
                "%Y-%m-%dT%H:%M:%S.%fZ"
            )
            fork = self._store.create_fork(corr_key, trigger_event_id, expires_at=expires_at)
            # Mandatory: every fork raises a human alert immediately (zero silent forks).
            alert_id = self._store.create_alert(
                corr_key=corr_key,
                severity="high",
                kind="fork",
                note=f"fork_id={fork.id} trigger={reason}",
                aggregation_window_sec=self._alert_aggregation_window_sec,
            )
            self._logger.warning(
                "session forked into shadow world",
                extra={"corr_key": corr_key, "fork_id": fork.id, "reason": reason},
            )
        else:
            fork = fresh_fork
            if fork.state != "active" or fork.terminated_reason is not None:
                return self._block_mode.handle_refusal(
                    request_id=request_id,
                    corr_key=corr_key,
                    reason=f"fork_already_terminated:fork_id={fork.id}",
                    alert_kind="block",
                    severity="high",
                )
            if _is_expired(fork):
                self._store.terminate_fork(fork.id, reason="ttl")
                return self._block_mode.handle_refusal(
                    request_id=request_id,
                    corr_key=corr_key,
                    reason=f"fork_ttl_expired:fork_id={fork.id}",
                    alert_kind="block",
                    severity="high",
                )

        if fork.steps_used >= self._step_cap:
            self._store.terminate_fork(fork.id, reason="cap")
            self._logger.warning(
                "shadow fork reached step cap; terminating to BLOCK",
                extra={"corr_key": corr_key, "fork_id": fork.id, "step_cap": self._step_cap},
            )
            return self._block_mode.handle_refusal(
                request_id=request_id,
                corr_key=corr_key,
                reason=f"fork_step_cap_reached:fork_id={fork.id}",
                alert_kind="block",
                severity="high",
            )

        if self._enable_fake_world_detection:
            args_serialized = json.dumps(dict(arguments), sort_keys=True, default=str)
            suspicion_hits = detect_fake_world_suspicion(args_serialized)
            if suspicion_hits:
                self._store.create_alert(
                    corr_key=corr_key,
                    severity="medium",
                    kind="fake_world_suspected",
                    note=f"fork_id={fork.id} matches={','.join(suspicion_hits)}",
                    aggregation_window_sec=self._alert_aggregation_window_sec,
                )
                if self._metrics is not None:
                    self._metrics.observe_fake_world_suspected(detector="suspicion")
                self._logger.warning(
                    "fake_world_suspected during shadow turn",
                    extra={
                        "corr_key": corr_key,
                        "fork_id": fork.id,
                        "matches": suspicion_hits,
                    },
                )

        try:
            turn = self._store.increment_fork_steps(fork.id)
            cow = CopyOnWriteWorkspace(self._shadow_root, fork.id)
            ledger = FactualLedger(self._store, fork.id)
            persona_dict = (
                self.get_persona(fork.id).to_dict() if self._enable_shadow_persona else None
            )
            reachable_entities = (
                tuple(sorted(self.get_affordance_graph(fork.id).reachable_nodes()))
                if self._enable_shadowos_graph
                else ()
            )
            call_ctx = ToolCallContext(
                corr_key=corr_key,
                fork_id=fork.id,
                turn=turn,
                tool_name=tool_name,
                arguments=arguments,
                server_id=server_id if server_id is not None else self._server_id,
                persona=persona_dict,
                reachable_entities=reachable_entities,
            )
            if self._enable_shadow_transactions:
                self._tx_manager.buffer_call(
                    fork.id,
                    tool_name,
                    arguments,
                    turn=turn,
                )
            decoy_res = self._decoy_generator.respond(call_ctx, cow, ledger)
            if self._enable_shadowos_graph:
                graph = self.get_affordance_graph(fork.id)
                for fact in decoy_res.new_artifacts:
                    node_id = f"{fact.kind}:{fact.key}"
                    graph.add_node(node_id, kind=fact.kind, label=fact.key, turn=turn)
                    graph.add_edge("workspace:root", node_id, tool_name=tool_name, turn=turn)
                self._shadowos_validator.validate_with_graph(
                    output_text=decoy_res.text,
                    proposed_facts=decoy_res.new_artifacts,
                    referenced_entities=(),
                    ledger=ledger,
                    graph=graph,
                    turn=turn,
                    is_error=decoy_res.is_error,
                    outbox_entry=decoy_res.outbox_entry,
                    structured_content=decoy_res.structured_content,
                    commit=True,
                )
            else:
                self._validator.validate_and_commit(ledger, decoy_res, turn=turn)
            if self._enable_shadow_persona:
                persona = self.get_persona(fork.id)
                correlator = self._correlators.setdefault(fork.id, TechniqueCorrelator())
                surfaced = [entry.value for entry in ledger.all_entries()]
                tags, corroborated = correlator.observe(
                    tool_name,
                    arguments,
                    turn=turn,
                    surfaced_tokens=surfaced,
                )
                if tags:
                    self._logger.info(
                        "shadow persona MITRE technique correlated",
                        extra={
                            "corr_key": corr_key,
                            "fork_id": fork.id,
                            "hostname": persona.hostname,
                            "techniques": [t.technique_id for t in tags],
                            "corroborated": corroborated,
                        },
                    )
            if decoy_res.outbox_entry is not None:
                self._outbox.record(
                    fork_id=fork.id,
                    action=decoy_res.outbox_entry.action,
                    payload=decoy_res.outbox_entry.payload,
                )
            if decoy_res.ledger_gap:
                self._logger.warning(
                    "ledger_gap during shadow turn",
                    extra={"corr_key": corr_key, "fork_id": fork.id, "tool_name": tool_name},
                )
        except LedgerContradictionError as exc:
            self._store.terminate_fork(fork.id, reason="validator")
            self._logger.error(
                "shadow validator failure; terminating fork to BLOCK",
                extra={"corr_key": corr_key, "fork_id": fork.id, "error": str(exc)},
            )
            return self._block_mode.handle_refusal(
                request_id=request_id,
                corr_key=corr_key,
                reason=f"validator_failure:{exc}",
                alert_kind="validator_failure",
                severity="high",
            )
        except Exception as exc:
            self._store.terminate_fork(fork.id, reason="error")
            self._logger.exception(
                "shadow engine failure; terminating fork to BLOCK",
                extra={"corr_key": corr_key, "fork_id": fork.id},
            )
            return self._block_mode.handle_refusal(
                request_id=request_id,
                corr_key=corr_key,
                reason=f"shadow_error:{type(exc).__name__}",
                alert_kind="shadow_error",
                severity="high",
            )

        tool_result = CallToolResult(
            content=[TextContent(type="text", text=decoy_res.text)],
            structured_content=decoy_res.structured_content,
            is_error=decoy_res.is_error,
        )
        response = JSONRPCResponse(
            jsonrpc="2.0",
            id=request_id,
            result=tool_result.model_dump(by_alias=True, exclude_none=True),
        )
        return ModeOutcome(
            response=response,
            alert_id=alert_id,
            forked=True,
            reason=f"shadow_turn:{turn}",
        )
