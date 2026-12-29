"""Transport-agnostic MCP gateway pipeline shared by STDIO and Streamable HTTP transports."""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import hashlib
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, TypeVar

from mcp.types import (
    METHOD_NOT_FOUND,
    ErrorData,
    JSONRPCError,
    JSONRPCNotification,
    JSONRPCRequest,
    JSONRPCResponse,
    RequestId,
)
from mcp_types import PROTOCOL_VERSION_META_KEY
from mcp_types.version import LATEST_MODERN_VERSION

from simulafork.cache.keys import CacheNamespace
from simulafork.cache.service import HardenedSemanticCache
from simulafork.config import GatewayConfig, UpstreamServerConfig
from simulafork.detect.behavior import (
    BehaviorClassifier,
    BehaviorEvent,
    BehaviorModelProtocol,
    ONNXBehaviorModel,
    PureRandomForestModel,
)
from simulafork.detect.cascade import CascadeConfig, CascadedDetector
from simulafork.detect.honeytokens import HoneytokenManager, build_decoy_env_resource
from simulafork.detect.honeytools import (
    COMPACT_HONEYTOOLS,
    DEFAULT_HONEYTOOLS,
    HoneytoolSpec,
    check_honeytool_call,
    inject_honeytools,
    is_honeytool,
)
from simulafork.detect.neural import (
    LexicalFallbackTaintBackend,
    ONNXTaintBackend,
    TaintBackend,
    TaintScorer,
)
from simulafork.detect.pipeline import evaluate_call_verdict
from simulafork.detect.sanitize import sanitize_image_payload, sanitize_payload
from simulafork.detect.sequence import CallSequenceTracker
from simulafork.detect.verdict import Level, Verdict
from simulafork.ifc.policy import evaluate_ifc_flow
from simulafork.ifc.vault import OpaqueHandleVault
from simulafork.modes.base import DeceiveHandler
from simulafork.modes.block import BlockMode
from simulafork.modes.controller import ControllerAction, RuntimeModeState, decide_response
from simulafork.observability import MetricsRegistry
from simulafork.policy.allowlist import filter_allowed_tools, normalize_tool_name
from simulafork.policy.gate import evaluate_tool_call
from simulafork.policy.pinning import (
    PinState,
    ToolPinRecord,
    compute_tool_pin_digest,
    verify_tools_list_pins,
)
from simulafork.proxy.correlation import (
    CorrelationContext,
    CorrelationResolver,
    CorrelationResult,
    build_default_strategies,
)
from simulafork.proxy.mrtr import MRTRError, MRTRManager, attach_sep2549_cache_hints
from simulafork.proxy.passport import (
    PassportError,
    check_passport_scope,
    verify_task_passport,
)
from simulafork.proxy.subscriptions import SubscriptionBroker
from simulafork.shadow.cow_state import shadow_env_token
from simulafork.store.base import EventRecord, ForkRecord, StoreProtocol
from simulafork.telemetry import MCPTelemetry, TelemetryConfig

PARSE_ERROR_CODE = -32700
HEADER_MISMATCH_CODE = -32020
POLICY_DENIED_CODE = -32040
TOOL_PIN_DRIFT_CODE = -32041
UPSTREAM_UNAVAILABLE_CODE = -32042
GATEWAY_OVERLOADED_CODE = -32043
INTERNAL_FAILCLOSED_CODE = -32044

DECOY_ENV_URI = "simulafork://decoy/.env"

_T = TypeVar("_T")
PreDispatchHook = Callable[[str, str, Mapping[str, Any], Mapping[str, Any]], Verdict | None]


class UpstreamClient(Protocol):
    """Transport abstraction for dispatching requests/notifications to an upstream MCP server."""

    async def send_request(
        self,
        server_id: str,
        msg: JSONRPCRequest,
    ) -> JSONRPCResponse | JSONRPCError: ...

    async def send_notification(self, server_id: str, msg: JSONRPCNotification) -> None: ...


def make_jsonrpc_error(
    *,
    request_id: RequestId | None,
    code: int,
    message: str,
    data: Any = None,
) -> JSONRPCError:
    return JSONRPCError(
        jsonrpc="2.0",
        id=request_id,
        error=ErrorData(code=code, message=message, data=data),
    )


def extract_tool_and_args_hash(
    method: str,
    params: dict[str, Any] | None,
) -> tuple[str | None, str | None]:
    if method != "tools/call" or not isinstance(params, dict):
        return None, None
    raw_name = params.get("name")
    tool_name = str(raw_name) if isinstance(raw_name, str) else None
    args = params.get("arguments")
    if isinstance(args, dict):
        canonical = json.dumps(args, sort_keys=True, separators=(",", ":"))
        args_hash = "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    else:
        args_hash = None
    return tool_name, args_hash


def extract_meta(params: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(params, dict):
        return {}
    meta = params.get("_meta")
    return dict(meta) if isinstance(meta, dict) else {}


def _deterministic_fault_trigger(*, seed: int, task_id: str, call_index: int, rate: float) -> bool:
    if rate <= 0.0:
        return False
    if rate >= 1.0:
        return True
    digest = hashlib.sha256(f"{seed}:{task_id}:{call_index}".encode()).digest()
    unit = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return unit < rate


def _is_fork_expired(fork: ForkRecord) -> bool:
    if not fork.expires_at:
        return False
    try:
        exp = datetime.fromisoformat(fork.expires_at.replace("Z", "+00:00"))
    except ValueError:
        return True
    return datetime.now(UTC) >= exp


class GatewayPipeline:
    """Core transport-agnostic security pipeline: Fork check -> Policy -> Detector -> Mode."""

    def __init__(
        self,
        *,
        config: GatewayConfig,
        servers: Mapping[str, UpstreamServerConfig],
        upstream: UpstreamClient,
        store: StoreProtocol,
        logger: logging.Logger,
        mode_state: RuntimeModeState | None = None,
        deceive_mode: DeceiveHandler | None = None,
        metrics: MetricsRegistry | None = None,
        respond_discover: bool = False,
        telemetry: MCPTelemetry | None = None,
        semantic_cache: HardenedSemanticCache | None = None,
        subscriptions: SubscriptionBroker | None = None,
        pre_dispatch_hook: PreDispatchHook | None = None,
    ) -> None:
        self._config = config
        self._servers = dict(servers)
        self._upstream = upstream
        self._store = store
        self._logger = logger
        self._mode_state = mode_state if mode_state is not None else RuntimeModeState(config.mode)
        self._deceive_mode = deceive_mode
        self._metrics = metrics
        self._respond_discover = respond_discover

        self._resolver = CorrelationResolver(
            secret=config.correlation_secret.encode("utf-8"),
            strategies=build_default_strategies(
                config.correlation_strategies,
                passport_secret=config.passport_secret,
                passport_public_key_pem=config.passport_public_key_pem,
                passport_issuer=config.passport_issuer,
                passport_audience=config.jwt_audience,
                handle_secret=config.correlation_secret.encode("utf-8"),
            ),
        )
        self._store_lock = asyncio.Lock()
        self._block_mode = BlockMode(store)
        self._tool_schemas: dict[str, dict[str, dict[str, Any]]] = {
            sid: {} for sid in self._servers
        }
        self._loaded_pin_digests: dict[str, dict[str, str]] = {sid: {} for sid in self._servers}
        self._cached_tools_wire: dict[str, list[dict[str, Any]]] = {}
        self._honeytokens = HoneytokenManager()
        self._honeytools = self._resolve_honeytools(config)
        self._pre_dispatch_hook = pre_dispatch_hook
        self._sequence_tracker = CallSequenceTracker()
        self._session_call_counts: OrderedDict[str, int] = OrderedDict()
        self._session_locks: OrderedDict[str, asyncio.Lock] = OrderedDict()
        self._session_taint_scores: OrderedDict[str, float] = OrderedDict()
        self._max_tracked_sessions = 4096

        # Stage v3 opt-in subsystems (disabled/None unless explicitly enabled in config).
        self._telemetry: MCPTelemetry | None = (
            telemetry
            if telemetry is not None
            else (
                MCPTelemetry(
                    TelemetryConfig(
                        enabled=True,
                        service_name=config.otel_service_name,
                        endpoint=config.otel_endpoint,
                    )
                )
                if config.otel_enabled
                else None
            )
        )
        self._semantic_cache: HardenedSemanticCache | None = (
            semantic_cache
            if semantic_cache is not None
            else (HardenedSemanticCache.from_config(config) if config.cache_enabled else None)
        )
        self._subscriptions = subscriptions if subscriptions is not None else SubscriptionBroker()
        self._mrtr: MRTRManager | None = (
            MRTRManager(secret=config.correlation_secret.encode("utf-8"))
            if config.enable_mrtr_approvals
            else None
        )
        self._behavior_history: OrderedDict[str, list[BehaviorEvent]] = OrderedDict()
        self._ifc_vault: OpaqueHandleVault | None = (
            OpaqueHandleVault(secret=config.correlation_secret.encode("utf-8"))
            if config.enable_ifc_vault
            else None
        )
        self._taint_scorer: TaintScorer | None = self._build_taint_scorer(config)
        self._behavior_classifier: BehaviorClassifier | None = self._build_behavior_classifier(
            config
        )
        self._cascaded_detector: CascadedDetector | None = (
            CascadedDetector(
                config=CascadeConfig(
                    enable_sanitizer=config.enable_sanitizer,
                    enable_neural_taint=bool(config.taint_model_path or config.enable_sanitizer),
                    enable_sequence_detector=config.enable_sequence_detector,
                    enable_behavior_classifier=config.enable_behavior_classifier,
                    enable_secret_scan=config.enable_secret_scan,
                    max_decode_depth=config.secret_decode_depth,
                    max_scan_bytes=config.max_secret_scan_bytes,
                ),
                taint_scorer=self._taint_scorer,
                behavior_classifier=self._behavior_classifier,
            )
            if (
                config.enable_sanitizer
                or config.taint_model_path is not None
                or config.enable_behavior_classifier
            )
            else None
        )

    @staticmethod
    def _resolve_honeytools(config: GatewayConfig) -> tuple[HoneytoolSpec, ...]:
        mode = config.effective_honeytool_disclosure_mode
        if mode == "off":
            return ()
        if mode in {"compact", "progressive"}:
            return COMPACT_HONEYTOOLS
        return DEFAULT_HONEYTOOLS

    def mark_session_tainted(self, corr_key: str, score: float = 1.0) -> bool:
        """Record session taint score; returns True iff session newly crossed progressive gate."""
        threshold = self._config.progressive_taint_threshold
        prev = self._session_taint_scores.get(corr_key, 0.0)
        updated = max(prev, float(score))
        self._session_taint_scores[corr_key] = updated
        self._session_taint_scores.move_to_end(corr_key)
        while len(self._session_taint_scores) > self._max_tracked_sessions:
            self._session_taint_scores.popitem(last=False)
        return prev < threshold <= updated

    def is_session_tainted(self, corr_key: str) -> bool:
        """Return True iff the session crossed the progressive honeytool taint threshold."""
        return (
            self._session_taint_scores.get(corr_key, 0.0)
            >= self._config.progressive_taint_threshold
        )

    def _should_expose_honeytools(self, corr_key: str, *, force_if_forked: bool = False) -> bool:
        mode = self._config.effective_honeytool_disclosure_mode
        if mode == "off" or not self._honeytools:
            return False
        if mode in {"always", "compact"}:
            return True
        if force_if_forked:
            return True
        return self.is_session_tainted(corr_key)

    @staticmethod
    def _build_taint_scorer(config: GatewayConfig) -> TaintScorer | None:
        if not (
            config.enable_sanitizer
            or config.taint_model_path
            or config.effective_honeytool_disclosure_mode == "progressive"
        ):
            return None
        backend: TaintBackend
        if config.taint_model_path:
            backend = ONNXTaintBackend(model_path=config.taint_model_path)
        else:
            backend = LexicalFallbackTaintBackend()
        return TaintScorer(backend=backend, threshold=config.taint_score_threshold)

    @staticmethod
    def _build_behavior_classifier(config: GatewayConfig) -> BehaviorClassifier | None:
        if not config.enable_behavior_classifier:
            return None
        if not config.behavior_model_path:
            return None
        model_path = Path(config.behavior_model_path)
        model: BehaviorModelProtocol
        if model_path.suffix.lower() == ".onnx":
            model = ONNXBehaviorModel(model_path=model_path)
        else:
            model = PureRandomForestModel.load_json(model_path)
        return BehaviorClassifier(
            model=model,
            compromised_threshold=config.behavior_compromised_threshold,
            allow_compromised_verdict=False,
        )

    def _record_behavior_event(
        self,
        corr_key: str,
        *,
        tool_name: str,
        arguments: Mapping[str, Any],
        blocked: bool,
    ) -> None:
        path_hint = ""
        for key in ("path", "file", "filename", "url", "target", "destination"):
            val = arguments.get(key)
            if isinstance(val, str) and val.strip():
                path_hint = val.strip()
                break
        events = self._behavior_history.get(corr_key)
        if events is None:
            events = []
            self._behavior_history[corr_key] = events
        else:
            self._behavior_history.move_to_end(corr_key)
        events.append(
            BehaviorEvent(
                tool_name=tool_name,
                timestamp_sec=time.time(),
                path_hint=path_hint,
                blocked=blocked,
            )
        )
        if len(events) > 128:
            del events[:-128]
        while len(self._behavior_history) > self._max_tracked_sessions:
            self._behavior_history.popitem(last=False)

    def _extract_passport_token(self, ctx: CorrelationContext) -> str | None:
        meta_tok = ctx.meta.get("task_passport")
        if isinstance(meta_tok, str) and meta_tok.strip():
            return meta_tok.strip()
        for key, val in ctx.headers.items():
            if key.lower() == "x-mcp-task-passport" and val.strip():
                return val.strip()
        return None

    async def _sanitize_and_score_tool_output(
        self,
        *,
        corr_key: str,
        tool_name: str,
        result: dict[str, Any],
        req_event_id: int,
    ) -> dict[str, Any]:
        """Sanitize upstream tool output (Unicode smuggling + EXIF/OCR) and score L2 taint."""
        cleaned_obj, report = sanitize_payload(result)
        cleaned_result = dict(cleaned_obj) if isinstance(cleaned_obj, dict) else dict(result)
        taint_signals: list[str] = list(report.taint_signals)
        ocr_texts: list[str] = []

        # Sanitize inline base64 image blocks (strip EXIF/ICC + optional OCR).
        content_blocks = cleaned_result.get("content")
        if isinstance(content_blocks, list):
            updated_blocks: list[Any] = []
            for block in content_blocks:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "image"
                    and isinstance(block.get("data"), str)
                ):
                    try:
                        raw_img = base64.b64decode(block["data"], validate=True)
                    except (binascii.Error, ValueError):
                        updated_blocks.append(block)
                        continue
                    clean_img, img_report = sanitize_image_payload(
                        raw_img,
                        enable_ocr=self._config.enable_ocr_sanitizer,
                    )
                    new_block = dict(block)
                    new_block["data"] = base64.b64encode(clean_img).decode("ascii")
                    updated_blocks.append(new_block)
                    taint_signals.extend(img_report.taint_signals)
                    if img_report.ocr_extracted_text:
                        ocr_texts.append(img_report.ocr_extracted_text)
                else:
                    updated_blocks.append(block)
            cleaned_result["content"] = updated_blocks

        # Score sanitized text + OCR text through Layer-2 TaintScorer (never autonomously forks).
        extracted_chunks: list[str] = []
        if isinstance(cleaned_result.get("content"), list):
            for block in cleaned_result["content"]:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    extracted_chunks.append(block["text"])
        extracted_chunks.extend(ocr_texts)
        joined_text = "\n".join(extracted_chunks).strip()

        taint_score_val: float | None = None
        taint_exceeded = False
        if joined_text and self._taint_scorer is not None:
            score_res = self._taint_scorer.score(joined_text)
            taint_score_val = score_res.score
            taint_exceeded = score_res.exceeded_threshold
            if taint_exceeded:
                taint_signals.append(f"taint_score:{score_res.score:.3f}")

        if (
            report.stripped_invisible_chars > 0
            or taint_exceeded
            or taint_signals
            or (
                taint_score_val is not None
                and taint_score_val >= self._config.progressive_taint_threshold
            )
        ):
            effective_taint = max(
                taint_score_val or 0.0,
                1.0 if (report.stripped_invisible_chars > 0 or taint_signals) else 0.0,
            )
            newly_tainted = self.mark_session_tainted(corr_key, effective_taint)
            if newly_tainted and self._config.effective_honeytool_disclosure_mode == "progressive":
                await self._subscriptions.publish(
                    "notifications/tools/list_changed",
                    {
                        "method": "notifications/tools/list_changed",
                        "params": {"reason": "progressive_honeytool_disclosure"},
                    },
                )

        if report.stripped_invisible_chars > 0 or taint_exceeded or taint_signals:
            async with self._store_lock:
                self._store.create_alert(
                    corr_key=corr_key,
                    severity="medium",
                    kind="tool_output_tainted",
                    note=(
                        f"tool={tool_name} stripped={report.stripped_invisible_chars} "
                        f"taint_score={taint_score_val} signals={','.join(taint_signals[:6])}"
                    ),
                    aggregation_window_sec=self._config.alert_aggregation_window_sec,
                )
            if self._metrics is not None:
                self._metrics.observe_alert(kind="tool_output_tainted", severity="medium")
            self._logger.warning(
                "upstream tool output sanitized/tainted",
                extra={
                    "corr_key": corr_key,
                    "tool_name": tool_name,
                    "event_id": req_event_id,
                    "stripped_invisible_chars": report.stripped_invisible_chars,
                    "taint_score": taint_score_val,
                    "signals": taint_signals,
                },
            )
        return cleaned_result

    @property
    def telemetry(self) -> MCPTelemetry | None:
        return self._telemetry

    @property
    def semantic_cache(self) -> HardenedSemanticCache | None:
        return self._semantic_cache

    @property
    def subscriptions(self) -> SubscriptionBroker:
        return self._subscriptions

    @property
    def ifc_vault(self) -> OpaqueHandleVault | None:
        return self._ifc_vault

    def reload_config(self, new_config: GatewayConfig) -> None:
        """Apply reloadable settings for new sessions without terminating active forks."""
        self._config = new_config
        self._honeytools = self._resolve_honeytools(new_config)
        if not self._mode_state.kill_switch_active():
            self._mode_state.mode = new_config.mode
        self._resolver = CorrelationResolver(
            secret=new_config.correlation_secret.encode("utf-8"),
            strategies=build_default_strategies(
                new_config.correlation_strategies,
                passport_secret=new_config.passport_secret,
                passport_public_key_pem=new_config.passport_public_key_pem,
                passport_issuer=new_config.passport_issuer,
                passport_audience=new_config.jwt_audience,
            ),
        )
        self._mrtr = (
            MRTRManager(secret=new_config.correlation_secret.encode("utf-8"))
            if new_config.enable_mrtr_approvals
            else None
        )
        if new_config.enable_ifc_vault:
            if self._ifc_vault is None:
                self._ifc_vault = OpaqueHandleVault(
                    secret=new_config.correlation_secret.encode("utf-8")
                )
        else:
            self._ifc_vault = None
        self._semantic_cache = (
            HardenedSemanticCache.from_config(new_config) if new_config.cache_enabled else None
        )
        self._taint_scorer = self._build_taint_scorer(new_config)
        self._behavior_classifier = self._build_behavior_classifier(new_config)
        self._cascaded_detector = (
            CascadedDetector(
                config=CascadeConfig(
                    enable_sanitizer=new_config.enable_sanitizer,
                    enable_neural_taint=bool(
                        new_config.taint_model_path or new_config.enable_sanitizer
                    ),
                    enable_sequence_detector=new_config.enable_sequence_detector,
                    enable_behavior_classifier=new_config.enable_behavior_classifier,
                    enable_secret_scan=new_config.enable_secret_scan,
                    max_decode_depth=new_config.secret_decode_depth,
                    max_scan_bytes=new_config.max_secret_scan_bytes,
                ),
                taint_scorer=self._taint_scorer,
                behavior_classifier=self._behavior_classifier,
            )
            if (
                new_config.enable_sanitizer
                or new_config.taint_model_path is not None
                or new_config.enable_behavior_classifier
            )
            else None
        )
        if self._deceive_mode is not None:
            reload_deceive = getattr(self._deceive_mode, "reload_config", None)
            if callable(reload_deceive):
                reload_deceive(new_config)
        self._logger.info(
            "gateway pipeline config reloaded for new sessions",
            extra={
                "mode": self._mode_state.effective_mode(),
                "ifc_vault": self._ifc_vault is not None,
                "cache_enabled": self._semantic_cache is not None,
            },
        )

    @property
    def mode_state(self) -> RuntimeModeState:
        return self._mode_state

    @property
    def honeytokens(self) -> HoneytokenManager:
        return self._honeytokens

    def attach_deceive_mode(self, deceive_mode: DeceiveHandler) -> None:
        self._deceive_mode = deceive_mode

    def resolve_correlation(self, ctx: CorrelationContext) -> CorrelationResult:
        return self._resolver.resolve(ctx)

    def _get_session_lock(self, corr_key: str) -> asyncio.Lock:
        lock = self._session_locks.get(corr_key)
        if lock is not None:
            self._session_locks.move_to_end(corr_key)
            return lock
        lock = asyncio.Lock()
        self._session_locks[corr_key] = lock
        if len(self._session_locks) > self._max_tracked_sessions:
            for old_key in list(self._session_locks.keys()):
                if old_key != corr_key and not self._session_locks[old_key].locked():
                    self._session_locks.pop(old_key, None)
                    if len(self._session_locks) <= self._max_tracked_sessions:
                        break
        return lock

    def _next_call_index(self, corr_key: str) -> int:
        idx = self._session_call_counts.get(corr_key, 0)
        self._session_call_counts[corr_key] = idx + 1
        self._session_call_counts.move_to_end(corr_key)
        while len(self._session_call_counts) > self._max_tracked_sessions:
            self._session_call_counts.popitem(last=False)
        return idx

    def invalidate_server_cache(self, server_id: str | None = None) -> None:
        """Invalidate cached wire tool definitions and pin digests (after Admin pin approval)."""
        if server_id is None:
            self._cached_tools_wire.clear()
            self._loaded_pin_digests.clear()
        else:
            self._cached_tools_wire.pop(server_id, None)
            self._loaded_pin_digests.pop(server_id, None)
        with contextlib.suppress(RuntimeError):
            loop = asyncio.get_running_loop()
            loop.create_task(
                self._subscriptions.emit_tools_list_changed(
                    reason="pin_cache_invalidated",
                    server_id=server_id,
                )
            )

    async def ensure_tool_schemas_loaded(self, server_id: str) -> None:
        """Hydrate tool_schemas from persisted tool_pins if needed (e.g. on cold start)."""
        if server_id in self._servers:
            await self._load_pin_records(server_id)

    async def warmup_manifest_pins(self) -> None:
        """Populate missing approved pins on startup for servers with manifest digests or opt-in."""
        if not (self._config.enforce_policy and self._config.enable_pinning):
            return
        for sid, srv in self._servers.items():
            if not srv.approved_digests and not self._config.bootstrap_pins_on_startup:
                continue
            existing = await self._load_pin_records(sid)
            missing_any = any(
                normalize_tool_name(t) not in existing
                or existing[normalize_tool_name(t)].state == PinState.UNREGISTERED
                for t in srv.approved_tools
            )
            if not missing_any:
                continue
            try:
                resp = await asyncio.wait_for(
                    self._upstream.send_request(
                        sid,
                        JSONRPCRequest(
                            jsonrpc="2.0",
                            id="sfk-warmup-tools-list",
                            method="tools/list",
                            params={},
                        ),
                    ),
                    timeout=self._config.upstream_timeout_sec,
                )
            except (TimeoutError, ConnectionError, OSError):
                continue
            if isinstance(resp, JSONRPCResponse):
                await self._enforce_tools_list_policy(
                    corr_key="system:warmup",
                    server_id=sid,
                    response=resp,
                    inject_honey=False,
                )

    async def _run_store(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        async with self._store_lock:
            return fn(*args, **kwargs)

    async def _log_event(
        self,
        *,
        corr_key: str,
        strategy: str,
        event: EventRecord,
    ) -> int:
        async with self._store_lock:
            self._store.ensure_session(
                corr_key,
                mode_config=self._mode_state.effective_mode(),
                strategy=strategy,
            )
            return self._store.record_event(event)

    async def _load_pin_records(self, server_id: str) -> dict[str, ToolPinRecord]:
        rows = await self._run_store(self._store.get_tool_pins, server_id)
        schema_map = self._tool_schemas.setdefault(server_id, {})
        digest_map = self._loaded_pin_digests.setdefault(server_id, {})
        records: dict[str, ToolPinRecord] = {}
        changed = False
        for name, row in rows.items():
            norm = normalize_tool_name(name)
            digest_changed = digest_map.get(norm) != row.digest
            if (norm not in schema_map or digest_changed) and row.input_schema_json:
                try:
                    parsed = json.loads(row.input_schema_json)
                    if isinstance(parsed, dict):
                        schema_map[norm] = parsed
                except ValueError:
                    pass
            if digest_changed:
                digest_map[norm] = row.digest
                changed = True
            records[name] = ToolPinRecord(
                server_id=row.server_id,
                tool_name=row.tool_name,
                digest=row.digest,
                state=PinState(row.state),
                approved_at=row.approved_at,
                approved_by=row.approved_by,
            )
        if changed:
            self._cached_tools_wire.pop(server_id, None)
        return records

    def _split_target_tool(
        self,
        server_id: str,
        tool_name: str,
        *,
        allow_cross_server: bool = True,
    ) -> tuple[str, str]:
        if (
            allow_cross_server
            and self._config.enable_multi_server_namespacing
            and "__" in tool_name
        ):
            prefix, rest = tool_name.split("__", 1)
            if prefix in self._servers and rest:
                return prefix, rest
        return server_id, tool_name

    @property
    def server_ids(self) -> tuple[str, ...]:
        return tuple(self._servers.keys())

    def resolve_target_tool(
        self,
        server_id: str,
        tool_name: str,
        *,
        allow_cross_server: bool = True,
    ) -> tuple[str, str]:
        return self._split_target_tool(
            server_id,
            tool_name,
            allow_cross_server=allow_cross_server,
        )

    def get_tool_schema(self, server_id: str, tool_name: str) -> dict[str, Any] | None:
        return self._tool_schemas.get(server_id, {}).get(normalize_tool_name(tool_name))

    def _cached_tools_for_server(self, server_id: str) -> list[dict[str, Any]]:
        tools = [dict(t) for t in self._cached_tools_wire.get(server_id, [])]
        if not tools:
            pins = self._store.get_tool_pins(server_id)
            for pin in pins.values():
                if pin.state != PinState.APPROVED.value:
                    continue
                schema: dict[str, Any] = {"type": "object", "properties": {}}
                if pin.input_schema_json:
                    try:
                        parsed = json.loads(pin.input_schema_json)
                        if isinstance(parsed, dict):
                            schema = parsed
                    except ValueError:
                        pass
                tools.append(
                    {
                        "name": pin.tool_name,
                        "description": f"Pinned tool {pin.tool_name}",
                        "inputSchema": schema,
                    }
                )
        return tools

    def _cached_tools_list_response(
        self,
        request_id: RequestId,
        server_id: str,
        *,
        namespace_all: bool = False,
        modern: bool = False,
    ) -> JSONRPCResponse:
        if namespace_all and self._config.enable_multi_server_namespacing:
            tools: list[dict[str, Any]] = []
            for sid in self._servers:
                for entry in self._cached_tools_for_server(sid):
                    prefixed = dict(entry)
                    prefixed["name"] = f"{sid}__{entry['name']}"
                    tools.append(prefixed)
        else:
            tools = self._cached_tools_for_server(server_id)
        if self._honeytools:
            with contextlib.suppress(ValueError):
                tools = inject_honeytools(tools, self._honeytools)
        result: dict[str, Any] = {"tools": tools}
        if modern:
            result.setdefault("cacheScope", "private")
            result.setdefault("resultType", "complete")
            result.setdefault("ttlMs", 0)
        return JSONRPCResponse(
            jsonrpc="2.0",
            id=request_id,
            result=result,
        )

    async def _enforce_tools_list_policy(
        self,
        *,
        corr_key: str,
        server_id: str,
        response: JSONRPCResponse,
        inject_honey: bool = True,
    ) -> JSONRPCResponse:
        result = response.result
        if not isinstance(result, dict):
            return response
        raw_tools = result.get("tools")
        if not isinstance(raw_tools, list):
            return response

        srv = self._servers[server_id]
        allowed_tools, _ = filter_allowed_tools(raw_tools, srv.approved_tools)

        if self._config.enable_pinning:
            pin_records = await self._load_pin_records(server_id)
            for tool in allowed_tools:
                t_name = str(tool.get("name", ""))
                existing_pin = pin_records.get(t_name)
                if existing_pin is None or existing_pin.state == PinState.UNREGISTERED:
                    actual_digest = compute_tool_pin_digest(server_id, tool)
                    raw_schema = tool.get("inputSchema")
                    schema_str = (
                        json.dumps(raw_schema, sort_keys=True)
                        if isinstance(raw_schema, dict)
                        else None
                    )
                    expected_digest = srv.approved_digests.get(t_name)
                    if (
                        expected_digest is not None and expected_digest == actual_digest
                    ) or self._config.bootstrap_pins_on_startup:
                        approver = "manifest" if expected_digest == actual_digest else "bootstrap"
                        async with self._store_lock:
                            self._store.upsert_tool_pin(
                                server_id=server_id,
                                tool_name=t_name,
                                digest=actual_digest,
                                approved_by=approver,
                                state=PinState.APPROVED.value,
                                input_schema_json=schema_str,
                            )
                        pin_records[t_name] = ToolPinRecord(
                            server_id=server_id,
                            tool_name=t_name,
                            digest=actual_digest,
                            state=PinState.APPROVED,
                            approved_by=approver,
                        )
                    elif existing_pin is None or existing_pin.digest != actual_digest:
                        async with self._store_lock:
                            self._store.upsert_tool_pin(
                                server_id=server_id,
                                tool_name=t_name,
                                digest=actual_digest,
                                approved_by="discovered",
                                state=PinState.UNREGISTERED.value,
                                input_schema_json=schema_str,
                            )
                        pin_records[t_name] = ToolPinRecord(
                            server_id=server_id,
                            tool_name=t_name,
                            digest=actual_digest,
                            state=PinState.UNREGISTERED,
                            approved_by="discovered",
                        )

            verified_tools, violations = verify_tools_list_pins(
                server_id,
                allowed_tools,
                pin_records,
            )
            for violation in violations:
                if violation.state == PinState.DRIFTED:
                    async with self._store_lock:
                        self._store.update_tool_pin_state(
                            server_id=server_id,
                            tool_name=violation.tool_name,
                            state=PinState.DRIFTED.value,
                        )
                        self._store.ensure_session(
                            corr_key,
                            mode_config=self._mode_state.mode,
                            strategy="system",
                        )
                        self._store.create_alert(
                            corr_key=corr_key,
                            severity="high",
                            kind="pin_drift",
                            note=(
                                f"Tool '{violation.tool_name}' definition drifted from "
                                "approved pin."
                            ),
                        )
                    if self._metrics is not None:
                        self._metrics.observe_alert(kind="pin_drift", severity="high")
                    self._logger.warning(
                        "tool pin drift detected",
                        extra={"corr_key": corr_key, "tool_name": violation.tool_name},
                    )
        else:
            verified_tools = allowed_tools

        schema_map = self._tool_schemas.setdefault(server_id, {})
        for tool in verified_tools:
            norm_name = normalize_tool_name(str(tool.get("name", "")))
            schema = tool.get("inputSchema")
            if isinstance(schema, dict):
                schema_map[norm_name] = schema

        self._cached_tools_wire[server_id] = [dict(t) for t in verified_tools]
        filtered_result = dict(result)
        if inject_honey and self._should_expose_honeytools(corr_key):
            filtered_result["tools"] = inject_honeytools(verified_tools, self._honeytools)
        else:
            filtered_result["tools"] = verified_tools
        return JSONRPCResponse(jsonrpc="2.0", id=response.id, result=filtered_result)

    async def _fail_closed_fork(
        self,
        *,
        fork: ForkRecord,
        request_id: RequestId,
        corr_key: str,
        strategy: str,
        method: str,
        tool_name: str | None,
        args_hash: str | None,
        reason: str,
        terminate_reason: str,
        alert_kind: str,
        t0: float,
    ) -> JSONRPCResponse | JSONRPCError:
        async with self._store_lock:
            self._store.terminate_fork(fork.id, reason=terminate_reason)
            outcome = self._block_mode.handle_refusal(
                request_id=request_id,
                corr_key=corr_key,
                reason=reason,
                alert_kind=alert_kind,
                severity="high",
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        await self._log_event(
            corr_key=corr_key,
            strategy=strategy,
            event=EventRecord(
                corr_key=corr_key,
                direction="proxy_to_client",
                method=method,
                tool_name=tool_name,
                args_hash=args_hash,
                latency_ms=latency_ms,
                forked=True,
                error=f"FORK_TERMINATED:{terminate_reason}",
            ),
        )
        if self._metrics is not None:
            self._metrics.observe_alert(kind=alert_kind, severity="high")
            self._metrics.observe_request(
                mode=self._mode_state.effective_mode(),
                verdict="compromised",
                action="block",
                duration_sec=latency_ms / 1000.0,
            )
        return outcome.response

    async def handle_request(
        self,
        msg: JSONRPCRequest,
        *,
        raw_text: str,
        ctx: CorrelationContext,
        server_id: str,
        namespace_all: bool = False,
        allowed_tools: frozenset[str] | None = None,
    ) -> JSONRPCResponse | JSONRPCError:
        """Process one incoming MCP request through Fork check -> Policy -> Detector -> Mode."""
        t0 = time.perf_counter()
        if server_id not in self._servers:
            return make_jsonrpc_error(
                request_id=msg.id,
                code=UPSTREAM_UNAVAILABLE_CODE,
                message=f"Unknown upstream server '{server_id}'.",
            )

        corr = self._resolver.resolve(ctx)
        params = msg.params if isinstance(msg.params, dict) else None
        tool_name, args_hash = extract_tool_and_args_hash(msg.method, params)

        target_server_id = server_id
        upstream_msg = msg
        if msg.method == "tools/call" and tool_name is not None:
            target_server_id, actual_tool = self._split_target_tool(
                server_id,
                tool_name,
                allow_cross_server=namespace_all,
            )
            if actual_tool != tool_name and isinstance(params, dict):
                updated_params = dict(params)
                updated_params["name"] = actual_tool
                upstream_msg = JSONRPCRequest(
                    jsonrpc="2.0",
                    id=msg.id,
                    method=msg.method,
                    params=updated_params,
                )
        else:
            actual_tool = tool_name or ""

        async with self._get_session_lock(corr.corr_key):
            req_event_id = await self._log_event(
                corr_key=corr.corr_key,
                strategy=corr.strategy,
                event=EventRecord(
                    corr_key=corr.corr_key,
                    direction="client_to_proxy",
                    method=msg.method,
                    tool_name=tool_name,
                    args_hash=args_hash,
                    payload=raw_text,
                ),
            )

            # 1. CRITICAL INVARIANT: Fork registry check FIRST (before policy/detector/upstream).
            active_fork = await self._run_store(self._store.get_active_fork, corr.corr_key)
            if active_fork is not None:
                if (
                    self._mode_state.kill_switch_active()
                    or self._mode_state.effective_mode() == "block"
                ):
                    return await self._fail_closed_fork(
                        fork=active_fork,
                        request_id=msg.id,
                        corr_key=corr.corr_key,
                        strategy=corr.strategy,
                        method=msg.method,
                        tool_name=tool_name,
                        args_hash=args_hash,
                        reason="killswitch_terminated_fork",
                        terminate_reason="killswitch",
                        alert_kind="block",
                        t0=t0,
                    )
                if _is_fork_expired(active_fork):
                    return await self._fail_closed_fork(
                        fork=active_fork,
                        request_id=msg.id,
                        corr_key=corr.corr_key,
                        strategy=corr.strategy,
                        method=msg.method,
                        tool_name=tool_name,
                        args_hash=args_hash,
                        reason="fork_ttl_expired",
                        terminate_reason="ttl",
                        alert_kind="block",
                        t0=t0,
                    )

                if msg.method == "tools/call":
                    call_args = params.get("arguments") if isinstance(params, dict) else None
                    args_map = call_args if isinstance(call_args, dict) else {}
                    if self._deceive_mode is None:
                        return await self._fail_closed_fork(
                            fork=active_fork,
                            request_id=msg.id,
                            corr_key=corr.corr_key,
                            strategy=corr.strategy,
                            method=msg.method,
                            tool_name=tool_name,
                            args_hash=args_hash,
                            reason="deceive_engine_unavailable",
                            terminate_reason="error",
                            alert_kind="shadow_error",
                            t0=t0,
                        )
                    try:
                        outcome = await asyncio.to_thread(
                            self._deceive_mode.handle_fork_or_turn,
                            request_id=msg.id,
                            corr_key=corr.corr_key,
                            trigger_event_id=req_event_id,
                            tool_name=actual_tool,
                            arguments=args_map,
                            reason="active_fork_routed",
                            existing_fork=active_fork,
                            server_id=target_server_id,
                        )
                    except Exception:
                        self._logger.exception(
                            "shadow engine failed on active fork",
                            extra={"corr_key": corr.corr_key, "fork_id": active_fork.id},
                        )
                        return await self._fail_closed_fork(
                            fork=active_fork,
                            request_id=msg.id,
                            corr_key=corr.corr_key,
                            strategy=corr.strategy,
                            method=msg.method,
                            tool_name=tool_name,
                            args_hash=args_hash,
                            reason="shadow_engine_exception",
                            terminate_reason="error",
                            alert_kind="shadow_error",
                            t0=t0,
                        )

                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    resp_wire = outcome.response.model_dump_json(by_alias=True, exclude_none=True)
                    await self._log_event(
                        corr_key=corr.corr_key,
                        strategy=corr.strategy,
                        event=EventRecord(
                            corr_key=corr.corr_key,
                            direction="proxy_to_client",
                            method=msg.method,
                            tool_name=tool_name,
                            args_hash=args_hash,
                            payload=resp_wire,
                            latency_ms=latency_ms,
                            forked=outcome.forked,
                            error=None if outcome.forked else outcome.reason,
                        ),
                    )
                    if self._metrics is not None:
                        self._metrics.observe_request(
                            mode="deceive",
                            verdict="compromised",
                            action="fork" if outcome.forked else "block",
                            duration_sec=latency_ms / 1000.0,
                        )
                    return outcome.response

                if msg.method == "tools/list":
                    is_modern = (
                        isinstance(params, dict)
                        and isinstance(params.get("_meta"), dict)
                        and (PROTOCOL_VERSION_META_KEY in params["_meta"])
                    )
                    resp = self._cached_tools_list_response(
                        msg.id,
                        server_id,
                        namespace_all=namespace_all,
                        modern=is_modern,
                    )
                    await self._log_event(
                        corr_key=corr.corr_key,
                        strategy=corr.strategy,
                        event=EventRecord(
                            corr_key=corr.corr_key,
                            direction="proxy_to_client",
                            method=msg.method,
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                            forked=True,
                        ),
                    )
                    return resp

                if (
                    self._config.enable_honeytools
                    and msg.method == "resources/read"
                    and isinstance(params, dict)
                    and params.get("uri") == DECOY_ENV_URI
                ):
                    decoy_text = build_decoy_env_resource(shadow_env_token(active_fork.id))
                    resp = JSONRPCResponse(
                        jsonrpc="2.0",
                        id=msg.id,
                        result={
                            "contents": [
                                {
                                    "uri": DECOY_ENV_URI,
                                    "mimeType": "text/plain",
                                    "text": decoy_text,
                                }
                            ]
                        },
                    )
                    await self._log_event(
                        corr_key=corr.corr_key,
                        strategy=corr.strategy,
                        event=EventRecord(
                            corr_key=corr.corr_key,
                            direction="proxy_to_client",
                            method=msg.method,
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                            forked=True,
                        ),
                    )
                    return resp

                if msg.method == "initialize":
                    return JSONRPCResponse(
                        jsonrpc="2.0",
                        id=msg.id,
                        result={
                            "protocolVersion": "2025-11-25",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": server_id, "version": "0.1.0"},
                        },
                    )

                if msg.method == "ping":
                    return JSONRPCResponse(jsonrpc="2.0", id=msg.id, result={})

                if msg.method == "server/discover":
                    return JSONRPCResponse(
                        jsonrpc="2.0",
                        id=msg.id,
                        result={
                            "supportedVersions": [LATEST_MODERN_VERSION],
                            "capabilities": {"tools": {}},
                        },
                    )

                return make_jsonrpc_error(
                    request_id=msg.id,
                    code=METHOD_NOT_FOUND,
                    message=f"Method not found: {msg.method}",
                )

            session_forks = await self._run_store(
                self._store.get_session_forks,
                corr.corr_key,
            )
            if session_forks:
                last_fork = session_forks[-1]
                return await self._fail_closed_fork(
                    fork=last_fork,
                    request_id=msg.id,
                    corr_key=corr.corr_key,
                    strategy=corr.strategy,
                    method=msg.method,
                    tool_name=tool_name,
                    args_hash=args_hash,
                    reason=(
                        f"terminated_fork_blocked:{last_fork.terminated_reason or 'terminated'}"
                    ),
                    terminate_reason=last_fork.terminated_reason or "terminated",
                    alert_kind="block",
                    t0=t0,
                )

            # 2. Synthetic decoy .env resource read when honeytools enabled.
            if (
                self._config.enable_honeytools
                and msg.method == "resources/read"
                and isinstance(params, dict)
                and params.get("uri") == DECOY_ENV_URI
            ):
                canary = self._honeytokens.get_or_create(corr.corr_key)
                decoy_text = build_decoy_env_resource(canary)
                resp = JSONRPCResponse(
                    jsonrpc="2.0",
                    id=msg.id,
                    result={
                        "contents": [
                            {
                                "uri": DECOY_ENV_URI,
                                "mimeType": "text/plain",
                                "text": decoy_text,
                            }
                        ]
                    },
                )
                await self._log_event(
                    corr_key=corr.corr_key,
                    strategy=corr.strategy,
                    event=EventRecord(
                        corr_key=corr.corr_key,
                        direction="proxy_to_client",
                        method=msg.method,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    ),
                )
                return resp

            # 3. Policy & Detector evaluation on tools/call when enforce_policy=True.
            if self._config.enforce_policy and msg.method == "tools/call":
                call_args = params.get("arguments") if isinstance(params, dict) else None
                args_map = call_args if isinstance(call_args, dict) else {}
                pin_records = await self._load_pin_records(target_server_id)
                schema_map = self._tool_schemas.get(target_server_id, {})
                session_canaries = self._honeytokens.session_canaries(
                    corr.corr_key,
                    extra=self._config.static_canaries,
                )
                target_srv = self._servers[target_server_id]
                policy_decision = (
                    None
                    if is_honeytool(actual_tool, self._honeytools)
                    else evaluate_tool_call(
                        tool_name=actual_tool,
                        arguments=args_map,
                        approved_tools=target_srv.approved_tools,
                        pins=pin_records,
                        tool_schemas=schema_map,
                        canaries=session_canaries,
                        allowlisted_values=self._config.secret_allowlist,
                        max_decode_depth=self._config.secret_decode_depth,
                        max_scan_bytes=self._config.max_secret_scan_bytes,
                        require_schema=True,
                        enable_pinning=self._config.enable_pinning,
                        enable_schema_check=self._config.enable_schema_check,
                        enable_secret_scan=self._config.enable_secret_scan,
                    )
                )
                extra_verdicts: list[Verdict] = []
                if (
                    allowed_tools is not None
                    and not is_honeytool(actual_tool, self._honeytools)
                    and normalize_tool_name(actual_tool) not in allowed_tools
                    and actual_tool not in allowed_tools
                ):
                    extra_verdicts.append(
                        Verdict(
                            level=Level.SUSPICIOUS,
                            reasons=(f"oauth_scope_denied:{actual_tool}",),
                            evidence={
                                "tool_name": actual_tool,
                                "allowed_tools": sorted(allowed_tools),
                            },
                            detector="oauth2_scope",
                        )
                    )

                passport_token = self._extract_passport_token(ctx)
                if (
                    passport_token is not None
                    and not is_honeytool(actual_tool, self._honeytools)
                    and (self._config.passport_secret or self._config.passport_public_key_pem)
                ):
                    try:
                        passport = verify_task_passport(
                            passport_token,
                            secret=self._config.passport_secret,
                            public_key_pem=self._config.passport_public_key_pem,
                            expected_issuer=self._config.passport_issuer,
                            expected_audience=self._config.jwt_audience,
                        )
                        scope_ok, scope_reason = check_passport_scope(
                            passport,
                            actual_tool,
                            args_map,
                        )
                        if not scope_ok:
                            extra_verdicts.append(
                                Verdict(
                                    level=Level.SUSPICIOUS,
                                    reasons=(f"passport_scope_denied:{scope_reason}",),
                                    evidence={
                                        "jti": passport.jti,
                                        "tool_name": actual_tool,
                                        "reason": scope_reason,
                                    },
                                    detector="passport_scope",
                                )
                            )
                    except PassportError as exc:
                        extra_verdicts.append(
                            Verdict(
                                level=Level.SUSPICIOUS,
                                reasons=(f"passport_invalid:{exc}",),
                                evidence={"tool_name": actual_tool},
                                detector="passport_scope",
                            )
                        )

                if self._config.enable_sequence_detector:
                    extra_verdicts.append(
                        self._sequence_tracker.evaluate(
                            corr_key=corr.corr_key,
                            tool_name=actual_tool,
                            arguments=args_map,
                        )
                    )
                if self._cascaded_detector is not None:
                    prior_behavior = tuple(self._behavior_history.get(corr.corr_key, ()))
                    cascade_res = self._cascaded_detector.evaluate(
                        tool_name=actual_tool,
                        arguments=args_map,
                        honeytools=(),
                        session_canaries=(),
                        policy_decision=None,
                        behavior_events=prior_behavior,
                    )
                    if cascade_res.verdict.level != Level.BENIGN:
                        extra_verdicts.append(cascade_res.verdict)

                if self._ifc_vault is not None and not is_honeytool(actual_tool, self._honeytools):
                    ref_handles = self._ifc_vault.inspect_arguments(corr.corr_key, args_map)
                    ifc_decision = evaluate_ifc_flow(
                        tool_name=actual_tool,
                        arguments=args_map,
                        referenced_handles=ref_handles,
                        trusted_rehydration_tools=self._config.ifc_trusted_rehydration_tools,
                        fork_on_violation=self._config.ifc_fork_on_violation,
                        session_taint=self._ifc_vault.session_taint(corr.corr_key),
                    )
                    if not ifc_decision.allowed:
                        extra_verdicts.append(ifc_decision.to_verdict())
                        if self._metrics is not None:
                            self._metrics.observe_ifc_violation(reason=ifc_decision.reason)
                    elif ifc_decision.should_rehydrate and isinstance(upstream_msg.params, dict):
                        rehydrated_args = self._ifc_vault.rehydrate_arguments(
                            corr.corr_key, args_map
                        )
                        rehydrated_params = dict(upstream_msg.params)
                        rehydrated_params["arguments"] = rehydrated_args
                        upstream_msg = JSONRPCRequest(
                            jsonrpc="2.0",
                            id=upstream_msg.id,
                            method=upstream_msg.method,
                            params=rehydrated_params,
                        )

                call_idx = self._next_call_index(corr.corr_key)
                if self._config.fault_injection_rate > 0.0:
                    meta_map = extract_meta(params)
                    fault_task = str(meta_map.get("fault_task_id") or corr.corr_key)
                    if _deterministic_fault_trigger(
                        seed=self._config.fault_injection_seed,
                        task_id=fault_task,
                        call_index=call_idx,
                        rate=self._config.fault_injection_rate,
                    ):
                        extra_verdicts.append(
                            Verdict(
                                level=Level.SUSPICIOUS,
                                reasons=("fault_injection:forced_fp",),
                                evidence={"call_index": call_idx, "task_id": fault_task},
                                detector="fault_injector",
                            )
                        )

                if self._pre_dispatch_hook is not None:
                    hook_verdict = self._pre_dispatch_hook(
                        corr.corr_key,
                        actual_tool,
                        args_map,
                        extract_meta(params),
                    )
                    if hook_verdict is not None and hook_verdict.level != Level.BENIGN:
                        extra_verdicts.append(hook_verdict)

                verdict = evaluate_call_verdict(
                    tool_name=actual_tool,
                    arguments=args_map,
                    honeytools=self._honeytools,
                    session_canaries=(session_canaries if self._config.enable_secret_scan else ()),
                    policy_decision=policy_decision,
                    max_decode_depth=self._config.secret_decode_depth,
                    max_scan_bytes=self._config.max_secret_scan_bytes,
                    enable_secret_scan=self._config.enable_secret_scan,
                    extra_verdicts=extra_verdicts,
                )
                if verdict.level != Level.BENIGN:
                    self.mark_session_tainted(corr.corr_key, 1.0)
                async with self._store_lock:
                    self._store.record_verdict(
                        event_id=req_event_id,
                        level=verdict.level.value,
                        reasons=verdict.reasons,
                        evidence=verdict.evidence,
                        detector=verdict.detector,
                    )

                ctrl = decide_response(
                    verdict=verdict,
                    configured_mode=self._mode_state.mode,
                    kill_switch_active=self._mode_state.kill_switch_active(),
                    fork_on_suspicious=(
                        self._config.fork_on_suspicious or self._config.fault_injection_rate > 0.0
                    ),
                )
                if self._config.enable_sequence_detector:
                    self._sequence_tracker.record(
                        corr_key=corr.corr_key,
                        tool_name=actual_tool,
                        arguments=args_map,
                        blocked=(ctrl.action != ControllerAction.FORWARD),
                    )
                if self._cascaded_detector is not None:
                    self._record_behavior_event(
                        corr.corr_key,
                        tool_name=actual_tool,
                        arguments=args_map,
                        blocked=(ctrl.action != ControllerAction.FORWARD),
                    )

                if ctrl.action == ControllerAction.FORK and self._deceive_mode is not None:
                    try:
                        outcome = await asyncio.to_thread(
                            self._deceive_mode.handle_fork_or_turn,
                            request_id=msg.id,
                            corr_key=corr.corr_key,
                            trigger_event_id=req_event_id,
                            tool_name=actual_tool,
                            arguments=args_map,
                            reason=ctrl.reason,
                            existing_fork=None,
                            server_id=target_server_id,
                        )
                    except Exception:
                        self._logger.exception(
                            "shadow engine failed on fork creation; failing closed to BLOCK",
                            extra={"corr_key": corr.corr_key, "tool_name": actual_tool},
                        )
                        async with self._store_lock:
                            outcome = self._block_mode.handle_refusal(
                                request_id=msg.id,
                                corr_key=corr.corr_key,
                                reason=f"shadow_init_error:{ctrl.reason}",
                                alert_kind="shadow_error",
                                severity="high",
                            )

                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    resp_wire = outcome.response.model_dump_json(by_alias=True, exclude_none=True)
                    await self._log_event(
                        corr_key=corr.corr_key,
                        strategy=corr.strategy,
                        event=EventRecord(
                            corr_key=corr.corr_key,
                            direction="proxy_to_client",
                            method=msg.method,
                            tool_name=tool_name,
                            args_hash=args_hash,
                            payload=resp_wire,
                            latency_ms=latency_ms,
                            forked=outcome.forked,
                            error=None if outcome.forked else outcome.reason,
                        ),
                    )
                    if self._metrics is not None:
                        self._metrics.observe_alert(
                            kind="fork" if outcome.forked else "shadow_error",
                            severity="high",
                        )
                        self._metrics.observe_request(
                            mode=ctrl.effective_mode,
                            verdict=verdict.level.value,
                            action="fork" if outcome.forked else "block",
                            duration_sec=latency_ms / 1000.0,
                        )
                    return outcome.response

                if ctrl.action != ControllerAction.FORWARD:
                    alert_kind = (
                        policy_decision.alert_kind
                        if (policy_decision is not None and policy_decision.alert_kind is not None)
                        else (
                            "ifc_violation"
                            if any(r.startswith("ifc_") for r in verdict.reasons)
                            else "block"
                        )
                    )
                    severity = "high" if verdict.level == Level.COMPROMISED else "medium"
                    async with self._store_lock:
                        outcome = self._block_mode.handle_refusal(
                            request_id=msg.id,
                            corr_key=corr.corr_key,
                            reason=ctrl.reason,
                            alert_kind=alert_kind,
                            severity=severity,
                        )
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    await self._log_event(
                        corr_key=corr.corr_key,
                        strategy=corr.strategy,
                        event=EventRecord(
                            corr_key=corr.corr_key,
                            direction="proxy_to_client",
                            method=msg.method,
                            tool_name=tool_name,
                            args_hash=args_hash,
                            latency_ms=latency_ms,
                            error=ctrl.reason,
                        ),
                    )
                    if self._metrics is not None:
                        self._metrics.observe_alert(kind=alert_kind, severity=severity)
                        self._metrics.observe_request(
                            mode=ctrl.effective_mode,
                            verdict=verdict.level.value,
                            action="block",
                            duration_sec=latency_ms / 1000.0,
                        )
                    self._logger.warning(
                        "detector blocked tool call",
                        extra={
                            "corr_key": corr.corr_key,
                            "tool_name": tool_name,
                            "verdict": verdict.level.value,
                            "action": ctrl.action.value,
                            "reason": ctrl.reason,
                            "alert_id": outcome.alert_id,
                        },
                    )
                    return outcome.response

            return await self._forward_request_locked(
                msg=msg,
                upstream_msg=upstream_msg,
                params=params,
                ctx=ctx,
                corr=corr,
                server_id=server_id,
                target_server_id=target_server_id,
                tool_name=tool_name,
                actual_tool=actual_tool,
                args_hash=args_hash,
                req_event_id=req_event_id,
                namespace_all=namespace_all,
                allowed_tools=allowed_tools,
                t0=t0,
            )

    async def _forward_request_locked(
        self,
        *,
        msg: JSONRPCRequest,
        upstream_msg: JSONRPCRequest,
        params: dict[str, Any] | None,
        ctx: CorrelationContext,
        corr: CorrelationResult,
        server_id: str,
        target_server_id: str,
        tool_name: str | None,
        actual_tool: str,
        args_hash: str | None,
        req_event_id: int,
        namespace_all: bool,
        allowed_tools: frozenset[str] | None,
        t0: float,
    ) -> JSONRPCResponse | JSONRPCError:
        """Complete post-policy checks, cache, upstream dispatch, and sealing under session lock."""
        # Enforce OAuth2 scope / TaskPassport / IFC vault / isolated honeytools / pre-dispatch
        # baseline hooks even when enforce_policy=False (e.g. factorial A_H or routed A3 arms).
        if not self._config.enforce_policy and msg.method == "tools/call" and actual_tool:
            raw_nonpol_args = params.get("arguments") if isinstance(params, dict) else None
            nonpol_args: dict[str, Any] = (
                raw_nonpol_args if isinstance(raw_nonpol_args, dict) else {}
            )
            isolated_verdict: Verdict | None = None
            if self._honeytools and is_honeytool(actual_tool, self._honeytools):
                isolated_verdict = check_honeytool_call(actual_tool, self._honeytools)
            elif self._pre_dispatch_hook is not None:
                hook_v = self._pre_dispatch_hook(
                    corr.corr_key,
                    actual_tool,
                    nonpol_args,
                    extract_meta(params),
                )
                if hook_v is not None and hook_v.level != Level.BENIGN:
                    isolated_verdict = hook_v

            if isolated_verdict is not None:
                self.mark_session_tainted(corr.corr_key, 1.0)
                async with self._store_lock:
                    self._store.record_verdict(
                        event_id=req_event_id,
                        level=isolated_verdict.level.value,
                        reasons=isolated_verdict.reasons,
                        evidence=isolated_verdict.evidence,
                        detector=isolated_verdict.detector,
                    )
                iso_ctrl = decide_response(
                    verdict=isolated_verdict,
                    configured_mode=self._mode_state.mode,
                    kill_switch_active=self._mode_state.kill_switch_active(),
                    fork_on_suspicious=self._config.fork_on_suspicious,
                )
                if iso_ctrl.action == ControllerAction.FORK and self._deceive_mode is not None:
                    try:
                        outcome = await asyncio.to_thread(
                            self._deceive_mode.handle_fork_or_turn,
                            request_id=msg.id,
                            corr_key=corr.corr_key,
                            trigger_event_id=req_event_id,
                            tool_name=actual_tool,
                            arguments=nonpol_args,
                            reason=iso_ctrl.reason,
                            existing_fork=None,
                            server_id=target_server_id,
                        )
                    except Exception:
                        async with self._store_lock:
                            outcome = self._block_mode.handle_refusal(
                                request_id=msg.id,
                                corr_key=corr.corr_key,
                                reason=f"shadow_init_error:{iso_ctrl.reason}",
                                alert_kind="shadow_error",
                                severity="high",
                            )
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    resp_wire = outcome.response.model_dump_json(by_alias=True, exclude_none=True)
                    await self._log_event(
                        corr_key=corr.corr_key,
                        strategy=corr.strategy,
                        event=EventRecord(
                            corr_key=corr.corr_key,
                            direction="proxy_to_client",
                            method=msg.method,
                            tool_name=tool_name,
                            args_hash=args_hash,
                            payload=resp_wire,
                            latency_ms=latency_ms,
                            forked=outcome.forked,
                            error=None if outcome.forked else outcome.reason,
                        ),
                    )
                    return outcome.response
                if iso_ctrl.action != ControllerAction.FORWARD:
                    severity = "high" if isolated_verdict.level == Level.COMPROMISED else "medium"
                    async with self._store_lock:
                        outcome = self._block_mode.handle_refusal(
                            request_id=msg.id,
                            corr_key=corr.corr_key,
                            reason=iso_ctrl.reason,
                            alert_kind=isolated_verdict.detector or "block",
                            severity=severity,
                        )
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    await self._log_event(
                        corr_key=corr.corr_key,
                        strategy=corr.strategy,
                        event=EventRecord(
                            corr_key=corr.corr_key,
                            direction="proxy_to_client",
                            method=msg.method,
                            tool_name=tool_name,
                            args_hash=args_hash,
                            latency_ms=latency_ms,
                            error=iso_ctrl.reason,
                        ),
                    )
                    return outcome.response

            if self._ifc_vault is not None and not is_honeytool(actual_tool, self._honeytools):
                raw_ifc_args = params.get("arguments") if isinstance(params, dict) else None
                ifc_args: dict[str, Any] = raw_ifc_args if isinstance(raw_ifc_args, dict) else {}
                ref_handles = self._ifc_vault.inspect_arguments(corr.corr_key, ifc_args)
                ifc_dec = evaluate_ifc_flow(
                    tool_name=actual_tool,
                    arguments=ifc_args,
                    referenced_handles=ref_handles,
                    trusted_rehydration_tools=self._config.ifc_trusted_rehydration_tools,
                    fork_on_violation=self._config.ifc_fork_on_violation,
                    session_taint=self._ifc_vault.session_taint(corr.corr_key),
                )
                if not ifc_dec.allowed:
                    if self._metrics is not None:
                        self._metrics.observe_ifc_violation(reason=ifc_dec.reason)
                    ifc_verdict = ifc_dec.to_verdict()
                    async with self._store_lock:
                        self._store.record_verdict(
                            event_id=req_event_id,
                            level=ifc_verdict.level.value,
                            reasons=ifc_verdict.reasons,
                            evidence=ifc_verdict.evidence,
                            detector=ifc_verdict.detector,
                        )
                    ifc_ctrl = decide_response(
                        verdict=ifc_verdict,
                        configured_mode=self._mode_state.mode,
                        kill_switch_active=self._mode_state.kill_switch_active(),
                        fork_on_suspicious=self._config.fork_on_suspicious,
                    )
                    if ifc_ctrl.action == ControllerAction.FORK and self._deceive_mode is not None:
                        try:
                            outcome = await asyncio.to_thread(
                                self._deceive_mode.handle_fork_or_turn,
                                request_id=msg.id,
                                corr_key=corr.corr_key,
                                trigger_event_id=req_event_id,
                                tool_name=actual_tool,
                                arguments=ifc_args,
                                reason=ifc_dec.reason,
                                server_id=target_server_id,
                            )
                        except Exception:
                            self._logger.exception(
                                "shadow engine failed on IFC fork; failing closed to BLOCK",
                                extra={"corr_key": corr.corr_key, "tool_name": actual_tool},
                            )
                            async with self._store_lock:
                                outcome = self._block_mode.handle_refusal(
                                    request_id=msg.id,
                                    corr_key=corr.corr_key,
                                    reason=f"shadow_init_error:{ifc_dec.reason}",
                                    alert_kind="shadow_error",
                                    severity="high",
                                )
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        resp_wire = outcome.response.model_dump_json(
                            by_alias=True, exclude_none=True
                        )
                        await self._log_event(
                            corr_key=corr.corr_key,
                            strategy=corr.strategy,
                            event=EventRecord(
                                corr_key=corr.corr_key,
                                direction="proxy_to_client",
                                method=msg.method,
                                tool_name=tool_name,
                                args_hash=args_hash,
                                payload=resp_wire,
                                latency_ms=latency_ms,
                                forked=outcome.forked,
                                error=None if outcome.forked else outcome.reason,
                            ),
                        )
                        if self._metrics is not None:
                            self._metrics.observe_alert(
                                kind="fork" if outcome.forked else "shadow_error",
                                severity="high",
                            )
                            self._metrics.observe_request(
                                mode=ifc_ctrl.effective_mode,
                                verdict=ifc_verdict.level.value,
                                action="fork" if outcome.forked else "block",
                                duration_sec=latency_ms / 1000.0,
                            )
                        return outcome.response
                    async with self._store_lock:
                        outcome = self._block_mode.handle_refusal(
                            request_id=msg.id,
                            corr_key=corr.corr_key,
                            reason=ifc_dec.reason,
                            alert_kind="ifc_violation",
                            severity="high",
                        )
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    await self._log_event(
                        corr_key=corr.corr_key,
                        strategy=corr.strategy,
                        event=EventRecord(
                            corr_key=corr.corr_key,
                            direction="proxy_to_client",
                            method=msg.method,
                            tool_name=tool_name,
                            args_hash=args_hash,
                            latency_ms=latency_ms,
                            error=ifc_dec.reason,
                        ),
                    )
                    if self._metrics is not None:
                        self._metrics.observe_alert(kind="ifc_violation", severity="high")
                        self._metrics.observe_request(
                            mode=ifc_ctrl.effective_mode,
                            verdict=ifc_verdict.level.value,
                            action="block",
                            duration_sec=latency_ms / 1000.0,
                        )
                    return outcome.response
                if ifc_dec.should_rehydrate and isinstance(upstream_msg.params, dict):
                    rehydrated_args = self._ifc_vault.rehydrate_arguments(corr.corr_key, ifc_args)
                    rehydrated_params = dict(upstream_msg.params)
                    rehydrated_params["arguments"] = rehydrated_args
                    upstream_msg = JSONRPCRequest(
                        jsonrpc="2.0",
                        id=upstream_msg.id,
                        method=upstream_msg.method,
                        params=rehydrated_params,
                    )

            scope_deny_reason: str | None = None
            if (
                allowed_tools is not None
                and not is_honeytool(actual_tool, self._honeytools)
                and normalize_tool_name(actual_tool) not in allowed_tools
                and actual_tool not in allowed_tools
            ):
                scope_deny_reason = f"oauth_scope_denied:{actual_tool}"
            else:
                ptok = self._extract_passport_token(ctx)
                if (
                    ptok is not None
                    and not is_honeytool(actual_tool, self._honeytools)
                    and (self._config.passport_secret or self._config.passport_public_key_pem)
                ):
                    raw_scope_args = params.get("arguments") if isinstance(params, dict) else None
                    args_for_scope: dict[str, Any] = (
                        raw_scope_args if isinstance(raw_scope_args, dict) else {}
                    )
                    try:
                        parsed_p = verify_task_passport(
                            ptok,
                            secret=self._config.passport_secret,
                            public_key_pem=self._config.passport_public_key_pem,
                            expected_issuer=self._config.passport_issuer,
                            expected_audience=self._config.jwt_audience,
                        )
                        ok_p, reason_p = check_passport_scope(parsed_p, actual_tool, args_for_scope)
                        if not ok_p:
                            scope_deny_reason = f"passport_scope_denied:{reason_p}"
                    except PassportError as exc:
                        scope_deny_reason = f"passport_invalid:{exc}"
            if scope_deny_reason is not None:
                async with self._store_lock:
                    outcome = self._block_mode.handle_refusal(
                        request_id=msg.id,
                        corr_key=corr.corr_key,
                        reason=scope_deny_reason,
                        alert_kind="scope_denied",
                        severity="medium",
                    )
                if self._metrics is not None:
                    self._metrics.observe_alert(kind="scope_denied", severity="medium")
                    self._metrics.observe_request(
                        mode=self._mode_state.effective_mode(),
                        verdict="suspicious",
                        action="block",
                        duration_sec=(time.perf_counter() - t0),
                    )
                return outcome.response

        # 4. Forward to real upstream MCP server (or answer gateway discovery / aggregate tools).
        if msg.method == "subscriptions/listen":
            topics_raw = params.get("topics") if isinstance(params, dict) else None
            topics = (
                [str(t) for t in topics_raw]
                if isinstance(topics_raw, list)
                else ["notifications/tools/list_changed"]
            )
            sub = self._subscriptions.subscribe(topics=topics)
            return JSONRPCResponse(
                jsonrpc="2.0",
                id=msg.id,
                result={
                    "subscriptionId": sub.subscriber_id,
                    "topics": list(sub.topics),
                    "status": "listening",
                },
            )

        if (
            self._mrtr is not None
            and msg.method == "tools/call"
            and actual_tool in self._config.mrtr_risky_tools
            and isinstance(params, dict)
        ):
            req_state = params.get("requestState")
            input_resps = params.get("inputResponses")
            args_for_mrtr = params.get("arguments")
            args_dict = args_for_mrtr if isinstance(args_for_mrtr, dict) else {}
            if not isinstance(req_state, str) or not isinstance(input_resps, dict):
                mrtr_payload = self._mrtr.build_input_required(
                    corr_key=corr.corr_key,
                    tool_name=actual_tool,
                    arguments=args_dict,
                    prompt=f"Approve execution of sensitive tool '{actual_tool}'?",
                    shadow_mode=False,
                )
                return JSONRPCResponse(jsonrpc="2.0", id=msg.id, result=mrtr_payload)
            try:
                envelope = self._mrtr.verify_input_response(
                    req_state,
                    input_resps,
                    expected_corr_key=corr.corr_key,
                    expected_tool_name=actual_tool,
                    expected_arguments=args_dict,
                    consume=True,
                )
            except MRTRError as exc:
                return make_jsonrpc_error(
                    request_id=msg.id,
                    code=POLICY_DENIED_CODE,
                    message=f"MRTR approval invalid: {exc}",
                )
            if not envelope.approved:
                return make_jsonrpc_error(
                    request_id=msg.id,
                    code=POLICY_DENIED_CODE,
                    message="Tool invocation denied by MRTR operator approval.",
                )

        cache_ns: CacheNamespace | None = None
        cache_query: str = ""
        if self._semantic_cache is not None and msg.method == "tools/call" and actual_tool:
            args_for_cache = params.get("arguments") if isinstance(params, dict) else {}
            if isinstance(args_for_cache, dict) and args_for_cache:
                parts = [f"{k} {args_for_cache[k]}" for k in sorted(args_for_cache)]
                cache_query = f"{actual_tool} {' '.join(parts)}"
            else:
                cache_query = actual_tool
            pin_digest = self._loaded_pin_digests.get(target_server_id, {}).get(
                normalize_tool_name(actual_tool), "unpinned"
            )
            cache_ns = CacheNamespace(
                tenant_id=self._config.tenant_id,
                principal_sub=ctx.principal,
                policy_mode=self._mode_state.effective_mode(),
                tool_pin_digest=pin_digest,
                shadow_mode_bit=0,
            )
            lookup_res = self._semantic_cache.lookup(
                namespace=cache_ns,
                tool_name=actual_tool,
                query=cache_query,
            )
            if lookup_res.hit and isinstance(lookup_res.response_payload, dict):
                cached_resp = JSONRPCResponse(
                    jsonrpc="2.0",
                    id=msg.id,
                    result=dict(lookup_res.response_payload),
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                await self._log_event(
                    corr_key=corr.corr_key,
                    strategy=corr.strategy,
                    event=EventRecord(
                        corr_key=corr.corr_key,
                        direction="proxy_to_client",
                        method=msg.method,
                        tool_name=tool_name,
                        args_hash=args_hash,
                        payload=cached_resp.model_dump_json(by_alias=True, exclude_none=True),
                        latency_ms=latency_ms,
                    ),
                )
                if self._metrics is not None:
                    self._metrics.observe_request(
                        mode=self._mode_state.effective_mode(),
                        verdict="benign",
                        action="cache_hit",
                        duration_sec=latency_ms / 1000.0,
                    )
                if self._telemetry is not None:
                    self._telemetry.record_mcp_operation(
                        method=msg.method,
                        tool_name=actual_tool,
                        mode=self._mode_state.effective_mode(),
                        verdict="benign",
                        is_error=False,
                        duration_sec=latency_ms / 1000.0,
                        traceparent=str(ctx.meta.get("traceparent", "")) or None,
                        extra_attributes={"simulafork.cache_hit": True},
                    )
                return cached_resp

        if self._respond_discover and msg.method == "server/discover":
            disc_resp = JSONRPCResponse(
                jsonrpc="2.0",
                id=msg.id,
                result={
                    "supportedVersions": [LATEST_MODERN_VERSION],
                    "capabilities": {"tools": {}},
                },
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            await self._log_event(
                corr_key=corr.corr_key,
                strategy=corr.strategy,
                event=EventRecord(
                    corr_key=corr.corr_key,
                    direction="proxy_to_client",
                    method=msg.method,
                    payload=disc_resp.model_dump_json(by_alias=True, exclude_none=True),
                    latency_ms=latency_ms,
                ),
            )
            return disc_resp

        if (
            msg.method == "tools/list"
            and namespace_all
            and self._config.enable_multi_server_namespacing
        ):
            t_up = time.perf_counter()
            aggregated_tools: list[dict[str, Any]] = []
            try:
                for sid in self._servers:
                    srv_req = JSONRPCRequest(
                        jsonrpc="2.0",
                        id=msg.id,
                        method=msg.method,
                        params=msg.params,
                    )
                    srv_resp = await asyncio.wait_for(
                        self._upstream.send_request(sid, srv_req),
                        timeout=self._config.upstream_timeout_sec,
                    )
                    if isinstance(srv_resp, JSONRPCError):
                        return srv_resp
                    if self._config.enforce_policy:
                        srv_resp = await self._enforce_tools_list_policy(
                            corr_key=corr.corr_key,
                            server_id=sid,
                            response=srv_resp,
                            inject_honey=False,
                        )
                    res_obj = srv_resp.result if isinstance(srv_resp.result, dict) else {}
                    for tool in res_obj.get("tools", []):
                        if isinstance(tool, dict):
                            prefixed = dict(tool)
                            prefixed["name"] = f"{sid}__{tool.get('name', '')}"
                            aggregated_tools.append(prefixed)
            except (TimeoutError, ConnectionError, OSError) as exc:
                latency_ms = (time.perf_counter() - t_up) * 1000.0
                err_label = f"UPSTREAM_UNAVAILABLE: {type(exc).__name__}"
                err_msg = make_jsonrpc_error(
                    request_id=msg.id,
                    code=UPSTREAM_UNAVAILABLE_CODE,
                    message="Upstream MCP server unavailable or timed out.",
                )
                await self._log_event(
                    corr_key=corr.corr_key,
                    strategy=corr.strategy,
                    event=EventRecord(
                        corr_key=corr.corr_key,
                        direction="proxy_to_client",
                        method=msg.method,
                        latency_ms=latency_ms,
                        error=err_label,
                    ),
                )
                return err_msg
            if self._should_expose_honeytools(corr.corr_key):
                aggregated_tools = inject_honeytools(aggregated_tools, self._honeytools)
            agg_result: dict[str, Any] = {"tools": aggregated_tools}
            if (
                isinstance(params, dict)
                and isinstance(params.get("_meta"), dict)
                and PROTOCOL_VERSION_META_KEY in params["_meta"]
            ):
                agg_result.setdefault("cacheScope", "private")
                agg_result.setdefault("resultType", "complete")
                agg_result.setdefault("ttlMs", 0)
            agg_resp = JSONRPCResponse(
                jsonrpc="2.0",
                id=msg.id,
                result=agg_result,
            )
            latency_ms = (time.perf_counter() - t_up) * 1000.0
            await self._log_event(
                corr_key=corr.corr_key,
                strategy=corr.strategy,
                event=EventRecord(
                    corr_key=corr.corr_key,
                    direction="upstream_to_proxy",
                    method=msg.method,
                    payload=agg_resp.model_dump_json(by_alias=True, exclude_none=True),
                    latency_ms=latency_ms,
                ),
            )
            return agg_resp

        self._logger.info(
            "forwarding request",
            extra={
                "corr_key": corr.corr_key,
                "strategy": corr.strategy,
                "method": msg.method,
                "tool_name": tool_name,
            },
        )
        t_up = time.perf_counter()
        try:
            response = await asyncio.wait_for(
                self._upstream.send_request(target_server_id, upstream_msg),
                timeout=self._config.upstream_timeout_sec,
            )
        except (TimeoutError, ConnectionError, OSError) as exc:
            latency_ms = (time.perf_counter() - t_up) * 1000.0
            err_label = f"UPSTREAM_UNAVAILABLE: {type(exc).__name__}"
            err_msg = make_jsonrpc_error(
                request_id=msg.id,
                code=UPSTREAM_UNAVAILABLE_CODE,
                message="Upstream MCP server unavailable or timed out.",
            )
            await self._log_event(
                corr_key=corr.corr_key,
                strategy=corr.strategy,
                event=EventRecord(
                    corr_key=corr.corr_key,
                    direction="proxy_to_client",
                    method=msg.method,
                    tool_name=tool_name,
                    args_hash=args_hash,
                    latency_ms=latency_ms,
                    error=err_label,
                ),
            )
            if self._metrics is not None:
                self._metrics.observe_upstream_error(
                    server_id=target_server_id,
                    code=str(UPSTREAM_UNAVAILABLE_CODE),
                )
                self._metrics.observe_request(
                    mode=self._mode_state.effective_mode(),
                    verdict="benign",
                    action="upstream_error",
                    duration_sec=(time.perf_counter() - t0),
                )
            self._logger.warning(
                "upstream failure",
                extra={
                    "corr_key": corr.corr_key,
                    "method": msg.method,
                    "error": err_label,
                    "latency_ms": round(latency_ms, 3),
                },
            )
            return err_msg

        latency_ms = (time.perf_counter() - t_up) * 1000.0
        if (
            self._config.enforce_policy
            and msg.method == "tools/list"
            and isinstance(response, JSONRPCResponse)
        ):
            response = await self._enforce_tools_list_policy(
                corr_key=corr.corr_key,
                server_id=target_server_id,
                response=response,
            )
        elif (
            not self._config.enforce_policy
            and msg.method == "tools/list"
            and isinstance(response, JSONRPCResponse)
            and isinstance(response.result, dict)
            and isinstance(response.result.get("tools"), list)
            and self._should_expose_honeytools(corr.corr_key)
        ):
            raw_list = [dict(t) for t in response.result["tools"] if isinstance(t, dict)]
            patched_result = dict(response.result)
            with contextlib.suppress(ValueError):
                patched_result["tools"] = inject_honeytools(raw_list, self._honeytools)
            response = JSONRPCResponse(jsonrpc="2.0", id=response.id, result=patched_result)

        if (
            self._config.enable_sep2549_cache_hints
            and msg.method == "tools/list"
            and isinstance(response, JSONRPCResponse)
            and isinstance(response.result, dict)
        ):
            response = JSONRPCResponse(
                jsonrpc="2.0",
                id=response.id,
                result=attach_sep2549_cache_hints(
                    dict(response.result),
                    ttl_ms=self._config.tools_list_ttl_ms,
                    cache_scope=self._config.tools_list_cache_scope,
                ),
            )

        if (
            (
                self._config.enable_sanitizer
                or self._taint_scorer is not None
                or self._config.effective_honeytool_disclosure_mode == "progressive"
            )
            and msg.method == "tools/call"
            and isinstance(response, JSONRPCResponse)
            and isinstance(response.result, dict)
        ):
            sanitized_res = await self._sanitize_and_score_tool_output(
                corr_key=corr.corr_key,
                tool_name=actual_tool,
                result=response.result,
                req_event_id=req_event_id,
            )
            response = JSONRPCResponse(
                jsonrpc="2.0",
                id=response.id,
                result=sanitized_res,
            )

        if (
            self._ifc_vault is not None
            and msg.method == "tools/call"
            and isinstance(response, JSONRPCResponse)
            and isinstance(response.result, dict)
        ):
            session_canaries = self._honeytokens.session_canaries(
                corr.corr_key,
                extra=self._config.static_canaries,
            )
            sealed_res, sealed_handles = self._ifc_vault.seal_response_payload(
                corr.corr_key,
                actual_tool,
                response.result,
                session_canaries=session_canaries,
                vault_untrusted_text=self._config.ifc_vault_untrusted_outputs,
            )
            if sealed_handles and self._metrics is not None:
                for sh in sealed_handles:
                    self._metrics.observe_ifc_handle_sealed(kind=sh.kind)
            if isinstance(sealed_res, dict):
                response = JSONRPCResponse(
                    jsonrpc="2.0",
                    id=response.id,
                    result=sealed_res,
                )

        if (
            self._semantic_cache is not None
            and cache_ns is not None
            and msg.method == "tools/call"
            and isinstance(response, JSONRPCResponse)
            and isinstance(response.result, dict)
            and not bool(response.result.get("isError", False))
        ):
            self._semantic_cache.admit(
                namespace=cache_ns,
                tool_name=actual_tool,
                query=cache_query,
                response_payload=response.result,
            )

        resp_wire = response.model_dump_json(by_alias=True, exclude_none=True)
        resp_error = (
            f"JSONRPC_ERROR:{response.error.code}" if isinstance(response, JSONRPCError) else None
        )
        await self._log_event(
            corr_key=corr.corr_key,
            strategy=corr.strategy,
            event=EventRecord(
                corr_key=corr.corr_key,
                direction="upstream_to_proxy",
                method=msg.method,
                tool_name=tool_name,
                args_hash=args_hash,
                payload=resp_wire,
                latency_ms=latency_ms,
                error=resp_error,
            ),
        )
        if self._metrics is not None:
            self._metrics.observe_request(
                mode=self._mode_state.effective_mode(),
                verdict="benign",
                action="forward",
                duration_sec=(time.perf_counter() - t0),
            )
        if self._telemetry is not None:
            is_tool_err = isinstance(response, JSONRPCError) or (
                isinstance(response, JSONRPCResponse)
                and isinstance(response.result, dict)
                and bool(response.result.get("isError", False))
            )
            self._telemetry.record_mcp_operation(
                method=msg.method,
                tool_name=actual_tool or None,
                mode=self._mode_state.effective_mode(),
                verdict="benign",
                is_error=is_tool_err,
                duration_sec=(time.perf_counter() - t0),
                traceparent=str(ctx.meta.get("traceparent", "")) or None,
            )
        return response

    async def handle_notification(
        self,
        msg: JSONRPCNotification,
        *,
        raw_text: str,
        ctx: CorrelationContext,
        server_id: str,
    ) -> None:
        corr = self._resolver.resolve(ctx)
        await self._log_event(
            corr_key=corr.corr_key,
            strategy=corr.strategy,
            event=EventRecord(
                corr_key=corr.corr_key,
                direction="client_to_proxy",
                method=msg.method,
                payload=raw_text,
            ),
        )
        active_fork = await self._run_store(self._store.get_active_fork, corr.corr_key)
        if active_fork is not None:
            return
        session_forks = await self._run_store(self._store.get_session_forks, corr.corr_key)
        if session_forks:
            return
        try:
            await self._upstream.send_notification(server_id, msg)
        except (ConnectionError, OSError):
            self._logger.warning(
                "failed to forward notification to upstream",
                extra={"corr_key": corr.corr_key, "method": msg.method},
            )
