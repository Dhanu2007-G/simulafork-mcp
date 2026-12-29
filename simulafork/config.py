"""Typed YAML + environment configuration loader and child env allow-list builder."""

from __future__ import annotations

import os
import secrets
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ModeName = Literal["block", "deceive"]
LogLevelName = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
TransportName = Literal["stdio", "streamable_http"]
ClientAuthMode = Literal["none", "bearer", "jwt", "oauth2"]
DecoyKind = Literal["template", "llm", "local_qwen"]
HoneytoolDisclosureMode = Literal["always", "compact", "progressive", "off"]
StoreBackendName = Literal["sqlite", "postgres"]
CacheBackendName = Literal["memory", "redis"]
AdminRoleName = Literal["viewer", "reviewer", "admin"]

LOCALHOST_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class UpstreamServerConfig(BaseModel):
    """Validated manifest entry for a single upstream MCP server."""

    id: str = Field(min_length=1)
    transport: TransportName = "stdio"
    command: list[str] = Field(default_factory=list)
    url: str | None = None
    env_allowlist: list[str] = Field(default_factory=list)
    headers_env_allowlist: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None
    approved_tools: list[str] = Field(default_factory=list)
    approved_digests: dict[str, str] = Field(default_factory=dict)

    @field_validator("command")
    @classmethod
    def _validate_command_tokens(cls, value: list[str]) -> list[str]:
        if any(not token.strip() for token in value):
            raise ValueError("Server command tokens must be non-empty strings.")
        return value

    @model_validator(mode="after")
    def _validate_transport_fields(self) -> UpstreamServerConfig:
        if self.transport == "stdio" and not self.command:
            raise ValueError(f"STDIO upstream server '{self.id}' requires a non-empty command.")
        if self.transport == "streamable_http" and (
            not self.url or not (self.url.startswith("http://") or self.url.startswith("https://"))
        ):
            raise ValueError(
                f"Streamable HTTP upstream server '{self.id}' requires an http(s) url."
            )
        return self


class ServersManifest(BaseModel):
    """Top-level manifest loaded from configs/servers.yaml."""

    servers: list[UpstreamServerConfig] = Field(min_length=1)


class GatewayConfig(BaseModel):
    """Gateway configuration loaded from YAML with environment overrides."""

    mode: ModeName = "block"
    enforce_policy: bool = False
    enable_honeytools: bool = False
    compact_honeytools: bool = False
    honeytool_disclosure_mode: HoneytoolDisclosureMode | None = None
    progressive_taint_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    demo_readonly: bool = False
    enable_pinning: bool = True
    enable_schema_check: bool = True
    enable_secret_scan: bool = True
    enable_sequence_detector: bool = False
    decoy_kind: DecoyKind = "template"
    fork_on_suspicious: bool = False
    fault_injection_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    fault_injection_seed: int = 1234
    db_path: str = "data/simulafork.db"
    shadow_dir: str = "data/shadow"
    migrations_dir: str = (
        str(Path(__file__).with_name("migrations"))
        if Path(__file__).with_name("migrations").is_dir()
        else "migrations"
    )
    servers_manifest: str = "configs/servers.yaml"
    default_server_id: str = "toy-echo"
    enable_multi_server_namespacing: bool = False
    log_level: LogLevelName = "INFO"
    eval_mode: bool = False
    max_frame_bytes: int = Field(default=1_048_576, ge=128)
    upstream_timeout_sec: float = Field(default=30.0, gt=0.0)
    sqlite_busy_timeout_ms: int = Field(default=5000, ge=100)
    secret_decode_depth: int = Field(default=2, ge=0, le=5)
    max_secret_scan_bytes: int = Field(default=65_536, ge=256)
    static_canaries: list[str] = Field(default_factory=list)
    secret_allowlist: list[str] = Field(default_factory=list)
    real_secret_hashes: list[str] = Field(default_factory=list)
    real_secret_hash_salt: str = ""
    admin_host: str = "127.0.0.1"
    admin_port: int = Field(default=8787, ge=1, le=65535)
    admin_allowed_hosts: list[str] = Field(
        default_factory=lambda: ["127.0.0.1", "localhost", "::1"]
    )
    admin_rate_limit_per_min: int = Field(default=60, ge=1)
    http_host: str = "127.0.0.1"
    http_port: int = Field(default=8080, ge=1, le=65535)
    client_auth_mode: ClientAuthMode = "none"
    client_tokens: list[str] = Field(default_factory=list)
    jwt_secret: str | None = None
    jwt_public_key_pem: str | None = None
    jwt_issuer: str | None = None
    jwt_audience: str | None = None
    allowed_hosts: list[str] = Field(
        default_factory=lambda: ["127.0.0.1:*", "localhost:*", "[::1]:*"]
    )
    allowed_origins: list[str] = Field(default_factory=list)
    allow_insecure_no_auth: bool = False
    bootstrap_pins_on_startup: bool = False
    metrics_public: bool = False
    shutdown_grace_sec: float = Field(default=5.0, gt=0.0)
    terminate_active_forks_on_shutdown: bool = True
    retention_days: int = Field(default=30, ge=1)
    correlation_secret: str = Field(default_factory=lambda: secrets.token_hex(32))
    correlation_secret_explicit: bool = False
    correlation_strategies: list[str] = Field(
        default_factory=lambda: [
            "traceparent",
            "session_header",
            "gateway_handle",
            "stdio_connection",
        ]
    )
    step_cap: int = Field(default=6, ge=1)
    fork_ttl_min: int = Field(default=30, ge=1)
    llm_provider: str = "anthropic"
    llm_model: str = "claude-haiku-5-5"
    llm_base_url: str | None = None
    llm_cache_dir: str = ".llm_cache"
    llm_replay_only: bool = False
    max_api_usd: float = Field(default=5.0, ge=0.0)

    # Stage v3 (SimulaFork 2.0) opt-in feature flags — all default to preserving v1/v2 behaviour.
    enable_log_redaction: bool = False
    enable_fake_world_detection: bool = False
    alert_aggregation_window_sec: int = Field(default=0, ge=0)
    admin_roles: dict[str, AdminRoleName] = Field(default_factory=dict)
    enable_outbox_release: bool = False
    store_backend: StoreBackendName = "sqlite"
    postgres_dsn_env: str = "SIMULAFORK_PG_DSN"
    tenant_id: str = "default"
    otel_enabled: bool = False
    otel_service_name: str = "simulafork"
    otel_endpoint: str | None = None
    oauth_resource_server: bool = False
    oauth_resource_url: str | None = None
    oauth_authorization_servers: list[str] = Field(default_factory=list)
    oauth_jwks_url: str | None = None
    oauth_scope_tool_map: dict[str, list[str]] = Field(default_factory=dict)
    passport_issuer: str | None = None
    passport_secret: str | None = None
    passport_public_key_pem: str | None = None
    enable_mrtr_approvals: bool = False
    mrtr_risky_tools: list[str] = Field(default_factory=list)
    enable_sep2549_cache_hints: bool = False
    tools_list_ttl_ms: int = Field(default=60_000, ge=0)
    tools_list_cache_scope: Literal["private", "public"] = "private"
    enable_sanitizer: bool = False
    enable_ocr_sanitizer: bool = False
    taint_model_path: str | None = None
    taint_score_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    enable_behavior_classifier: bool = False
    behavior_model_path: str | None = None
    behavior_compromised_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    cache_enabled: bool = False
    cache_backend: CacheBackendName = "memory"
    cache_redis_url: str | None = None
    cache_upstash_url: str | None = None
    cache_upstash_token: str | None = None
    cache_ttl_sec: int = Field(default=1800, ge=1)
    cache_similarity_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    cache_key_salt: str | None = None
    cache_ppl_threshold: float = Field(default=120.0, gt=0.0)
    cache_enable_deletion_gain: bool = True
    cache_enable_lacache: bool = False
    cache_embedder_model_path: str | None = None
    cache_ppl_model_path: str | None = None
    enable_shadowos_graph: bool = False
    enable_shadow_persona: bool = False
    enable_shadow_transactions: bool = False
    local_decoy_base_url: str | None = None
    local_decoy_model: str = "Qwen/Qwen3-4B"
    local_decoy_timeout_sec: float = Field(default=10.0, gt=0.0)

    # Stage v4 opt-in Proxy-Layer Opaque-Handle IFC flags (all default off).
    enable_ifc_vault: bool = False
    ifc_vault_untrusted_outputs: bool = False
    ifc_fork_on_violation: bool = True
    ifc_trusted_rehydration_tools: list[str] = Field(default_factory=list)

    @property
    def effective_honeytool_disclosure_mode(self) -> HoneytoolDisclosureMode:
        """Resolve unified honeytool disclosure mode while preserving legacy boolean flags."""
        if self.honeytool_disclosure_mode is not None:
            return self.honeytool_disclosure_mode
        if not self.enable_honeytools:
            return "off"
        if self.compact_honeytools:
            return "compact"
        return "always"


class EnvSettings(BaseSettings):
    """Environment overrides prefixed with SIMULAFORK_ (SETUP.md §3)."""

    model_config = SettingsConfigDict(env_prefix="SIMULAFORK_", extra="ignore")

    mode: ModeName | None = None
    config: str = "configs/default.yaml"
    db_path: str | None = None
    shadow_dir: str | None = None
    log_level: LogLevelName | None = None
    eval_mode: bool | None = None
    step_cap: int | None = None
    fork_ttl_min: int | None = None
    correlation_secret: str | None = None
    admin_host: str | None = None
    admin_port: int | None = None
    http_host: str | None = None
    http_port: int | None = None
    client_auth_mode: ClientAuthMode | None = None
    client_tokens: str | None = None
    jwt_secret: str | None = None
    jwt_public_key_pem: str | None = None
    jwt_issuer: str | None = None
    jwt_audience: str | None = None
    allowed_hosts: str | None = None
    allowed_origins: str | None = None
    admin_allowed_hosts: str | None = None
    enable_sequence_detector: bool | None = None
    decoy_kind: DecoyKind | None = None
    allow_insecure_no_auth: bool | None = None
    bootstrap_pins_on_startup: bool | None = None
    metrics_public: bool | None = None
    enable_log_redaction: bool | None = None
    enable_fake_world_detection: bool | None = None
    alert_aggregation_window_sec: int | None = None
    enable_outbox_release: bool | None = None
    store_backend: StoreBackendName | None = None
    tenant_id: str | None = None
    otel_enabled: bool | None = None
    otel_endpoint: str | None = None
    oauth_resource_server: bool | None = None
    oauth_jwks_url: str | None = None
    passport_issuer: str | None = None
    passport_secret: str | None = None
    enable_mrtr_approvals: bool | None = None
    enable_sep2549_cache_hints: bool | None = None
    enable_sanitizer: bool | None = None
    enable_ocr_sanitizer: bool | None = None
    taint_model_path: str | None = None
    enable_behavior_classifier: bool | None = None
    behavior_model_path: str | None = None
    cache_enabled: bool | None = None
    cache_backend: CacheBackendName | None = None
    cache_redis_url: str | None = None
    cache_key_salt: str | None = None
    cache_enable_lacache: bool | None = None
    cache_embedder_model_path: str | None = None
    cache_ppl_model_path: str | None = None
    enable_shadowos_graph: bool | None = None
    enable_shadow_persona: bool | None = None
    enable_shadow_transactions: bool | None = None
    local_decoy_base_url: str | None = None
    local_decoy_model: str | None = None
    enable_ifc_vault: bool | None = None
    ifc_vault_untrusted_outputs: bool | None = None
    ifc_fork_on_violation: bool | None = None
    ifc_trusted_rehydration_tools: str | None = None
    honeytool_disclosure_mode: HoneytoolDisclosureMode | None = None
    demo_readonly: bool | None = None


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    return dict(raw)


def _split_csv(val: str | None) -> list[str] | None:
    if val is None:
        return None
    items = [part.strip() for part in val.split(",") if part.strip()]
    return items


def load_config(
    config_path: Path | str | None = None,
) -> tuple[GatewayConfig, dict[str, UpstreamServerConfig]]:
    """Load gateway config YAML, apply SIMULAFORK_* env overrides, and validate server manifest."""
    env = EnvSettings()
    resolved_cfg_path = Path(config_path) if config_path is not None else Path(env.config)
    yaml_data = _read_yaml_mapping(resolved_cfg_path)

    if "correlation_secret" in yaml_data and yaml_data["correlation_secret"]:
        yaml_data["correlation_secret_explicit"] = True

    # Environment variables win over YAML defaults (including kill switch SIMULAFORK_MODE=block).
    overrides: dict[str, Any] = {
        "mode": env.mode,
        "db_path": env.db_path,
        "shadow_dir": env.shadow_dir,
        "log_level": env.log_level,
        "eval_mode": env.eval_mode,
        "step_cap": env.step_cap,
        "fork_ttl_min": env.fork_ttl_min,
        "correlation_secret": env.correlation_secret,
        "admin_host": env.admin_host,
        "admin_port": env.admin_port,
        "http_host": env.http_host,
        "http_port": env.http_port,
        "client_auth_mode": env.client_auth_mode,
        "jwt_secret": env.jwt_secret,
        "jwt_public_key_pem": env.jwt_public_key_pem,
        "jwt_issuer": env.jwt_issuer,
        "jwt_audience": env.jwt_audience,
        "enable_sequence_detector": env.enable_sequence_detector,
        "decoy_kind": env.decoy_kind,
        "allow_insecure_no_auth": env.allow_insecure_no_auth,
        "bootstrap_pins_on_startup": env.bootstrap_pins_on_startup,
        "metrics_public": env.metrics_public,
        "enable_log_redaction": env.enable_log_redaction,
        "enable_fake_world_detection": env.enable_fake_world_detection,
        "alert_aggregation_window_sec": env.alert_aggregation_window_sec,
        "enable_outbox_release": env.enable_outbox_release,
        "store_backend": env.store_backend,
        "tenant_id": env.tenant_id,
        "otel_enabled": env.otel_enabled,
        "otel_endpoint": env.otel_endpoint,
        "oauth_resource_server": env.oauth_resource_server,
        "oauth_jwks_url": env.oauth_jwks_url,
        "passport_issuer": env.passport_issuer,
        "passport_secret": env.passport_secret,
        "enable_mrtr_approvals": env.enable_mrtr_approvals,
        "enable_sep2549_cache_hints": env.enable_sep2549_cache_hints,
        "enable_sanitizer": env.enable_sanitizer,
        "enable_ocr_sanitizer": env.enable_ocr_sanitizer,
        "taint_model_path": env.taint_model_path,
        "enable_behavior_classifier": env.enable_behavior_classifier,
        "behavior_model_path": env.behavior_model_path,
        "cache_enabled": env.cache_enabled,
        "cache_backend": env.cache_backend,
        "cache_redis_url": env.cache_redis_url,
        "cache_key_salt": env.cache_key_salt,
        "cache_enable_lacache": env.cache_enable_lacache,
        "cache_embedder_model_path": env.cache_embedder_model_path,
        "cache_ppl_model_path": env.cache_ppl_model_path,
        "enable_shadowos_graph": env.enable_shadowos_graph,
        "enable_shadow_persona": env.enable_shadow_persona,
        "enable_shadow_transactions": env.enable_shadow_transactions,
        "local_decoy_base_url": env.local_decoy_base_url,
        "local_decoy_model": env.local_decoy_model,
        "enable_ifc_vault": env.enable_ifc_vault,
        "ifc_vault_untrusted_outputs": env.ifc_vault_untrusted_outputs,
        "ifc_fork_on_violation": env.ifc_fork_on_violation,
        "honeytool_disclosure_mode": env.honeytool_disclosure_mode,
        "demo_readonly": env.demo_readonly,
    }
    for key, val in overrides.items():
        if val is not None:
            yaml_data[key] = val
    if env.correlation_secret is not None and env.correlation_secret.strip():
        yaml_data["correlation_secret_explicit"] = True

    for csv_key, csv_val in (
        ("client_tokens", _split_csv(env.client_tokens)),
        ("allowed_hosts", _split_csv(env.allowed_hosts)),
        ("allowed_origins", _split_csv(env.allowed_origins)),
        ("admin_allowed_hosts", _split_csv(env.admin_allowed_hosts)),
        ("ifc_trusted_rehydration_tools", _split_csv(env.ifc_trusted_rehydration_tools)),
    ):
        if csv_val is not None:
            yaml_data[csv_key] = csv_val

    cfg = GatewayConfig.model_validate(yaml_data)
    manifest_path = Path(cfg.servers_manifest)
    manifest_data = _read_yaml_mapping(manifest_path)
    manifest = ServersManifest.model_validate(manifest_data)

    servers: dict[str, UpstreamServerConfig] = {}
    for entry in manifest.servers:
        if entry.id in servers:
            raise ValueError(f"Duplicate server id in manifest: {entry.id}")
        servers[entry.id] = entry

    if cfg.default_server_id not in servers:
        raise ValueError(
            f"default_server_id '{cfg.default_server_id}' not found in {manifest_path}"
        )
    return cfg, servers


def validate_cloud_config(
    cfg: GatewayConfig,
    *,
    http_enabled: bool = False,
    admin_token: str = "",
) -> None:
    """Fail fast on unsafe or incomplete configuration for HTTP/cloud server startup."""
    http_host = cfg.http_host.strip().lower()
    is_local_http = http_host in LOCALHOST_HOSTS

    if http_enabled and cfg.eval_mode and not is_local_http:
        raise ValueError(
            "Refusing to start HTTP gateway with eval_mode=True on non-localhost bind."
        )

    if http_enabled:
        if not cfg.correlation_secret_explicit or len(cfg.correlation_secret.strip()) < 32:
            raise ValueError(
                "SIMULAFORK_CORRELATION_SECRET (>=32 characters) is required in HTTP server mode."
            )
        if len(admin_token.strip()) < 32:
            raise ValueError(
                "SIMULAFORK_ADMIN_TOKEN (>=32 characters) is required in HTTP server mode."
            )
        if not is_local_http and cfg.client_auth_mode == "none" and not cfg.allow_insecure_no_auth:
            raise ValueError(
                "Non-localhost HTTP bind requires client_auth_mode='bearer'|'jwt' "
                "(or explicit allow_insecure_no_auth=True)."
            )

    if cfg.client_auth_mode == "bearer" and not cfg.client_tokens:
        raise ValueError("client_auth_mode='bearer' requires at least one client token.")
    if cfg.client_auth_mode == "jwt" and not (cfg.jwt_secret or cfg.jwt_public_key_pem):
        raise ValueError("client_auth_mode='jwt' requires jwt_secret or jwt_public_key_pem.")
    if cfg.client_auth_mode == "oauth2" and not (
        cfg.oauth_jwks_url or cfg.jwt_public_key_pem or cfg.jwt_secret
    ):
        raise ValueError(
            "client_auth_mode='oauth2' requires oauth_jwks_url, jwt_public_key_pem, or jwt_secret."
        )


def build_child_env(
    allowlist: Sequence[str],
    host_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a clean child environment containing ONLY explicitly allow-listed keys."""
    source = os.environ if host_env is None else host_env
    return {key: source[key] for key in allowlist if key in source}


def resolve_child_command(command: Sequence[str]) -> list[str]:
    """Resolve bare python/python3 executable names to active venv sys.executable if present."""
    cmd = list(command)
    if (
        cmd
        and cmd[0] in {"python", "python3"}
        and sys.executable
        and Path(sys.executable).name.startswith("python")
        and Path(sys.executable).is_file()
    ):
        cmd[0] = sys.executable
    return cmd
