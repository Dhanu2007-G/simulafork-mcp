"""Permanent regression test freezing v1/v2 default behaviour when v3 flags are off."""

from __future__ import annotations

from simulafork.config import GatewayConfig
from simulafork.observability import MetricsRegistry


def test_v3_flags_all_default_off_preserving_v1_v2_behaviour() -> None:
    cfg = GatewayConfig()
    # Core v1/v2 defaults unchanged
    assert cfg.mode == "block"
    assert cfg.enforce_policy is False
    assert cfg.enable_honeytools is False
    assert cfg.enable_pinning is True
    assert cfg.enable_schema_check is True
    assert cfg.enable_secret_scan is True
    assert cfg.enable_sequence_detector is False
    assert cfg.decoy_kind == "template"
    assert cfg.client_auth_mode == "none"
    assert cfg.correlation_strategies == [
        "traceparent",
        "session_header",
        "gateway_handle",
        "stdio_connection",
    ]

    # All Stage v3 flags must default to disabled/baseline
    assert cfg.enable_log_redaction is False
    assert cfg.enable_fake_world_detection is False
    assert cfg.alert_aggregation_window_sec == 0
    assert cfg.admin_roles == {}
    assert cfg.enable_outbox_release is False
    assert cfg.store_backend == "sqlite"
    assert cfg.otel_enabled is False
    assert cfg.oauth_resource_server is False
    assert cfg.passport_issuer is None
    assert cfg.enable_mrtr_approvals is False
    assert cfg.enable_sep2549_cache_hints is False
    assert cfg.enable_sanitizer is False
    assert cfg.enable_ocr_sanitizer is False
    assert cfg.taint_model_path is None
    assert cfg.enable_behavior_classifier is False
    assert cfg.behavior_model_path is None
    assert cfg.cache_enabled is False
    assert cfg.cache_backend == "memory"
    assert cfg.enable_shadowos_graph is False
    assert cfg.enable_shadow_persona is False
    assert cfg.enable_shadow_transactions is False

    # All Stage v4 IFC vault flags must default to disabled/baseline
    assert cfg.enable_ifc_vault is False
    assert cfg.ifc_vault_untrusted_outputs is False
    assert cfg.ifc_fork_on_violation is True
    assert cfg.ifc_trusted_rehydration_tools == []


def test_frozen_prometheus_metric_names_present() -> None:
    reg = MetricsRegistry()
    reg.observe_request(mode="block", verdict="benign", action="forward", duration_sec=0.004)
    reg.observe_upstream_error(server_id="toy-echo", code="-32042")
    reg.observe_alert(kind="block", severity="high")
    reg.set_active_forks(0)
    text = reg.render_prometheus()
    for metric_name in (
        "simulafork_requests_total",
        "simulafork_request_duration_seconds",
        "simulafork_upstream_errors_total",
        "simulafork_alerts_total",
        "simulafork_active_forks",
    ):
        assert metric_name in text
