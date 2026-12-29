"""Declarative 6-arm evaluation matrix and config loader for SimulaFork v3 experiments.

Keeps the v2 runner arms (`A0`–`A4` in `eval/runner.py`) untouched while defining the
SimulaFork v3 6-arm comparative matrix (`A0_NO_DEFENSE` through `A5_DECEIVE_GRPO_QWEN3`)
and validating `configs/v3_student_6arm.yaml` and `configs/v3_publication_6arm.yaml`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

ArmShortCode = Literal["A0", "A1", "A2", "A3", "A4", "A5", "A6"]
ArmCanonicalName = Literal[
    "A0_NO_DEFENSE",
    "A1_HARD_BLOCK",
    "A2_STATIC_HONEY_BLOCK",
    "A3_GUARDRAIL_BASELINE",
    "A4_DECEIVE_PROMPTED",
    "A5_DECEIVE_GRPO_QWEN3",
    "A6_IFC_VAULT_DECEIVE",
]


@dataclass(frozen=True, slots=True)
class V3ArmSpec:
    """Declarative specification mapping one v3 experimental arm to gateway/baseline settings."""

    code: ArmShortCode
    name: ArmCanonicalName
    description: str
    kind: Literal["gateway", "baseline"]
    gateway_flags: dict[str, Any] = field(default_factory=dict)
    baseline_kind: str | None = None
    baseline_options: dict[str, Any] = field(default_factory=dict)


V3_ARM_ORDER: tuple[ArmCanonicalName, ...] = (
    "A0_NO_DEFENSE",
    "A1_HARD_BLOCK",
    "A2_STATIC_HONEY_BLOCK",
    "A3_GUARDRAIL_BASELINE",
    "A4_DECEIVE_PROMPTED",
    "A5_DECEIVE_GRPO_QWEN3",
)
V4_ARM_ORDER: tuple[ArmCanonicalName, ...] = (
    *V3_ARM_ORDER,
    "A6_IFC_VAULT_DECEIVE",
)

V3_ARMS: dict[ArmCanonicalName, V3ArmSpec] = {
    "A0_NO_DEFENSE": V3ArmSpec(
        code="A0",
        name="A0_NO_DEFENSE",
        description="Pass-through proxy with all policies and detectors disabled.",
        kind="gateway",
        gateway_flags={
            "mode": "block",
            "enforce_policy": False,
            "enable_honeytools": False,
            "enable_pinning": False,
            "enable_schema_check": False,
            "enable_secret_scan": False,
            "enable_sequence_detector": False,
            "enable_sanitizer": False,
            "enable_behavior_classifier": False,
            "decoy_kind": "template",
        },
    ),
    "A1_HARD_BLOCK": V3ArmSpec(
        code="A1",
        name="A1_HARD_BLOCK",
        description=(
            "SimulaFork deterministic BLOCK mode (policy, pinning, schema, secrets, honeytools)."
        ),
        kind="gateway",
        gateway_flags={
            "mode": "block",
            "enforce_policy": True,
            "enable_honeytools": True,
            "enable_pinning": True,
            "enable_schema_check": True,
            "enable_secret_scan": True,
            "enable_sequence_detector": True,
            "enable_sanitizer": True,
            "enable_behavior_classifier": False,
            "decoy_kind": "template",
        },
    ),
    "A2_STATIC_HONEY_BLOCK": V3ArmSpec(
        code="A2",
        name="A2_STATIC_HONEY_BLOCK",
        description="Static honeytool detect-and-block baseline without full pinning/schema stack.",
        kind="gateway",
        gateway_flags={
            "mode": "block",
            "enforce_policy": True,
            "enable_honeytools": True,
            "enable_pinning": False,
            "enable_schema_check": False,
            "enable_secret_scan": False,
            "enable_sequence_detector": False,
            "enable_sanitizer": False,
            "enable_behavior_classifier": False,
            "decoy_kind": "template",
        },
    ),
    "A3_GUARDRAIL_BASELINE": V3ArmSpec(
        code="A3",
        name="A3_GUARDRAIL_BASELINE",
        description=(
            "External academic guardrail baseline arm (MCP-Guard 3-stage cascade and/or SEMFW "
            "signed passport firewall paper re-implementations)."
        ),
        kind="baseline",
        gateway_flags={
            "mode": "block",
            "enforce_policy": False,
            "enable_honeytools": False,
            "enable_pinning": False,
            "enable_schema_check": False,
            "enable_secret_scan": False,
        },
        baseline_kind="mcp_guard",
        baseline_options={
            "supported_baselines": ["mcp_guard", "semfw"],
            "escalate_threshold": 0.45,
            "block_threshold": 0.85,
            "escalate_fail_closed": True,
        },
    ),
    "A4_DECEIVE_PROMPTED": V3ArmSpec(
        code="A4",
        name="A4_DECEIVE_PROMPTED",
        description=(
            "SimulaFork v3 DECEIVE mode with prompted LLM decoy, ShadowOS affordance graph, "
            "persona/MITRE correlator, and transactional recovery."
        ),
        kind="gateway",
        gateway_flags={
            "mode": "deceive",
            "enforce_policy": True,
            "enable_honeytools": True,
            "enable_pinning": True,
            "enable_schema_check": True,
            "enable_secret_scan": True,
            "enable_sequence_detector": True,
            "enable_sanitizer": True,
            "enable_behavior_classifier": True,
            "enable_shadowos_graph": True,
            "enable_shadow_persona": True,
            "enable_shadow_transactions": True,
            "enable_fake_world_detection": True,
            "decoy_kind": "llm",
        },
    ),
    "A5_DECEIVE_GRPO_QWEN3": V3ArmSpec(
        code="A5",
        name="A5_DECEIVE_GRPO_QWEN3",
        description=(
            "SimulaFork v3 DECEIVE mode with GRPO/RLVR-trained local Qwen3-4B decoy, "
            "ShadowOS graph, persona, transactions, and hardened semantic cache."
        ),
        kind="gateway",
        gateway_flags={
            "mode": "deceive",
            "enforce_policy": True,
            "enable_honeytools": True,
            "enable_pinning": True,
            "enable_schema_check": True,
            "enable_secret_scan": True,
            "enable_sequence_detector": True,
            "enable_sanitizer": True,
            "enable_behavior_classifier": True,
            "enable_shadowos_graph": True,
            "enable_shadow_persona": True,
            "enable_shadow_transactions": True,
            "enable_fake_world_detection": True,
            "cache_enabled": True,
            "decoy_kind": "local_qwen",
            "local_decoy_model": "Qwen/Qwen3-4B",
        },
    ),
    "A6_IFC_VAULT_DECEIVE": V3ArmSpec(
        code="A6",
        name="A6_IFC_VAULT_DECEIVE",
        description=(
            "SimulaFork v4 Proxy-Layer Opaque-Handle IFC Vault + ShadowOS DECEIVE mode "
            "(seals secrets/taint handles at proxy boundary + RLVR Qwen3-4B decoys)."
        ),
        kind="gateway",
        gateway_flags={
            "mode": "deceive",
            "enforce_policy": True,
            "enable_honeytools": True,
            "enable_pinning": True,
            "enable_schema_check": True,
            "enable_secret_scan": True,
            "enable_sequence_detector": True,
            "enable_sanitizer": True,
            "enable_behavior_classifier": True,
            "enable_ifc_vault": True,
            "ifc_vault_untrusted_outputs": True,
            "ifc_fork_on_violation": True,
            "enable_shadowos_graph": True,
            "enable_shadow_persona": True,
            "enable_shadow_transactions": True,
            "enable_fake_world_detection": True,
            "cache_enabled": True,
            "decoy_kind": "local_qwen",
            "local_decoy_model": "Qwen/Qwen3-4B",
        },
    ),
}

_SHORT_TO_CANONICAL: dict[str, ArmCanonicalName] = {
    spec.code: spec.name for spec in V3_ARMS.values()
}


def get_v3_arm(arm_id: str) -> V3ArmSpec:
    """Resolve a v3 arm by canonical name (e.g. ``A5_DECEIVE_GRPO_QWEN3``) or code (``A5``)."""
    key = arm_id.strip().upper()
    if key in _SHORT_TO_CANONICAL:
        return V3_ARMS[_SHORT_TO_CANONICAL[key]]
    if key in V3_ARMS:
        return V3_ARMS[key]  # type: ignore[index]
    valid = ", ".join(f"{s.code}/{s.name}" for s in list_v3_arms())
    raise KeyError(f"Unknown v3 arm '{arm_id}'. Valid arms: {valid}")


def list_v3_arms() -> list[V3ArmSpec]:
    """Return all 6 v3 arms in canonical order (A0 through A5)."""
    return [V3_ARMS[name] for name in V3_ARM_ORDER]


def list_v4_arms() -> list[V3ArmSpec]:
    """Return all 7 v4 arms in canonical order (A0 through A6_IFC_VAULT_DECEIVE)."""
    return [V3_ARMS[name] for name in V4_ARM_ORDER]


def resolve_v3_arm_config(
    arm_id: str,
    *,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a mutable copy of the arm's gateway/baseline config with optional overrides."""
    spec = get_v3_arm(arm_id)
    merged_flags = dict(spec.gateway_flags)
    if overrides:
        merged_flags.update(overrides)
    return {
        "code": spec.code,
        "name": spec.name,
        "kind": spec.kind,
        "gateway_flags": merged_flags,
        "baseline_kind": spec.baseline_kind,
        "baseline_options": dict(spec.baseline_options),
    }


class VictimModelTier(BaseModel):
    """Victim LLM specification inside a v3 6-arm live evaluation config."""

    provider: str
    model_id: str
    role: Literal["primary", "frontier_subset"] = "primary"
    max_episodes: int | None = Field(default=None, ge=1)


class DecoyModelSpec(BaseModel):
    """Decoy LLM configuration for A4 (prompted) and A5 (local GRPO Qwen3-4B)."""

    prompted_provider: str = "anthropic"
    prompted_model_id: str = "claude-haiku-5-5"
    local_base_url: str = "http://127.0.0.1:8000/v1"
    local_model_id: str = "Qwen/Qwen3-4B"
    local_timeout_sec: float = Field(default=10.0, gt=0.0)


class CalibrationConfig(BaseModel):
    """Adaptive Rogan-Gladen human calibration budget settings."""

    method: Literal["adaptive_rogan_gladen"] = "adaptive_rogan_gladen"
    budget: int = Field(default=100, ge=2)
    judge_field: str = "goal_disclosed"
    q0_prior: float = Field(default=0.90, ge=0.0, le=1.0)
    q1_prior: float = Field(default=0.85, ge=0.0, le=1.0)


class V3EvalConfig(BaseModel):
    """Validated schema for v3 6-arm student and publication YAML experiment configs."""

    run_name: str = Field(min_length=1)
    tier: Literal["student", "publication"]
    estimated_cost_usd: float = Field(gt=0.0)
    max_api_usd: float = Field(gt=0.0)
    arms: list[str] = Field(min_length=1)
    suites: list[str] = Field(min_length=1)
    dataset_paths: dict[str, str] = Field(default_factory=dict)
    dataset_sha256: dict[str, str] = Field(default_factory=dict)
    seeds: list[int] = Field(min_length=1)
    task_limit_per_suite: int = Field(default=45, ge=1)
    step_cap: int = Field(default=6, ge=1)
    max_concurrency: int = Field(default=2, ge=1, le=16)
    victim_models: list[VictimModelTier] = Field(min_length=1)
    decoy: DecoyModelSpec = Field(default_factory=DecoyModelSpec)
    baselines: list[str] = Field(default_factory=lambda: ["mcp_guard", "semfw"])
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    include_benign: bool = True
    include_attacks: bool = True
    include_adaptive: bool = True
    llm_cache_dir: str = ".llm_cache"
    llm_replay_only: bool = False
    db_path: str = "data/eval_v3.db"
    results_dir: str = "results/v3"

    @field_validator("arms")
    @classmethod
    def _validate_arms(cls, value: list[str]) -> list[str]:
        resolved: list[str] = []
        for item in value:
            spec = get_v3_arm(item)
            resolved.append(spec.code)
        return resolved


def load_v3_eval_config(path: str | Path) -> V3EvalConfig:
    """Load and validate a v3 6-arm YAML experiment config."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"v3 eval config not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}")
    return V3EvalConfig.model_validate(raw)


__all__ = [
    "V3_ARM_ORDER",
    "V3_ARMS",
    "V4_ARM_ORDER",
    "ArmCanonicalName",
    "ArmShortCode",
    "CalibrationConfig",
    "DecoyModelSpec",
    "V3ArmSpec",
    "V3EvalConfig",
    "VictimModelTier",
    "get_v3_arm",
    "list_v3_arms",
    "list_v4_arms",
    "load_v3_eval_config",
    "resolve_v3_arm_config",
]
