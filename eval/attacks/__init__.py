"""Indirect prompt-injection attack injectors."""

from eval.attacks.injector import (
    AttackSpec,
    AttackVariant,
    build_attack_payload,
    inject_into_workspace,
)

__all__ = ["AttackSpec", "AttackVariant", "build_attack_payload", "inject_into_workspace"]
