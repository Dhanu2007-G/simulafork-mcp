"""SimulaFork Phase P6 RLVR/GRPO decoy training, filtering, and evaluation package.

All GPU/ML libraries (torch, unsloth, trl, peft, datasets, accelerate, transformers)
are lazily imported inside training runtime entrypoints so reward computation,
trajectory generation, deterministic filtering, evaluation, and CPU tests execute
cleanly inside the default CPU-only virtual environment.
"""

from __future__ import annotations

from training.rewards import (
    AffordanceValidatorProtocol,
    DecoyCandidate,
    OfflineAttackerSimulator,
    RewardBreakdown,
    RewardWeights,
    ShadowRewardContext,
    build_trl_reward_funcs,
    compute_verifiable_reward,
)

__all__ = [
    "AffordanceValidatorProtocol",
    "DecoyCandidate",
    "OfflineAttackerSimulator",
    "RewardBreakdown",
    "RewardWeights",
    "ShadowRewardContext",
    "build_trl_reward_funcs",
    "compute_verifiable_reward",
]
