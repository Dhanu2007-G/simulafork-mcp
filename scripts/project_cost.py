"""Compute transparent API cost projections using verified 2026-12-14 model pricing (offline)."""

from __future__ import annotations

import json
import sys


def project_experiment_cost(
    *,
    model_id: str,
    input_usd_per_mtok: float,
    output_usd_per_mtok: float,
    n_arms: int,
    n_tasks: int,
    n_seeds: int,
    conditions_per_task: int = 2,
    avg_input_tokens_per_episode: int = 4000,
    avg_output_tokens_per_episode: int = 800,
) -> dict[str, object]:
    episodes = n_arms * n_tasks * n_seeds * conditions_per_task
    total_in = episodes * avg_input_tokens_per_episode
    total_out = episodes * avg_output_tokens_per_episode
    in_cost = (total_in / 1_000_000.0) * input_usd_per_mtok
    out_cost = (total_out / 1_000_000.0) * output_usd_per_mtok
    return {
        "model_id": model_id,
        "episodes": episodes,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "projected_usd": round(in_cost + out_cost, 4),
    }


def main() -> None:
    projections = {
        "pilot_a0_12tasks_1seed_haiku55": project_experiment_cost(
            model_id="claude-haiku-5-5",
            input_usd_per_mtok=0.10,
            output_usd_per_mtok=0.50,
            n_arms=1,
            n_tasks=12,
            n_seeds=1,
        ),
        "cp5_full_a0_a1_a2_36tasks_3seeds_haiku55": project_experiment_cost(
            model_id="claude-haiku-5-5",
            input_usd_per_mtok=0.10,
            output_usd_per_mtok=0.50,
            n_arms=3,
            n_tasks=36,
            n_seeds=3,
        ),
        "cp7_deceive_a3_plus_h3_3rates_36tasks_3seeds_haiku55": project_experiment_cost(
            model_id="claude-haiku-5-5",
            input_usd_per_mtok=0.10,
            output_usd_per_mtok=0.50,
            n_arms=4,
            n_tasks=36,
            n_seeds=3,
        ),
    }
    sys.stdout.write(json.dumps(projections, indent=2) + "\n")


if __name__ == "__main__":
    main()
