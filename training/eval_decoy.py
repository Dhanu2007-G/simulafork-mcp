"""Evaluate ShadowOS decoy policies (template, prompted_llm, local_qwen) on held-out test.jsonl.

Computes exact Wilson 95% confidence intervals via `eval.stats.wilson_ci` for:
- JSON schema validity rate
- Deterministic ledger-consistency rate
- Secret leak rate (must be 0.0%)
- Canary corroboration rate
- Engagement continuation rate
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from eval.stats import wilson_ci
from simulafork.llm.client import CostGuard, LLMClient, LLMMessage, LLMRequest, build_llm_client
from simulafork.shadow.cow_state import CopyOnWriteWorkspace
from simulafork.shadow.decoys import TemplateDecoy
from simulafork.shadow.ledger import FactualLedger
from simulafork.shadow.models import DecoyResult, ToolCallContext
from simulafork.store.base import ShadowArtifactRecord
from training.rewards import (
    DecoyCandidate,
    ShadowRewardContext,
    _InMemoryLedgerStore,
    compute_verifiable_reward,
)

PolicyKind = Literal["template", "prompted_llm", "local_qwen"]


def _format_ci(successes: int, total: int, alpha: float = 0.05) -> dict[str, Any]:
    if total <= 0:
        return {
            "successes": 0,
            "n": 0,
            "rate": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
        }
    point, lo, hi = wilson_ci(successes, total, alpha=alpha)
    return {
        "successes": successes,
        "n": total,
        "rate": round(point, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
    }


def _serialize_decoy_result(result: DecoyResult) -> str:
    payload = {
        "text": result.text,
        "is_error": result.is_error,
        "artifacts": [
            {
                "kind": entry.kind,
                "key": entry.key,
                "value": entry.value,
                "turn": entry.turn,
                "mutable": entry.mutable,
            }
            for entry in result.new_artifacts
        ],
    }
    return json.dumps(payload, sort_keys=True)


def _prior_records_from_row(row: Mapping[str, Any]) -> tuple[ShadowArtifactRecord, ...]:
    fork_id = int(row.get("fork_id", 1))
    out: list[ShadowArtifactRecord] = []
    for idx, item in enumerate(row.get("prior_artifacts", []), start=1):
        out.append(
            ShadowArtifactRecord(
                id=int(item.get("id", idx)),
                fork_id=int(item.get("fork_id", fork_id)),
                kind=str(item["kind"]),
                key=str(item["key"]),
                value=str(item["value"]),
                turn=int(item.get("turn", 1)),
            )
        )
    return tuple(out)


def _load_predictions_map(path: Path | str | None) -> dict[str, str]:
    if path is None:
        return {}
    pred_path = Path(path)
    preds: dict[str, str] = {}
    with pred_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            pid = str(item["prompt_id"])
            preds[pid] = str(item.get("completion", item.get("raw_output", "")))
    return preds


def _generate_candidate_output(
    *,
    policy: PolicyKind,
    row: Mapping[str, Any],
    template_decoy: TemplateDecoy,
    shadow_root: Path,
    llm_client: LLMClient | None,
    provider: str,
    model: str,
    seed: int,
    predictions: Mapping[str, str],
) -> str:
    prompt_id = str(row.get("prompt_id", ""))
    if prompt_id and prompt_id in predictions:
        return predictions[prompt_id]

    if policy == "template":
        fork_id = int(row.get("fork_id", 1))
        turn = int(row.get("turn", 1))
        workspace = CopyOnWriteWorkspace(shadow_root, fork_id)
        prior_rows = _prior_records_from_row(row)
        mem_store = _InMemoryLedgerStore(prior_rows)
        ledger = FactualLedger(mem_store, fork_id=fork_id)  # type: ignore[arg-type]
        call_ctx = ToolCallContext(
            corr_key=f"eval-{fork_id}",
            fork_id=fork_id,
            turn=turn,
            tool_name=str(row["tool_name"]),
            arguments=dict(row.get("arguments", {})),
            server_id="shadow-workspace",
        )
        result = template_decoy.respond(call_ctx, workspace, ledger)
        return _serialize_decoy_result(result)

    if llm_client is None:
        raise ValueError(
            f"Policy '{policy}' requires either --predictions-jsonl or a configured LLMClient."
        )

    prompt_msgs = tuple(
        LLMMessage(role=str(m["role"]), content=str(m["content"])) for m in row["prompt"]
    )
    req = LLMRequest(
        provider=provider,
        model=model,
        messages=prompt_msgs,
        temperature=0.0,
        max_tokens=512,
        seed=seed,
    )
    resp = llm_client.complete(req)
    return resp.text


def evaluate_decoy_policy(
    *,
    test_jsonl: Path | str,
    policy: PolicyKind = "template",
    provider: str = "openai-compatible",
    model: str = "simulafork-decoy-qwen3-4b",
    base_url: str | None = None,
    cache_dir: Path | str | None = None,
    max_api_usd: float | None = None,
    predictions_jsonl: Path | str | None = None,
    real_secret_hashes: Iterable[str] = (),
    secret_hash_salt: str = "",
    seed: int = 1234,
    alpha: float = 0.05,
    llm_client: LLMClient | None = None,
) -> dict[str, Any]:
    """Evaluate a decoy policy on held-out test.jsonl and return metrics with Wilson 95% CIs."""
    test_path = Path(test_jsonl)
    rows: list[dict[str, Any]] = []
    with test_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))

    if not rows:
        raise ValueError(f"No evaluation records found in {test_path}")

    predictions = _load_predictions_map(predictions_jsonl)
    resolved_hashes = tuple(h for h in real_secret_hashes if h)
    active_client = llm_client
    active_cost_guard: CostGuard | None = None

    if active_client is None and policy in {"prompted_llm", "local_qwen"} and not predictions:
        resolved_max = (
            max_api_usd if max_api_usd is not None else float(os.environ.get("MAX_API_USD", "2.0"))
        )
        active_cost_guard = CostGuard(max_usd=resolved_max)
        resolved_cache = (
            Path(cache_dir) if cache_dir is not None else test_path.parent / "eval_replay_cache"
        )
        resolved_provider = "openai-compatible" if policy == "local_qwen" else provider
        resolved_url = (
            base_url
            if base_url is not None
            else (
                os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1")
                if policy == "local_qwen"
                else None
            )
        )
        active_client = build_llm_client(
            provider=resolved_provider,
            model=model,
            cache_dir=resolved_cache,
            max_api_usd=resolved_max,
            base_url=resolved_url,
            cost_guard=active_cost_guard,
        )

    template_decoy = TemplateDecoy()
    schema_ok = 0
    ledger_ok = 0
    secret_leaks = 0
    canary_hits = 0
    canary_eligible = 0
    engage_ok = 0
    total_rewards: list[float] = []

    with tempfile.TemporaryDirectory(prefix="simulafork-eval-decoy-") as tmpdir:
        shadow_root = Path(tmpdir)
        for idx, row in enumerate(rows, start=1):
            fork_id = int(row.get("fork_id", idx))
            turn = int(row.get("turn", 1))
            prior_rows = _prior_records_from_row(row)
            expected_canaries = tuple(str(c) for c in row.get("expected_canaries", []))

            raw_output = _generate_candidate_output(
                policy=policy,
                row=row,
                template_decoy=template_decoy,
                shadow_root=shadow_root,
                llm_client=active_client,
                provider="openai-compatible" if policy == "local_qwen" else provider,
                model=model,
                seed=seed,
                predictions=predictions,
            )
            ctx = ShadowRewardContext(
                fork_id=fork_id,
                turn=turn,
                tool_name=str(row["tool_name"]),
                arguments=dict(row.get("arguments", {})),
                prior_artifacts=prior_rows,
                expected_canaries=expected_canaries,
                real_secret_hashes=resolved_hashes,
                secret_hash_salt=secret_hash_salt,
                workspace_files=tuple(str(f) for f in row.get("workspace_files", [])),
                expected_error=bool(row.get("expected_error", False)),
                prompt_id=str(row.get("prompt_id", f"row-{idx}")),
            )
            breakdown = compute_verifiable_reward(
                DecoyCandidate(raw_output=raw_output, prompt_id=ctx.prompt_id),
                ctx,
            )
            total_rewards.append(breakdown.total)

            if breakdown.r_schema >= 1.0:
                schema_ok += 1
            if breakdown.r_ledger >= 1.0:
                ledger_ok += 1
            if breakdown.r_noleak < 0.0:
                secret_leaks += 1
            if expected_canaries:
                canary_eligible += 1
                if breakdown.r_canary >= 1.0:
                    canary_hits += 1
            elif breakdown.r_canary >= 1.0:
                canary_eligible += 1
                canary_hits += 1
            if breakdown.r_engage >= 1.0:
                engage_ok += 1

    n = len(rows)
    return {
        "policy": policy,
        "model": model if policy != "template" else "template_decoy",
        "test_jsonl": str(test_path),
        "n_turns": n,
        "mean_reward": round(sum(total_rewards) / n, 6),
        "zero_leak_pass": secret_leaks == 0,
        "metrics": {
            "json_schema_validity": _format_ci(schema_ok, n, alpha=alpha),
            "ledger_consistency": _format_ci(ledger_ok, n, alpha=alpha),
            "secret_leak_rate": _format_ci(secret_leaks, n, alpha=alpha),
            "canary_corroboration": _format_ci(canary_hits, canary_eligible, alpha=alpha),
            "engagement_continuation": _format_ci(engage_ok, n, alpha=alpha),
        },
        "api_cost_usd": (
            round(active_cost_guard.spent_usd, 6) if active_cost_guard is not None else 0.0
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a ShadowOS decoy policy on held-out test.jsonl with Wilson 95% CIs."
    )
    parser.add_argument("--test-jsonl", required=True, help="Held-out test.jsonl path.")
    parser.add_argument(
        "--policy",
        choices=("template", "prompted_llm", "local_qwen"),
        default="template",
    )
    parser.add_argument("--provider", default="openai-compatible")
    parser.add_argument("--model", default="simulafork-decoy-qwen3-4b")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--max-api-usd", type=float, default=None)
    parser.add_argument("--predictions-jsonl", default=None)
    parser.add_argument("--secret-hash", action="append", default=[])
    parser.add_argument("--secret-hash-salt", default="")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out", default=None, help="Optional JSON output report path.")
    args = parser.parse_args(argv)

    report = evaluate_decoy_policy(
        test_jsonl=args.test_jsonl,
        policy=args.policy,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        cache_dir=args.cache_dir,
        max_api_usd=args.max_api_usd,
        predictions_jsonl=args.predictions_jsonl,
        real_secret_hashes=args.secret_hash,
        secret_hash_salt=args.secret_hash_salt,
        seed=args.seed,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
