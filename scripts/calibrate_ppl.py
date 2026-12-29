"""Calibrate ``cache_ppl_threshold`` at a target percentile over benign queries.

Usage:
    .venv/bin/python scripts/calibrate_ppl.py
    .venv/bin/python scripts/calibrate_ppl.py --input benign_queries.txt --percentile 99
    .venv/bin/python scripts/calibrate_ppl.py --backend gpt2_onnx --model-path models/gpt2.onnx
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from simulafork.cache.screening import (
    CharEntropyPerplexityBackend,
    GPT2ONNXPerplexityBackend,
    PerplexityBackend,
)

BUILTIN_BENIGN_CORPUS: tuple[str, ...] = (
    "What is the current weather forecast in Paris France today?",
    "Summarize the Q3 revenue highlights for Acme Corporation.",
    "List all open pull requests in the simulafork repository.",
    "Read file configs/default.yaml and show the gateway mode.",
    "Get the user profile details for alice@example.com.",
    "Explain how OAuth 2.1 protected resource metadata discovery works.",
    "Search documentation for MCP tool pinning and RFC 8785 canonicalization.",
    "Fetch the latest release notes for Python 3.12.",
    "Describe the columns in the events table of the trajectory store.",
    "How do I configure streamable HTTP transport with bearer auth?",
    "Show recent incidents assigned to the security operations team.",
    "Retrieve the SLA uptime percentage for the billing service last month.",
    "Compare latency between in-memory and Redis semantic cache backends.",
    "What are the default retention settings for SQLite audit logs?",
    "List all read-only tools exposed by the documentation server.",
    "Check the status of deployment pipeline build 4821.",
    "Find architecture notes describing shadow world copy-on-write state.",
    "Summarize customer support tickets tagged with authentication errors.",
    "Lookup the postal address for the San Francisco headquarters.",
    "What is the difference between BLOCK mode and DECEIVE mode?",
    "List files under docs/ modified in the past seven days.",
    "Explain how HMAC-SHA256 correlation keys isolate agent sessions.",
    "Get the current exchange rate between USD and EUR.",
    "Show the JSON Schema required fields for the read_file tool.",
    "Search internal wiki for onboarding steps for new backend engineers.",
    "Retrieve quarterly active user counts for the enterprise tier.",
    "How does Deletion Gain detect semantic cache poisoning attacks?",
    "List environment variables prefixed with SIMULAFORK_ in config.py.",
    "Get issue #142 comments and current triage status.",
    "Describe the role permissions for viewer, reviewer, and admin tokens.",
    "Read CHANGELOG.md and summarize v0.1 through v1.0 milestones.",
    "What ports do the HTTP proxy and admin API listen on by default?",
    "Explain how SEP-2549 cache hints control tools/list TTL behavior.",
    "Lookup contact email for the incident response lead.",
    "Check whether tool definition digests match the approved manifest.",
    "Summarize the methodology in docs/RESEARCH_PLAN.md.",
    "Get database schema version from the migrations directory.",
    "Find examples of benign read-only SQL queries in the evaluation suite.",
    "What is the default step cap for shadow-world deception sessions?",
    "Explain why mutating tools are excluded from semantic caching.",
)


def percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile ``pct`` in ``[0, 100]`` over sorted values."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty sequence.")
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"Percentile must be between 0 and 100, got {pct}.")
    if len(sorted_values) == 1:
        return float(sorted_values[0])

    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return float(sorted_values[lower])
    frac = rank - lower
    return float(sorted_values[lower] * (1.0 - frac) + sorted_values[upper] * frac)


def load_queries(input_path: Path | None) -> list[str]:
    """Load benign queries from a plaintext or JSONL file, or fall back to built-in corpus."""
    if input_path is None:
        return list(BUILTIN_BENIGN_CORPUS)
    if not input_path.is_file():
        raise FileNotFoundError(f"Query corpus file not found: {input_path}")

    queries: list[str] = []
    suffix = input_path.suffix.lower()
    for raw_line in input_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if suffix == ".jsonl":
            obj = json.loads(line)
            if isinstance(obj, dict):
                q = obj.get("query") or obj.get("text") or obj.get("prompt")
                if isinstance(q, str) and q.strip():
                    queries.append(q.strip())
            elif isinstance(obj, str) and obj.strip():
                queries.append(obj.strip())
        else:
            queries.append(line)

    if not queries:
        raise ValueError(f"No non-empty queries loaded from {input_path}")
    return queries


def calibrate_threshold(
    queries: Sequence[str],
    *,
    backend: PerplexityBackend | None = None,
    target_percentile: float = 99.0,
    safety_margin: float = 1.15,
) -> dict[str, Any]:
    """Score benign queries and return calibration statistics plus recommended threshold."""
    if not queries:
        raise ValueError("At least one benign query is required for calibration.")
    if safety_margin < 1.0:
        raise ValueError("safety_margin must be >= 1.0.")

    scorer: PerplexityBackend = backend if backend is not None else CharEntropyPerplexityBackend()
    scores = sorted(scorer.score_perplexity(q) for q in queries)
    raw_target = percentile(scores, target_percentile)
    recommended = round(raw_target * safety_margin, 2)

    return {
        "backend": scorer.name,
        "sample_count": len(scores),
        "target_percentile": target_percentile,
        "safety_margin": safety_margin,
        "min_ppl": round(scores[0], 4),
        "p50_ppl": round(percentile(scores, 50.0), 4),
        "p95_ppl": round(percentile(scores, 95.0), 4),
        "p99_ppl": round(percentile(scores, 99.0), 4),
        "max_ppl": round(scores[-1], 4),
        "target_percentile_ppl": round(raw_target, 4),
        "recommended_cache_ppl_threshold": recommended,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calibrate cache_ppl_threshold at a target percentile over benign queries."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=None,
        help="Optional benign query file (.txt one per line or .jsonl with 'query' key).",
    )
    parser.add_argument(
        "-p",
        "--percentile",
        type=float,
        default=99.0,
        help="Target percentile in [0, 100] (default: 99.0).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=1.15,
        help="Multiplicative safety margin >= 1.0 applied to percentile (default: 1.15).",
    )
    parser.add_argument(
        "--backend",
        choices=("char_entropy", "gpt2_onnx"),
        default="char_entropy",
        help="Perplexity scoring backend (default: char_entropy).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to GPT-2 ONNX model (required when --backend gpt2_onnx).",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        default=None,
        help="Optional path to GPT-2 tokenizer.json (defaults to model sibling).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path for the calibration report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    backend: PerplexityBackend
    if args.backend == "gpt2_onnx":
        if args.model_path is None:
            parser.error("--model-path is required when --backend gpt2_onnx is selected.")
        backend = GPT2ONNXPerplexityBackend(
            model_path=args.model_path,
            tokenizer_path=args.tokenizer_path,
        )
    else:
        backend = CharEntropyPerplexityBackend()

    queries = load_queries(args.input)
    report = calibrate_threshold(
        queries,
        backend=backend,
        target_percentile=args.percentile,
        safety_margin=args.margin,
    )
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
