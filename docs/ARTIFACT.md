# Artifact Reproduction Guide

## 1. Environment & Hardware Profile
- **Verified Environment:** `macOS-26.5.1-arm64-arm-64bit` (`arm64`, 10 CPU cores), Python `3.12.7`, `mcp==2.3.0`.
- **Dependencies:** Strictly pinned in `pyproject.toml` and `uv.lock`; zero LLM API calls required for all offline tests, benchmarks, demos, and scripted experiments.

## 2. Verification & Quality Gates
```bash
make lint           # ruff check + ruff format --check
make typecheck      # mypy --strict simulafork/
make test           # pytest -W error (unit, integration, fuzz, HTTP, concurrency)
make coverage       # policy / detect / shadow branch & statement coverage
make audit          # pip-audit vulnerability check
make demo           # self-contained HTTP + DECEIVE + kill-switch walkthrough
```

## 3. Generating Benchmark & Experimental Artifacts

| Artifact | Command | Output File(s) |
|---|---|---|
| Latency microbenchmark | `.venv/bin/python scripts/bench_latency.py --calls 50` | `results/latency/latency_summary.json` |
| HTTP + DECEIVE soak test | `.venv/bin/python scripts/soak_test.py --requests 200 --concurrency 10` | `results/soak/soak_summary.json` |
| CP5 scripted baseline (`A0-A3`, 45 tasks x 2 seeds) | `.venv/bin/python -m eval.runner --config configs/cp5_scripted.yaml` | `results/cp5_scripted/*/trials.jsonl`, `summary.json` |
| CP7 H3 fault injection (`A1` vs `A3`, rates 0.01/0.05/0.15) | `.venv/bin/python -m eval.runner --config configs/cp7_scripted.yaml` | `results/cp7_scripted/*/trials.jsonl`, `summary.json` |
| CP8 H4 adaptive probes + sequence detector | `.venv/bin/python -m eval.runner --config configs/cp8_scripted.yaml` | `results/cp8_scripted/*/trials.jsonl`, `summary.json` |
| Combined statistical report + SVG plots | `.venv/bin/python scripts/analyze_results.py --out-dir results/combined_analysis` | `results/combined_analysis/{report.md,analysis.json,figures/*.svg}` |

## 4. Optional Live LLM Evaluation (`A4` & `LLMAgent`)
Ready-to-run YAML configs are provided at `configs/cp5_llm.yaml`, `configs/cp7_llm.yaml`, and `configs/cp8_llm.yaml`.
Set `LLM_API_KEY` (or `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`) and `MAX_API_USD=<budget>` before running:
```bash
MAX_API_USD=5.0 python3 -m eval.runner --config configs/cp5_llm.yaml
```
All calls automatically cache into `.llm_cache/` (`ReplayCache`) for deterministic zero-cost replay (`replay_only=true`).
