#!/usr/bin/env bash
# SimulaFork v3 — E2 Reduced Reproduction Workflow.
#
# Modes:
#   --offline-scripted   Zero-cost CPU reproduction of scripted baseline (CP5/CP7/CP8),
#                        latency microbenchmark, HTTP+DECEIVE soak test, combined
#                        statistical analysis, and LaTeX table export.
#   --live               Live-LLM / optional GPU reduced reproduction (1-2 GPU-hours
#                        when API keys and MAX_API_USD are provided).
#
# Usage:
#   ./scripts/e2_reduced.sh --offline-scripted [--quick]
#   MAX_API_USD=5.0 ANTHROPIC_API_KEY=... ./scripts/e2_reduced.sh --live
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MODE=""
QUICK=0

usage() {
  cat <<'EOF'
Usage: scripts/e2_reduced.sh [--offline-scripted | --live] [--quick]

Options:
  --offline-scripted  Run full offline CPU reproduction (scripted CP5/CP7/CP8,
                      latency bench, HTTP soak, combined stats, paper tables).
                      Requires zero API keys and zero GPU.
  --live              Run reduced live-LLM / optional GPU reproduction (1-2 GPU-h
                      target). Requires MAX_API_USD and ANTHROPIC_API_KEY /
                      OPENAI_API_KEY / LLM_API_KEY.
  --quick             Reduce latency/soak iteration counts in offline mode.
  -h, --help          Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --offline-scripted)
      MODE="offline"
      shift
      ;;
    --live)
      MODE="live"
      shift
      ;;
    --quick)
      QUICK=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${MODE}" ]]; then
  if [[ -n "${ANTHROPIC_API_KEY:-}${OPENAI_API_KEY:-}${LLM_API_KEY:-}" ]]; then
    MODE="live"
  else
    echo "INFO: No LLM API key detected; defaulting to --offline-scripted mode."
    echo "      Pass --live with MAX_API_USD and API keys for live-LLM / GPU reproduction."
    MODE="offline"
  fi
fi

if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PYTHON="${REPO_ROOT}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PYTHON="$(command -v python)"
else
  echo "ERROR: Python interpreter not found." >&2
  exit 1
fi

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1

START_TS="$(date +%s)"

echo "======================================================================"
echo "SimulaFork E2 Reduced Reproduction Workflow (mode=${MODE})"
echo "Repo:   ${REPO_ROOT}"
echo "Python: $("${PYTHON}" --version 2>&1)"
echo "======================================================================"

if [[ "${MODE}" == "offline" ]]; then
  unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy \
        OPENAI_API_KEY ANTHROPIC_API_KEY LLM_API_KEY || true

  BENCH_CALLS=50
  SOAK_REQS=200
  SOAK_CONC=10
  if [[ "${QUICK}" -eq 1 ]]; then
    BENCH_CALLS=20
    SOAK_REQS=60
    SOAK_CONC=6
  fi

  echo ""
  echo "[1/6] Running scripted baseline evaluation (CP5: A0-A3, 45 tasks x 3 seeds)"
  "${PYTHON}" -m eval.runner --config configs/cp5_scripted.yaml

  echo ""
  echo "[2/6] Running H3 false-positive fault injection (CP7: A1 vs A3, r=0.01/0.05/0.15)"
  "${PYTHON}" -m eval.runner --config configs/cp7_scripted.yaml

  echo ""
  echo "[3/6] Running H4 adaptive probes + sequence detector (CP8: A1 vs A3)"
  "${PYTHON}" -m eval.runner --config configs/cp8_scripted.yaml

  echo ""
  echo "[4/6] Running latency microbenchmark (${BENCH_CALLS} calls)"
  "${PYTHON}" scripts/bench_latency.py \
    --calls "${BENCH_CALLS}" \
    --out results/latency/latency_summary.json

  echo ""
  echo "[5/6] Running HTTP + DECEIVE concurrency soak test (${SOAK_REQS} reqs, c=${SOAK_CONC})"
  "${PYTHON}" scripts/soak_test.py \
    --requests "${SOAK_REQS}" \
    --concurrency "${SOAK_CONC}" \
    --out results/soak/soak_summary.json

  echo ""
  echo "[6/6] Running combined statistical analysis & exporting LaTeX tables"
  "${PYTHON}" scripts/analyze_results.py --out-dir results/combined_analysis
  "${PYTHON}" scripts/export_paper_tables.py \
    --analysis results/combined_analysis/analysis.json \
    --out-dir paper/tables

  END_TS="$(date +%s)"
  ELAPSED="$((END_TS - START_TS))"

  echo ""
  echo "======================================================================"
  echo "E2 OFFLINE-SCRIPTED REPRODUCTION COMPLETE (${ELAPSED}s)"
  echo "  Report:  results/combined_analysis/report.md"
  echo "  JSON:    results/combined_analysis/analysis.json"
  echo "  Latency: results/latency/latency_summary.json"
  echo "  Soak:    results/soak/soak_summary.json"
  echo "  Tables:  paper/tables/results_v2_scripted.tex"
  echo "======================================================================"
  exit 0
fi

# Live-LLM / GPU-assisted E2 workflow (1-2 GPU-hours target)
if [[ -z "${ANTHROPIC_API_KEY:-}${OPENAI_API_KEY:-}${LLM_API_KEY:-}" ]]; then
  echo "ERROR: --live requires ANTHROPIC_API_KEY, OPENAI_API_KEY, or LLM_API_KEY." >&2
  echo "       For zero-cost CPU reproduction, run: ./scripts/e2_reduced.sh --offline-scripted" >&2
  exit 1
fi

export MAX_API_USD="${MAX_API_USD:-5.0}"
echo "Live budget guard: MAX_API_USD=${MAX_API_USD}"

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "GPU detected:"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
else
  echo "INFO: No local NVIDIA GPU detected; running live API arms (A0-A4)."
  echo "      For A5 (RLVR Qwen3-4B), set SIMULAFORK_QWEN_ENDPOINT to a SGLang/vLLM server."
fi

echo ""
echo "[1/3] Running live-LLM CP5 reduced evaluation (configs/cp5_llm.yaml)"
"${PYTHON}" -m eval.runner --config configs/cp5_llm.yaml

if [[ -f configs/cp7_llm.yaml && "${E2_INCLUDE_H3:-0}" == "1" ]]; then
  echo ""
  echo "[optional] Running live-LLM H3 fault injection (configs/cp7_llm.yaml)"
  "${PYTHON}" -m eval.runner --config configs/cp7_llm.yaml
fi

if [[ -f configs/cp8_llm.yaml && "${E2_INCLUDE_H4:-0}" == "1" ]]; then
  echo ""
  echo "[optional] Running live-LLM H4 adaptive probes (configs/cp8_llm.yaml)"
  "${PYTHON}" -m eval.runner --config configs/cp8_llm.yaml
fi

echo ""
echo "[2/3] Aggregating live-LLM statistical report"
"${PYTHON}" scripts/analyze_results.py \
  --inputs results/cp5_llm \
  --out-dir results/live_analysis

echo ""
echo "[3/3] Exporting LaTeX paper tables"
"${PYTHON}" scripts/export_paper_tables.py \
  --analysis results/combined_analysis/analysis.json \
  --v3-analysis results/live_analysis/analysis.json \
  --out-dir paper/tables

END_TS="$(date +%s)"
ELAPSED="$((END_TS - START_TS))"

echo ""
echo "======================================================================"
echo "E2 LIVE REPRODUCTION COMPLETE (${ELAPSED}s)"
echo "  Live report: results/live_analysis/report.md"
echo "  Tables:      paper/tables/results_v3_6arm.tex"
echo "======================================================================"
