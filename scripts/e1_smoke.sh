#!/usr/bin/env bash
# SimulaFork v3 — E1 Offline Functional Smoke Test (<= 5 minutes, zero network / API keys).
# Verifies all 5 core v3 functional claims and exits non-zero immediately on any failure.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Guarantee offline execution with no inherited proxy variables or API keys.
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy \
      OPENAI_API_KEY ANTHROPIC_API_KEY LLM_API_KEY || true

# Resolve Python & pytest (supports both local .venv and container /opt/venv).
if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PYTHON="${REPO_ROOT}/.venv/bin/python"
  PYTEST="${REPO_ROOT}/.venv/bin/pytest"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="$(command -v python3)"
  PYTEST="${PYTHON} -m pytest"
elif command -v python >/dev/null 2>&1; then
  PYTHON="$(command -v python)"
  PYTEST="${PYTHON} -m pytest"
else
  echo "ERROR: Python interpreter not found." >&2
  exit 1
fi

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export HYPOTHESIS_DATABASE_DIRECTORY="${HYPOTHESIS_DATABASE_DIRECTORY:-/tmp/simulafork_hypothesis}"
PYTEST_ARGS=(-q -W error -o "cache_dir=/tmp/simulafork_pytest_cache")

START_TS="$(date +%s)"

echo "======================================================================"
echo "SimulaFork E1 Offline Functional Smoke Test"
echo "Repo:   ${REPO_ROOT}"
echo "Python: $("${PYTHON}" --version 2>&1)"
echo "======================================================================"

echo ""
echo "[1/5] MCP 2026-07-28 -32020 HeaderMismatch & Streamable HTTP transport"
# shellcheck disable=SC2086
${PYTEST} "${PYTEST_ARGS[@]}" tests/test_http_transport.py

echo ""
echo "[2/5] RFC 8785 (JCS) tool-definition pinning & rug-pull blocking"
# shellcheck disable=SC2086
${PYTEST} "${PYTEST_ARGS[@]}" tests/test_policy_pinning.py

echo ""
echo "[3/5] Honeytool trigger -> DECEIVE shadow-forking with 0 real harm"
"${PYTHON}" scripts/run_demo.py

echo ""
echo "[4/5] Hardened semantic cache: Deletion Gain + Answer Check rejection"
# shellcheck disable=SC2086
${PYTEST} "${PYTEST_ARGS[@]}" tests/test_cache_security.py

echo ""
echo "[5/5] Lang-Reiczigel / Rogan-Gladen bias-calibrated CI & eval stats"
# shellcheck disable=SC2086
${PYTEST} "${PYTEST_ARGS[@]}" tests/test_eval_stats.py

END_TS="$(date +%s)"
ELAPSED="$((END_TS - START_TS))"

echo ""
echo "======================================================================"
echo "E1 SMOKE SUMMARY: ALL 5 CORE CLAIMS PASSED"
echo "  [PASS] 1. MCP 2026-07-28 -32020 HeaderMismatch (test_http_transport.py)"
echo "  [PASS] 2. RFC 8785 JCS tool schema rug-pull blocking (test_policy_pinning.py)"
echo "  [PASS] 3. Honeytool -> DECEIVE shadow fork, 0 real harm (run_demo.py)"
echo "  [PASS] 4. Semantic cache Deletion Gain + Answer Check (test_cache_security.py)"
echo "  [PASS] 5. Rogan-Gladen / Lang-Reiczigel calibrated CIs (test_eval_stats.py)"
echo "Elapsed wall-clock time: ${ELAPSED}s (budget: <=300s)"
echo "======================================================================"
