SHELL := /usr/bin/env bash
UV ?= $(shell command -v uv 2>/dev/null || echo "$(HOME)/.local/bin/uv")
CONFIG ?= configs/default.yaml

ifeq ($(shell test -x "$(UV)" && echo yes),yes)
PY_RUN := "$(UV)" run python
PYTEST_RUN := "$(UV)" run pytest
RUFF_RUN := "$(UV)" run ruff
MYPY_RUN := "$(UV)" run mypy
AUDIT_RUN := "$(UV)" run pip-audit
else ifneq ($(wildcard .venv/bin/python),)
PY_RUN := .venv/bin/python
PYTEST_RUN := .venv/bin/pytest
RUFF_RUN := .venv/bin/ruff
MYPY_RUN := .venv/bin/mypy
AUDIT_RUN := .venv/bin/pip-audit
else
PY_RUN := "$(UV)" run python
PYTEST_RUN := "$(UV)" run pytest
RUFF_RUN := "$(UV)" run ruff
MYPY_RUN := "$(UV)" run mypy
AUDIT_RUN := "$(UV)" run pip-audit
endif

.PHONY: setup lint format typecheck test test-security test-e2e test-replay coverage bench-latency soak-test analyze-results audit run-proxy run-server run-eval run-v3-eval e1-smoke demo

setup:
	@test -x "$(UV)" || { echo "uv not found (install uv or pass UV=/path/to/uv)"; exit 1; }
	"$(UV)" sync --locked --dev --python 3.12

lint:
	$(RUFF_RUN) check simulafork eval tests scripts training
	$(RUFF_RUN) format --check simulafork eval tests scripts training

format:
	$(RUFF_RUN) format simulafork eval tests scripts training

typecheck:
	$(MYPY_RUN) --strict simulafork/

test:
	$(PYTEST_RUN) -W error

test-security:
	$(PYTEST_RUN) -W error tests/test_policy_pinning.py tests/test_policy_schema_and_secrets.py tests/test_block_mode_proxy.py tests/test_admin_api.py tests/test_detect_honeytools_and_tokens.py tests/test_mode_controller.py tests/test_detect_proxy_e2e.py tests/test_sequence_detector.py tests/test_shadow_world.py tests/test_deceive_proxy_e2e.py tests/test_http_transport.py tests/test_hardening_fuzz_soak.py

test-e2e:
	$(PYTEST_RUN) -W error tests/test_proxy_stdio.py tests/test_eval_oracles_and_runner.py tests/test_eval_phase3_suite.py tests/test_http_transport.py

test-replay:
	$(PYTEST_RUN) -W error tests/test_llm_wrapper.py tests/test_eval_phase3_suite.py -k replay

coverage:
	$(PYTEST_RUN) -W error --cov=simulafork/policy --cov=simulafork/detect --cov=simulafork/shadow --cov-report=term-missing

bench-latency:
	$(PY_RUN) scripts/bench_latency.py

soak-test:
	$(PY_RUN) scripts/soak_test.py

analyze-results:
	$(PY_RUN) scripts/analyze_results.py

audit:
	$(AUDIT_RUN)

run-proxy:
	$(PY_RUN) -m simulafork.proxy.cli --config "$(CONFIG)"

run-server:
	$(PY_RUN) -m simulafork.server --config "$(CONFIG)"

run-eval:
	$(PY_RUN) -m eval.runner --config "$(CONFIG)"

run-v3-eval:
	$(PY_RUN) -m eval.v3_runner --config configs/v3_student_6arm.yaml --fixture-mode

e1-smoke:
	bash scripts/e1_smoke.sh

demo:
	$(PY_RUN) scripts/run_demo.py

.PHONY: doctor research-smoke reproduce paper verify-release artifact-verify
doctor:
	$(PY_RUN) -c 'import mcp, sqlite3, sys; print(sys.version, sqlite3.sqlite_version)'
research-smoke:
	$(PY_RUN) -m eval.pilot --limit 2
reproduce:
	$(PY_RUN) -m eval.evidence
artifact-verify:
	$(PY_RUN) scripts/compute_publication_stats.py
	@if $(PY_RUN) -c "import matplotlib" >/dev/null 2>&1; then $(PY_RUN) scripts/generate_excellence_figures.py; \
	elif command -v python3 >/dev/null 2>&1 && python3 -c "import matplotlib" >/dev/null 2>&1; then python3 scripts/generate_excellence_figures.py; \
	else echo "INFO: matplotlib not installed; reusing committed vector figures in paper/figures/."; fi
	$(PY_RUN) scripts/verify_latex_integrity.py
	@if command -v tectonic >/dev/null 2>&1; then tectonic paper/main.tex; \
	elif command -v pdflatex >/dev/null 2>&1; then (cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex); \
	else echo "INFO: No local TeX compiler (tectonic/pdflatex) found; paper/main.tex verified cleanly (PDF built automatically in GitHub Actions CI)."; fi
paper: artifact-verify
verify-release: doctor lint typecheck test research-smoke artifact-verify

.PHONY: qualify paced training-check coverage-release
qualify:
	"$(UV)" run --locked --extra bench python -m eval.qualification
	$(PY_RUN) -m eval.pilot --limit 12
	$(PY_RUN) scripts/build_notebooks.py
	$(PY_RUN) scripts/build_training.py
	$(PYTEST_RUN) -q tests/store_conformance.py

paced:
	$(PY_RUN) scripts/soak_test.py --requests 12000 --duration 300 --concurrency 12 --out results/performance/paced.json

training-check:
	$(PY_RUN) -m training.gen_trajectories --offline-synthetic --max-api-usd 0 --episodes 180 --out-dir data/trajectories
	$(PY_RUN) -m training.filter_trajectories --in-dir data/trajectories --out-dir data/trajectories_filtered
	$(PY_RUN) -m training.sft --dry-run
	$(PY_RUN) -m training.grpo --dry-run --sft-adapter-path checkpoints/sft_qwen3_4b/final_adapter

coverage-release:
	$(PYTEST_RUN) --cov=simulafork --cov-report=term --cov-fail-under=90
