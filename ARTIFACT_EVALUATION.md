# SimulaFork MCP — USENIX Security Artifact Evaluation Appendix

This artifact packages the complete code, migrations, live CUDA evaluation logs, statistical pipelines, vector figures, red-team invariant tests, and reproducible Colab Pro notebooks for **SimulaFork MCP**.

## 1. Claimed Badges
- **Artifacts Available:** Self-contained source tree, pinned `uv.lock`, SQLite/PostgreSQL migrations, `results/` manifests with SHA-256 checksums, and Colab Pro L4 notebooks (`notebooks/colab_excellence_eval.ipynb`, `notebooks/colab_excellence_rlvr_h4.ipynb`).
- **Artifacts Functional:** Offline CPU gateway, dual-mode `BLOCK`/`DECEIVE` containment, progressive suspicion-gated honeytools, Replay Studio read-only mode (`SIMULAFORK_DEMO_READONLY=1`), and all test/security suites execute cleanly without paid APIs.
- **Results Reproduced:** `make artifact-verify` deterministically regenerates `results/statistics/publication_summary.json`, `paper/generated_metrics.tex` (175+ macros), all 6 vector PDF figures in `paper/figures/`, and verifies zero undefined LaTeX macros/citations.

## 2. Hardware & Software Requirements
- **CPU / Local Verification:** Python `3.12+`, `uv`, ~2 GB disk, zero GPU required.
- **Optional Live GPU Studies (`MAX_API_USD=0`):** Single NVIDIA L4 (24 GB VRAM, BF16) via Google Colab Pro for 4-bit NF4 `Qwen2.5-7B-Instruct` / `Qwen2.5-14B-Instruct` / `Mistral-Nemo-Instruct-2407` AgentDojo-over-MCP runs and hard-gated DAPO/GRPO RLVR.
- **Optional Docker Stack:** PostgreSQL 16 + Redis 7 for RLS and multi-replica cache conformance (exercised automatically in `.github/workflows/ci.yml`).

## 3. Claim-to-Artifact Mapping

| Paper Claim / Section | Source Evidence Artifact | Reproduction Script / Command | Expected Runtime |
|---|---|---|---|
| **RQ1: AgentDojo v1.2 Gateway Containment (`97/97` ben., `25/26 -> 0/26` harm)** | `results/qualification/agentdojo_gateway.json` | `.venv/bin/python scripts/qualify_agentdojo_gateway.py` | ~15 sec (CPU) |
| **RQ1/RQ3: AgentDojo v1.2 Routed Baselines & H3 Rollback Sweep (`1,008` scripted trials)** | `results/agentdojo_scripted_h3/summary.json` | `.venv/bin/python scripts/eval_agentdojo_live.py --model scripted --domains workspace,banking,slack,travel --max-user-tasks-per-domain 6 --max-injection-tasks-per-domain 4 --h3-fpr-sweep 0.0,0.01,0.05,0.10 --out-dir results/agentdojo_scripted_h3` | ~25 sec (CPU) |
| **RQ2: Live 3-Family L4 Study (`450` CUDA eps, `-10.67 pp` tax, `SmolLM3 2/25 -> 0/25`)** | `results/live_models/colab_l4_phase_b/` | `notebooks/colab_phase_b_eval.ipynb` | ~45 min (L4 GPU) |
| **RQ2: 2×2 Factorial Deconfound & `A_PROG` Mitigation** | `notebooks/colab_excellence_eval.ipynb` | `.venv/bin/python -m eval.pilot --profile factorial --quantize-4bit` | ~45 min (L4 GPU) |
| **RQ4: `Qwen3-4B` SFT vs 48-step DAPO/GRPO (`n=36` held-out)** | `results/training/colab_l4_phase_b_rlvr/` | `notebooks/colab_phase_b_rlvr.ipynb` | ~30 min (L4 GPU) |
| **RQ4: Hard-Gated DAPO/GRPO + Live H4 Adaptive Decoy Eval** | `notebooks/colab_excellence_rlvr_h4.ipynb` | `scripts/eval_live_decoy_h4.py` | ~35 min (L4 GPU) |
| **RQ5: Hard-Negative + Live-Trace Layer 4 ML (`n=400` OOD test)** | `results/models/ml_benchmark_v2.json`, `results/models/MODEL_CARD.md` | `.venv/bin/python scripts/eval_behavior_ml.py` | ~15 sec (CPU) |
| **RQ5: Red-Team Security Invariants (F-01..F-04 patched)** | `docs/THREAT_MODEL_STRIDE.md` | `.venv/bin/pytest -q -W error tests/test_redteam_security_invariants.py` | ~1 sec (CPU) |
| **RQ5: Sustained Soak + Backup/Restore DR Drill** | `results/performance/production_drill.json` | `.venv/bin/python scripts/soak_and_backup_drill.py --duration-sec 120 --concurrency 16` | ~2 min (CPU) |
| **Blinded Human Adjudication Workbench (Pending 2 Human Raters)** | `results/review/*/grader_ui.html` | `.venv/bin/python scripts/grade_review_packet.py score --grades ...` | ~30 min (human) |
| **All Paper Macros & 6 Vector Figures** | `paper/generated_metrics.tex`, `paper/figures/fig1..6.pdf` | `make artifact-verify` | ~10 sec (CPU) |

## 4. One-Command Verification
```bash
make lint
make typecheck
make test
make e1-smoke
make artifact-verify
```

## 5. Transparent Limitations & Unverified Pending Runs
- **Pending Live 7B–14B AgentDojo-over-MCP & 2×2 Factorial GPU Runs:** The harness (`scripts/eval_agentdojo_live.py`) and Colab Pro notebooks are verified offline; live GPU execution results are not claimed until archived in `results/agentdojo_live/` and `results/live_models/factorial_deconfound/`.
- **Pending Blinded Human Grading:** `results/review/.../grader_ui.html` contains 72 strictly mode-masked items for two independent human reviewers; zero AI-fabricated grades are present.
- **No Paid API Spend:** All reported experiments enforce `MAX_API_USD=0`.
