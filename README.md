# SimulaFork MCP — Dual-Mode Security Gateway & Research Testbed

**SimulaFork** is an inline, MCP **2026-07-28** security gateway supporting matched **`BLOCK`** (hard refusal) and **`DECEIVE`** (stateless session-pinned ShadowOS forking) policies over a shared four-layer detection pipeline, RFC 8785 JCS tool schema pinning, Copy-on-Write shadow workspace isolation, a non-executing outbox, and transactional H3 false-positive rollback.

> **Quick Links:** [Research Manuscript (`paper/main.tex`)](paper/main.tex) · [Artifact Evaluation (`ARTIFACT_EVALUATION.md`)](ARTIFACT_EVALUATION.md) · [STRIDE Red-Team Audit (`docs/THREAT_MODEL_STRIDE.md`)](docs/THREAT_MODEL_STRIDE.md) · [Baselines Audit (`docs/BASELINES_VERIFICATION.md`)](docs/BASELINES_VERIFICATION.md) · [ML Model Card (`results/models/MODEL_CARD.md`)](results/models/MODEL_CARD.md)

---

## Verified Benchmark & Engineering Snapshot

| Area | Evidence Tier | Key Verified Result | Artifact |
| --- | --- | --- | --- |
| **Core Tests & Coverage** | Local CPU | `398` passed (`4` skipped, `-W error`), `91%` offline-core branch coverage (`89%` incl. live-only `postgres.py`), `mypy --strict` & `ruff` clean | `.github/workflows/ci.yml` |
| **Red-Team Security Suite** | Executable Invariants | `26+` tests across 10 attack classes (`F-01`–`F-04` patched & regression-tested) | `tests/test_redteam_security_invariants.py` |
| **Official AgentDojo v1.2** | Gateway Qualification | `97/97` benign utility (`BLOCK`/`DECEIVE`), `25/26 -> 0/26` real harm, `47` shadow steps | `results/qualification/agentdojo_gateway.json` |
| **Routed Baselines & H3 Sweep** | Scripted Reference (`1,008` trials) | `100%` `GatewayPipeline`-routed (`A0`, `A1`, `MCP-Guard`, `SEMFW`, `A4`, `A_PROG`); `6/6` recovered at `10%` FPR | `results/agentdojo_scripted_h3/summary.json` |
| **Live 3-Family GPU Study** | Live CUDA (`594` eps, L4/T4) | `-10.67 pp` Zero-FP Honeytool Perturbation Tax (`p_Holm=0.031`, `0/75` FPs); `SmolLM3` `2/25 -> 0/25` *(underpowered, MDE=`33.4 pp`)* | `results/live_models/colab_l4_phase_b/` |
| **Layer 4 Behavioral ML (v2)** | OOD Hard-Negative (`n=400` test) | Pure-Python RF: ROC-AUC `0.974`, F1 `0.909`, FPR `10.5%`, ECE `0.060`, `0.019 ms` (`-29 pp` FPR vs v1) | `results/models/ml_benchmark_v2.json` |
| **Qwen3-4B RLVR Decoy** | Live CUDA (`n=36` held-out) | Stage 1 SFT `+0.3597` (`p_Holm=0.0015`, `91.7%` JSON/ledger, `0/36` leaks); hard-gated `beta=0.04` GRPO ready | `results/training/colab_l4_phase_b_rlvr/` |
| **Sustained Soak & DR Drill** | Local HTTP + Online Backup | `89,745` reqs / `121s`, `0` errors, `p99=18.40 ms`, FD delta `-4`, `100%` row-level SHA-256 backup parity | `results/performance/production_drill.json` |
| **Blinded Human Review** | Mode-Masked Workbench | `72` blinded items in `grader_ui.html` — **pending 2 human graders** (zero AI-fabricated grades) | `results/review/*/grader_ui.html` |

---

## 60-Second Quickstart

```sh
# 1. Install locked CPU environment (Python 3.12 + uv)
uv sync --locked --dev --python 3.12

# 2. Run quality, typecheck, red-team invariants, and artifact verification
make lint
make typecheck
make test
make artifact-verify

# 3. Launch the Read-Only Replay Studio Showcase (safe public demo mode, seeded traces)
SIMULAFORK_DEMO_READONLY=1 SIMULAFORK_DEMO_SEED_ON_START=1 \
  uv run python -m simulafork.server --config configs/cloud.yaml --port 8080
# Open http://127.0.0.1:8080/replay
```

---

## Cloud Showcase Deployment (`SIMULAFORK_DEMO_READONLY=1`)

SimulaFork ships production and safe **Read-Only Replay Studio** showcase manifests where all mutating routes return `403 demo_readonly_mode` even with a valid admin token:
- **Render.com (1-click free tier):** [deploy/render.yaml](deploy/render.yaml)
- **Fly.io:** [deploy/fly.toml](deploy/fly.toml)
- **Google Cloud Run:** [deploy/cloudrun-service.yaml](deploy/cloudrun-service.yaml)

---

## Reproducible Zero-Cost Colab Pro Notebooks (`MAX_API_USD=0`)

- **WS1 + WS2 (`notebooks/colab_excellence_eval.ipynb`):** Unconfounded 2×2 factorial ablation (`A0`, `A_H`, `A_P`, `A1`, `A_PROG_BLOCK`, `A_PROG_DECEIVE`) + live 4-bit NF4 official AgentDojo-over-MCP across `Qwen2.5-7B-Instruct`, `Mistral-Nemo-Instruct-2407`, and `Qwen2.5-14B-Instruct`.
- **WS4 (`notebooks/colab_excellence_rlvr_h4.ipynb`):** Disjoint `agentdojo_v2` corpus (`600` train / `60` val / `120` OOD `devops` test) → QLoRA SFT → hard-gated KL-anchored (`beta=0.04`) DAPO/GRPO RLVR → live `DeceiveMode` H4 adaptive probe benchmark.

See [ARTIFACT_EVALUATION.md](ARTIFACT_EVALUATION.md) for the complete claim-to-script reproduction table and honest list of pending external runs.

---

## License & Security

Licensed under [LICENSE](LICENSE). See [docs/SECURITY.md](docs/SECURITY.md) and [docs/THREAT_MODEL_STRIDE.md](docs/THREAT_MODEL_STRIDE.md) for threat model and responsible-disclosure details.
