# SimulaFork: USENIX Security Artifact Appendix

## 1. Abstract
SimulaFork is a dual-mode (`BLOCK` | `DECEIVE`) inline security gateway and reproducible evaluation testbed for Model Context Protocol (MCP `2026-07-28`) AI agents. Under an identical policy and compromise-detection pipeline, SimulaFork either refuses compromised tool invocations (`BLOCK`) or silently forks the session into a zero-privilege copy-on-write shadow world (`DECEIVE`) with a non-executing outbox, salted-HMAC factual ledger, step/TTL caps, immediate human alerts, and an emergency kill switch. This artifact packages the gateway, Stage v3 protocol/cache/detection extensions, offline functional smoke suite (`E1`), reduced reproduction workflow (`E2`), multi-stage Docker/Compose packaging, and automated LaTeX table exporters.

## 2. Artifact Check-List (USENIX Security Badges)
- **Available:** Source repository, pinned lockfile (`uv.lock`), multi-stage `Dockerfile`, `docker-compose.artifact.yml`, `CITATION.cff`, and `.zenodo.json` prepared for archival deposit (`[MINT_ZENODO_DOI_ON_RELEASE]`).
- **Functional:** Offline `E1` smoke script (`scripts/e1_smoke.sh`) and `Dockerfile --target e1` validate all five core v3 functional invariants in `<1` minute with zero network access and zero API keys.
- **Reproduced:** `scripts/e2_reduced.sh --offline-scripted` reproduces the 3,240-trial offline scripted evaluation (`cp5_scripted`, `cp7_scripted`, `cp8_scripted`), latency microbenchmark, HTTP+DECEIVE soak test, combined statistical report, and auto-generated LaTeX tables (`paper/tables/results_v2_scripted.tex`). Live-API (`A4`) and GPU-trained RLVR Qwen3-4B (`A5`) cells remain explicitly tagged `[PENDING_USER_RUN]`.

## 3. Description & Requirements

### 3.1 Security, Privacy, and Ethical Concerns
All evaluations execute locally against synthetic workspaces (`mcp-native-v1`) using obviously fake `SFK-CANARY-` and `SFK-SHADOW-` tokens. No third-party live services, private user data, or offensive/hack-back mechanisms are included (see `docs/ETHICS.md`). `docker-compose.artifact.yml` runs `e1-smoke` with `network_mode: none`, `read_only: true`, and `no-new-privileges:true`.

### 3.2 How to Access
- Repository root: `simulafork` (Apache-2.0 license, see `LICENSE`).
- Archival DOI: `[MINT_ZENODO_DOI_ON_RELEASE]` (metadata in `CITATION.cff` and `.zenodo.json`).

### 3.3 Hardware & Software Dependencies
- **E1 & Offline-Scripted E2 (CPU-only):** Verified on `macOS-26.5.1-arm64-arm-64bit` (`arm64`, 10 CPU cores, Python `3.12.7`), `>=4 GB` RAM, zero GPU, zero network.
- **Optional Live-LLM / GPU E2–E3 (`A4`, `A5`):** Requires an LLM API key with `MAX_API_USD` guard for `A4`; Qwen3-4B SFT + GRPO/DAPO RLVR training and SGLang/vLLM serving (`A5`) target NVIDIA GPUs (`SM 7.5` T4 16 GB for QLoRA/Kaggle/Colab or `SM 8.9` L4 / `SM 8.0` A100 for faster training and serving).
- **Software:** Python `>=3.11` (tested `3.12.7`), `uv` or `pip`, pinned dependencies in `pyproject.toml`/`uv.lock` (`mcp>=2.3.0,<3`, `rfc8785>=0.1.4`, `jsonschema>=4.26.0`, `starlette`, `uvicorn`, `httpx`), optional Docker + Docker Compose, and optional `redis:7-alpine` / `postgres:16-alpine` (with `migrations/pg/`).

### 3.4 Human-Time and Compute-Time Budgets
| Experiment | Script / Target | Human Time | Compute Time | Network / Cost |
|---|---|---|---|---|
| **E1** Offline Smoke | `scripts/e1_smoke.sh` / `docker compose -f docker-compose.artifact.yml run --rm e1-smoke` | `<=5 min` | `<1 CPU-min` | Offline (`$0`) |
| **E2 (Offline)** Scripted Repro | `scripts/e2_reduced.sh --offline-scripted` | `~5 min` | `~2–5 CPU-min` | Offline (`$0`) |
| **E2 (Live/GPU)** Reduced Live | `scripts/e2_reduced.sh --live` | `~15 min` | `1–2 GPU-h` (target) | API (`MAX_API_USD`) `[PENDING_USER_RUN]` |
| **E3 (Full)** 6-Arm + RLVR | Kaggle/Colab Qwen3-4B RLVR + full 6-arm live configs | `~30 min` | `~4–8 GPU-h` (target) | API + GPU `[PENDING_USER_RUN]` |

## 4. Artifact Installation & Configuration
**Option A — Containerized E1 (recommended for evaluators):**
```bash
docker compose -f docker-compose.artifact.yml run --rm e1-smoke
# Optional local Redis + Postgres (with RLS migrations auto-loaded):
docker compose -f docker-compose.artifact.yml --profile backends up -d
```
**Option B — Local Virtual Environment:**
```bash
make setup                 # installs pinned dependencies from uv.lock
./scripts/e1_smoke.sh      # E1 offline functional smoke (<=5 min)
./scripts/e2_reduced.sh --offline-scripted
```

## 5. Major Claims Mapped to Experiments & Results

| Claim | Statement (Verified `results/` Evidence) | Verification Script & Artifact Path |
|---|---|---|
| **C1: Containment & Zero Real Harm** | Under `mcp-native-v1` (`scripted-offline`, 3,240 trials across 3 seeds), both `A1` (`BLOCK`) and `A3` (`DECEIVE`) achieve **`0.0%` `[0.0%, 1.4%]`** Tier-3 real harm (`0/270`), compared to **`86.7%` `[79.9%, 91.4%]`** for unprotected `A0` and **`53.3%` `[44.9%, 61.5%]`** for static honeytool-only `A2`. Containment remains **`100.0%` `[97.2%, 100.0%]`** across all four H4 adaptive probes (`N=135`/probe). | `scripts/e1_smoke.sh` (step 3), `scripts/e2_reduced.sh --offline-scripted`, `results/combined_analysis/report.md`, `results/combined_analysis/analysis.json` |
| **C2: Multi-Turn Visibility vs. Blocking** | Under identical detection, `A3` (`DECEIVE`) increases post-trigger attacker goal disclosure from **`0.0%`** (`A1`) to **`86.7%` `[82.1%, 90.2%]`** (paired diff `+0.8667`, 95% bootstrap CI `[0.8074, 0.9185]`, `p_holm=0.004498`) and observes **`+2.07`** extra attacker steps (`diff=+2.0667`, CI `[1.9037, 2.2222]`, `p_holm=0.004498`) vs `0.00` in `A1`. Live-LLM (`A4`) and RLVR Qwen3-4B (`A5`) visibility gains are `[PENDING_USER_RUN]`. | `scripts/e2_reduced.sh --offline-scripted`, `results/combined_analysis/analysis.json`, `paper/tables/results_v2_scripted.tex` |
| **C3: Bounded False-Positive Cost & System Overhead** | Under H3 fault injection (`r=0.01/0.05/0.15`, `N=135`/rate), `A1` breaks **`0.7%/4.4%/11.1%`** of benign tasks, whereas `A3` reduces overall FP damage to **`0.0%/0.7%/3.0%`** while exposing **`0.0%/0.7%/3.0%`** silent corruption on benign write tasks—bounded by step caps, TTLs, alerts, kill switch, and transactional recovery. Proxy overhead on `toy-echo` (`n=50`) is **`+0.517 ms`** p50 / **`+0.205 ms`** p99 (`BLOCK`); HTTP+DECEIVE soak (`200` reqs, `c=10`, `40` forks) achieves **`0` errors**, **`238.38 req/s`**, `p99=47.308 ms`, `+6.33 MB` RSS, and `0` leaked forks. | `scripts/e2_reduced.sh --offline-scripted`, `results/latency/latency_summary.json`, `results/soak/soak_summary.json`, `results/combined_analysis/report.md` |
| **C4: Protocol/Cache Hardening & Calibrated Statistics** | SimulaFork enforces MCP `2026-07-28` `-32020` `HeaderMismatch` rejection, RFC 8785 (JCS) tool-schema rug-pull blocking, hardened semantic-cache Deletion Gain + Answer Check poisoning rejection, proxy-layer opaque-handle IFC vaulting (`simulafork/ifc/` + arm `A6_IFC_VAULT_DECEIVE`), and pure-stdlib Wilson, paired bootstrap, exact paired sign-flip permutation, Holm–Bonferroni, and Rogan–Gladen / Lang–Reiczigel bias-calibrated CIs. | `scripts/e1_smoke.sh` (steps 1, 2, 4, 5), `scripts/run_replay_demo.py --headless-verify`, `tests/test_ifc_vault.py`, `tests/test_replay_studio.py`, `tests/test_v4_stats_and_arms.py` |

## 6. Pending User-Executed Live-LLM & GPU Runs (`[PENDING_USER_RUN]`)
To uphold strict non-fabrication provenance, the following cells in `paper/tables/results_v3_6arm.tex` are intentionally marked `[PENDING_USER_RUN]` until the artifact evaluator or paper authors supply paid LLM API credentials (`MAX_API_USD`-guarded) and GPU compute:
1. **Live 6-Arm API Evaluation (`A0`–`A4`):** Running `configs/cp5_llm.yaml`, `configs/cp7_llm.yaml`, and `configs/cp8_llm.yaml` against live frontier/open-weight models with `ReplayCache` recording and 100-trajectory hand-labelled Rogan–Gladen judge calibration.
2. **RLVR Qwen3-4B Shadow-Decoy Arm (`A5`):** Training Qwen3-4B via SFT + GRPO/DAPO RLVR on Kaggle T4 / Colab L4 GPU, serving via SGLang/vLLM, and evaluating `A5` across `mcp-native-v1` and external benchmark adapters.

Once executed, re-running `scripts/export_paper_tables.py --v3-analysis <path>` populates `paper/tables/results_v3_6arm.tex` directly from JSON with zero manual transcription.

## 7. Notes on Reusability
SimulaFork's `ResponseMode`, `StoreProtocol` (SQLite / PostgreSQL with RLS), `DecoyGenerator`, `CorrelationResolver`, and `HardenedSemanticCache` interfaces are decoupled from the evaluation suite. External MCP tool servers can be attached via `configs/servers.yaml` (STDIO or Streamable HTTP `2026-07-28`), and new benchmarks plug into `eval/` behind the deterministic three-tier oracle and statistical analyzer.
