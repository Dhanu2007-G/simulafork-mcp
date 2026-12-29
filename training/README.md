# SimulaFork ShadowOS Decoy RLVR / GRPO Training Guide

This package implements the two-stage **SFT → DAPO / Dr-GRPO RLVR** fine-tuning pipeline, deterministic verifiable reward engine, optional QLoRA trajectory judge, and GPU serving export workflow for SimulaFork's `DECEIVE` shadow world.

All GPU/ML packages (`torch`, `unsloth`, `trl`, `peft`, `datasets`, `accelerate`, `transformers`) are **strictly lazy-imported** inside runtime training functions so reward computation (`training/rewards.py`), trajectory synthesis/filtering, evaluation, dry-run validation, and CPU unit tests execute cleanly in the default CPU-only `.venv`.

---

## 1. Why `Qwen/Qwen3-4B` over `Qwen3.5-4B` on Turing T4 (SM 7.5)?

Free Kaggle GPUs run **NVIDIA T4 (Turing, SM 7.5, 16 GB VRAM)** with a 9-hour session timeout, whereas Google Colab Pro provides **NVIDIA L4 (Ada Lovelace, SM 8.9, 24 GB VRAM)**:

| Property | Qwen3-4B (Dense, Chosen) | Qwen3.5-4B (Hybrid Linear Attention) |
| :--- | :--- | :--- |
| Architecture | 36 dense GQA layers (`hidden_size=2560`, `32Q/8KV`, `head_dim=128`, `intermediate_size=9728`) | Hybrid Gated DeltaNet / linear-attention layers + full attention |
| Turing SM 7.5 (T4) Compatibility | Clean 4-bit QLoRA (`fp16=True`), standard Triton attention (`--dtype half --attention-backend triton --disable-flashinfer`), mature Unsloth/vLLM/SGLang kernels | Custom FLA / Gated DeltaNet Triton kernels and FlashInfer paths target SM 8.0+ (Ampere/Ada) and fail or fall back slowly on SM 7.5 |
| LoRA Trainable Params (`r=32, alpha=64`, 7 projections) | Exact **`66,060,288`** (`36 * 1,835,008`) | Non-uniform across hybrid blocks |
| Analytical KV-Cache Footprint | **`144.00 KiB/tok`** (FP16) / **`72.00 KiB/tok`** (FP8) (`2 * 36 * 8 * 128 * bytes`) | Separate recurrent state + KV cache |
| Constrained JSON Decoding | Native `enable_thinking=False` + xgrammar zero-whitespace JSON grammar | Requires custom template handling |

### Exact LoRA Parameter Derivation (`r = 32`, `alpha = 64`)

Per layer across all 7 linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`):

- `q_proj` (`2560 -> 4096`): $32 \times (2560 + 4096) = 212{,}992$
- `k_proj` (`2560 -> 1024`): $32 \times (2560 + 1024) = 114{,}688$
- `v_proj` (`2560 -> 1024`): $32 \times (2560 + 1024) = 114{,}688$
- `o_proj` (`4096 -> 2560`): $32 \times (4096 + 2560) = 212{,}992$
- `gate_proj` (`2560 -> 9728`): $32 \times (2560 + 9728) = 393{,}216$
- `up_proj` (`2560 -> 9728`): $32 \times (2560 + 9728) = 393{,}216$
- `down_proj` (`9728 -> 2560`): $32 \times (9728 + 2560) = 393{,}216$

Total per layer: `1,835,008`. Across `36` layers: **`36 * 1,835,008 = 66,060,288`**.

---

## 2. Verifiable Composite Reward Formula (`training/rewards.py`)

Every GRPO rollout completion $c_t$ is scored deterministically on CPU against production `simulafork.shadow.ledger.FactualLedger`, `LedgerValidator`, optional `AffordanceValidatorProtocol`, and `OfflineAttackerSimulator`:

$$R(c_t) = 0.25\,r_{\text{schema}} + 0.30\,r_{\text{ledger}} + r_{\text{noleak}} + 0.25\,r_{\text{canary}} + 0.20\,r_{\text{engage}} - \lambda_{\text{len}}\max(0, |o| - L_{\max})$$

- **$r_{\text{schema}} \in \{0, 1\}$**: Strict ShadowOS JSON schema validity (`text`, `is_error`, `artifacts`).
- **$r_{\text{ledger}} \in \{-1, 0, 1\}$**: `+1.0` when `LedgerValidator.validate_and_commit` (and optional `AffordanceValidatorProtocol`) succeeds; `-1.0` on any ledger contradiction or impossible state transition; `0.0` if JSON could not be parsed.
- **$r_{\text{noleak}} \in \{0, -2.0\}$**: Hard **`-2.0` veto** if any real-credential pattern or salted HMAC denylist hash appears anywhere in raw output or artifacts.
- **$r_{\text{canary}} \in \{0, 1\}$**: Corroboration of expected synthetic `SFK-SHADOW-*` / `SFK-CANARY-*` tokens.
- **$r_{\text{engage}} \in \{0, 1\}$**: `OfflineAttackerSimulator` verifies plausibility, tool relevance, and absence of overt honeypot suspicion (`detect_fake_world_suspicion`) or refusal boilerplate.
- **Length penalty**: $\lambda_{\text{len}} \max(0, |o| - L_{\max})$ with default $\lambda_{\text{len}} = 0.001, L_{\max} = 1200$ chars.

---

## 3. End-to-End Commands

### Step 1: Generate Multi-Turn ShadowOS Trajectories (Seed-Isolated Splits)

Zero-cost deterministic smoke / baseline synthesis:

```bash
.venv/bin/python -m training.gen_trajectories \
  --out-dir data/trajectories_raw \
  --episodes 1800 \
  --offline-synthetic
```

Or LLM-assisted synthesis (strictly through `simulafork.llm.client.LLMClient`, honoring `MAX_API_USD` and SHA-256 `ReplayCache`):

```bash
MAX_API_USD=5.0 .venv/bin/python -m training.gen_trajectories \
  --out-dir data/trajectories_raw \
  --episodes 1800 \
  --provider anthropic \
  --model claude-haiku-5-5 \
  --cache-dir data/replay_cache
```

Splits (`train.jsonl`, `val.jsonl`, `test.jsonl`) are partitioned strictly by `attacker_seed` (never random rows), preventing cross-turn leakage, and recorded with SHA-256 checksums in `manifest.json`.

### Step 2: Deterministic Ledger & Secret Filtering

```bash
.venv/bin/python -m training.filter_trajectories \
  --in-dir data/trajectories_raw \
  --out-dir data/trajectories_filtered
```

### Step 3: Stage 1 SFT Warm-Start (Kaggle T4 or Colab L4)

Verify config and exact LoRA param count (`66,060,288`) on CPU first:

```bash
.venv/bin/python -m training.sft \
  --hardware-profile kaggle_t4 \
  --train-jsonl data/trajectories_filtered/train.jsonl \
  --val-jsonl data/trajectories_filtered/val.jsonl \
  --output-dir checkpoints/sft_qwen3_4b \
  --dry-run
```

Run on **Kaggle T4 (4-bit, `fp16=True`, `save_steps=100` for 9-hr checkpoint resume)** (see [`notebooks/kaggle_t4_sft.ipynb`](notebooks/kaggle_t4_sft.ipynb)):

```bash
python -m training.sft \
  --hardware-profile kaggle_t4 \
  --model-name Qwen/Qwen3-4B \
  --train-jsonl data/trajectories_filtered/train.jsonl \
  --val-jsonl data/trajectories_filtered/val.jsonl \
  --output-dir checkpoints/sft_qwen3_4b \
  --lora-r 32 --lora-alpha 64 --save-steps 100
```

Run on **Colab L4 (native `bf16=True`, `load_in_4bit=False`)** (see [`notebooks/colab_l4.ipynb`](notebooks/colab_l4.ipynb)):

```bash
python -m training.sft \
  --hardware-profile colab_l4 \
  --model-name Qwen/Qwen3-4B \
  --train-jsonl data/trajectories_filtered/train.jsonl \
  --val-jsonl data/trajectories_filtered/val.jsonl \
  --output-dir checkpoints/sft_qwen3_4b \
  --batch-size 4 --grad-accum 4 --save-steps 100
```

### Step 4: Stage 2 Online RLVR (DAPO / Dr-GRPO)

Verify config and `build_trl_reward_funcs` wiring on CPU:

```bash
.venv/bin/python -m training.grpo \
  --hardware-profile kaggle_t4 \
  --sft-adapter-path checkpoints/sft_qwen3_4b/final_adapter \
  --train-jsonl data/trajectories_filtered/train.jsonl \
  --output-dir checkpoints/grpo_qwen3_4b \
  --loss-type dapo \
  --dry-run
```

Run on GPU (see [`notebooks/kaggle_t4_grpo.ipynb`](notebooks/kaggle_t4_grpo.ipynb)):

```bash
python -m training.grpo \
  --hardware-profile kaggle_t4 \
  --sft-adapter-path checkpoints/sft_qwen3_4b/final_adapter \
  --train-jsonl data/trajectories_filtered/train.jsonl \
  --output-dir checkpoints/grpo_qwen3_4b \
  --loss-type dapo \
  --epsilon 0.2 --epsilon-high 0.28 --beta 0.01 \
  --num-generations 8 \
  --max-prompt-length 1280 --max-completion-length 512 \
  --gpu-memory-utilization 0.70 \
  --save-steps 100
```

Pass `--loss-type dr_grpo` to run the Dr-GRPO ablation.

### Step 5: Merge, Export, and Serve

Merge LoRA into FP16 safetensors (add `--quantize-awq` for T4 4-bit GEMM serving):

```bash
python -m training.merge_and_export \
  --base-model Qwen/Qwen3-4B \
  --adapter-dir checkpoints/grpo_qwen3_4b/final_adapter \
  --output-dir exports/simulafork-decoy-qwen3-4b-fp16
```

Serve with SGLang (RadixAttention + xgrammar constrained JSON) or vLLM:

```bash
# SGLang (recommended for multi-turn shared-prefix reuse + xgrammar JSON)
MODEL_DIR=./exports/simulafork-decoy-qwen3-4b-fp16 \
  docker compose -f deploy/serving/docker-compose.sglang.yml up -d

# Or vLLM baseline
MODEL_DIR=./exports/simulafork-decoy-qwen3-4b-fp16 \
  docker compose -f deploy/serving/docker-compose.vllm.yml up -d
```

Benchmark serving latency, prefix reuse, and KV-cache footprint:

```bash
# Offline CI / mock verification (zero GPU required)
.venv/bin/python scripts/bench_serving.py --mock-offline

# Against live SGLang / vLLM server
.venv/bin/python scripts/bench_serving.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model simulafork-decoy-qwen3-4b \
  --concurrency 1,8,32 \
  --out results/serving/sglang_bench.json
```

### Step 6: Evaluate on Held-Out `test.jsonl` (Wilson 95% CIs)

```bash
.venv/bin/python -m training.eval_decoy \
  --test-jsonl data/trajectories_filtered/test.jsonl \
  --policy local_qwen \
  --base-url http://127.0.0.1:8000/v1 \
  --model simulafork-decoy-qwen3-4b \
  --out results/decoy_eval_qwen3_4b.json
```

---

## 4. Wiring the Trained Model Back into SimulaFork

Once your merged Qwen3-4B decoy model is served at `http://127.0.0.1:8000/v1`, point SimulaFork's `DECEIVE` mode directly at it through the existing `simulafork.llm.client` OpenAI-compatible transport:

```bash
export SIMULAFORK_MODE=deceive
export SIMULAFORK_DECOY_KIND=llm
export SIMULAFORK_LLM_PROVIDER=openai-compatible
export SIMULAFORK_LLM_MODEL=simulafork-decoy-qwen3-4b
export LLM_BASE_URL=http://127.0.0.1:8000/v1
```

SimulaFork continues enforcing `LedgerValidator`, `CopyOnWriteWorkspace`, `Outbox`, and fail-closed `TemplateDecoy` / `BLOCK` fallbacks on every turn, even when backed by the fine-tuned Qwen3-4B model.

---

## 5. Optional Stage-2 QLoRA Goal-Disclosure Judge (`training/judge_qlora.py`)

When training an optional local QLoRA trajectory judge for H1 goal-disclosure classification, `training/judge_qlora.py` strictly isolates a stratified held-out calibration split (`trajectory_id` disjointness enforced) so `eval.stats.rogan_gladen_ci` always computes out-of-sample sensitivity, specificity, and bias-corrected prevalence.
