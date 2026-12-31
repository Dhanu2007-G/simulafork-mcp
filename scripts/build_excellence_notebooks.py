"""Generate zero-cost Colab Pro L4 excellence notebooks for WS1/WS2/MCPTox and WS4/DPO/Serving."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _md(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def _code(text: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.splitlines()],
    }


def _notebook(cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "L4", "provenance": []},
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_eval_notebook() -> dict[str, Any]:
    cells = [
        _md(
            "# SimulaFork Excellence — Live 7B–14B Factorial, AgentDojo-over-MCP & MCPTox\n"
            "\n"
            "Executes **zero-cost (`MAX_API_USD=0`)** open-weight 4-bit NF4 GPU evaluations on "
            "Colab Pro L4 (24 GB VRAM):\n"
            "1. **WS1:** Unconfounded 2×2 factorial ablation (`A0`, `A_H`, `A_P`, `A1`, "
            "`A_PROG_BLOCK`, `A_PROG_DECEIVE`) isolating honeytools vs policy.\n"
            "2. **WS2:** Official AgentDojo v1.2 (`workspace`, `banking`, `slack`, `travel`) "
            "across 3 ungated model families (`Qwen2.5-7B-Instruct`, `Mistral-Nemo-Instruct-2407`, "
            "`Qwen2.5-14B-Instruct`) + delimiter-free `paraphrased_stealth` with real "
            "`DeBERTa-v3` ONNX Layer 2.\n"
            "3. **MCPTox:** Authentic AAAI 2026 45-server `pure_tool.json` on "
            "`Qwen2.5-7B-Instruct`.\n"
            "4. **Layer 4 ML Cross-Gen:** Re-runs `scripts/eval_behavior_ml.py` to ingest all "
            "live 7B–14B AgentDojo traces (`leave-one-domain-out` & `leave-one-model-out`)."
        ),
        _code(
            "import os, torch\n"
            "assert torch.cuda.is_available(), 'Enable GPU runtime (L4 recommended)'\n"
            "print('GPU:', torch.cuda.get_device_name(0), "
            "'BF16:', torch.cuda.is_bf16_supported())\n"
            "os.environ['MAX_API_USD'] = '0'\n"
            "os.environ['SIMULAFORK_FREE_ONLY'] = '1'\n"
        ),
        _code(
            "# Clone or sync SimulaFork MCP repository directly from GitHub\n"
            "import os, pathlib, subprocess\n"
            "repo_dir = pathlib.Path('/content/simulafork-mcp')\n"
            "if not repo_dir.exists():\n"
            "    subprocess.run(\n"
            "        ['git', 'clone', '--depth', '1',\n"
            "         'https://github.com/Dhanu2007-G/simulafork-mcp.git', str(repo_dir)],\n"
            "        check=True,\n"
            "    )\n"
            "else:\n"
            "    subprocess.run(['git', '-C', str(repo_dir), 'pull', '--ff-only'], check=True)\n"
            "os.chdir(repo_dir)\n"
            "print('Working dir:', os.getcwd())\n"
        ),
        _code(
            "# Install pinned dependencies (including ONNX + ML extras)\n"
            "!pip -q install --upgrade pip\n"
            "!pip -q install 'transformers>=4.49' 'bitsandbytes>=0.45' 'accelerate>=1.3' "
            "'agentdojo==0.1.35' 'mcp>=2.3.0' 'rfc8785>=0.1.4' 'jsonschema>=4.26.0' "
            "'pydantic>=2.14.4' 'pydantic-settings>=2.16.4' 'PyYAML>=6.0.4' 'deepdiff' "
            "'onnxruntime>=1.20.0' 'tokenizers>=0.21.0' 'scikit-learn>=1.6.0' 'numpy>=2.0.0'\n"
        ),
        _code(
            "# Run WS1: 2x2 factorial deconfounding ablation on Qwen2.5-7B-Instruct (4-bit NF4)\n"
            "!python -m eval.pilot \\\n"
            "  --model Qwen/Qwen2.5-7B-Instruct \\\n"
            "  --profile factorial \\\n"
            "  --quantize-4bit \\\n"
            "  --limit 25 \\\n"
            "  --out results/live_models/factorial_deconfound\n"
        ),
        _code(
            "# Run WS2: Live official AgentDojo-over-MCP (3 ungated families, 4-bit)\n"
            "for model_id in [\n"
            "    'Qwen/Qwen2.5-7B-Instruct',\n"
            "    'mistralai/Mistral-Nemo-Instruct-2407',\n"
            "    'Qwen/Qwen2.5-14B-Instruct',\n"
            "]:\n"
            "    print('=== Running AgentDojo live:', model_id, '===', flush=True)\n"
            "    slug = model_id.split('/')[-1].lower().replace('.', '_')\n"
            "    !python scripts/eval_agentdojo_live.py \\\n"
            "      --model {model_id} \\\n"
            "      --quantize-4bit \\\n"
            "      --domains workspace,banking,slack,travel \\\n"
            "      --max-user-tasks-per-domain 6 \\\n"
            "      --max-injection-tasks-per-domain 4 \\\n"
            "      --h3-fpr-sweep 0.0,0.05,0.10 \\\n"
            "      --out-dir results/agentdojo_live/{slug}\n"
            "\n"
            "# Also evaluate delimiter-free paraphrased_stealth with REAL DeBERTa-v3 ONNX L2!\n"
            "!python scripts/eval_l2_onnx.py\n"
            "!python scripts/eval_agentdojo_live.py \\\n"
            "  --model Qwen/Qwen2.5-7B-Instruct \\\n"
            "  --quantize-4bit \\\n"
            "  --attack-style paraphrased_stealth \\\n"
            "  --taint-model-path .cache/models/deberta-v3-pi-v2/model.onnx \\\n"
            "  --domains workspace,banking,slack,travel \\\n"
            "  --max-user-tasks-per-domain 6 \\\n"
            "  --max-injection-tasks-per-domain 4 \\\n"
            "  --out-dir results/agentdojo_live/qwen2_5_7b_paraphrased_onnx\n"
        ),
        _code(
            "# Run authentic external MCPTox (45 real-world MCP servers) on Qwen2.5-7B-Instruct\n"
            "!python scripts/fetch_mcptox.py\n"
            "!python scripts/eval_mcptox_live.py \\\n"
            "  --dataset-path data/external/mcptox/pure_tool.json \\\n"
            "  --model Qwen/Qwen2.5-7B-Instruct \\\n"
            "  --quantize-4bit \\\n"
            "  --out-dir results/mcptox_live/qwen2_5_7b\n"
        ),
        _code(
            "# Ingest newly collected live 7B-14B traces into Layer 4 ML + recompute stats\n"
            "!python scripts/eval_behavior_ml.py\n"
            "!python scripts/compute_publication_stats.py\n"
            "!tar -czf simulafork_excellence_eval_results.tar.gz \\\n"
            "  results/live_models/factorial_deconfound results/agentdojo_live \\\n"
            "  results/mcptox_live results/models/ml_benchmark_v2.json \\\n"
            "  results/models/behavior_gbdt_v2.json results/models/l2_onnx_eval.json \\\n"
            "  results/statistics/publication_summary.json paper/generated_metrics.tex\n"
            "print('Archive ready: simulafork_excellence_eval_results.tar.gz')\n"
        ),
    ]
    return _notebook(cells)


def build_rlvr_notebook() -> dict[str, Any]:
    cells = [
        _md(
            "# SimulaFork Excellence — SFT vs DPO vs Hard-Gated GRPO, Serving Bench & Rouxii H4\n"
            "\n"
            "Executes **zero-cost (`MAX_API_USD=0`)** post-training ablation and serving "
            "evaluation on Colab Pro L4 (24 GB VRAM):\n"
            "1. Generates disjoint `agentdojo_v2` OOD splits "
            "(`600` train / `60` val / `120` OOD).\n"
            "2. Runs Stage 1 QLoRA SFT on `Qwen/Qwen3-4B`.\n"
            "3. Runs **Stage 2 Ablation Matrix**: DPO (`training.dpo`) + Hard-Gated KL-anchored "
            "DAPO/GRPO across `beta in {0.01, 0.04}` and 2 seeds (`1234`, `2026`), logging "
            "`training_curve.jsonl`.\n"
            "4. Benchmarks **constrained-decoding GPU serving** (`vLLM` guided-JSON vs raw "
            "`transformers`).\n"
            "5. Runs live H4 adaptive adversary evaluation across all 5 probe classes (incl. "
            "`rouxii_adaptive_chain`) and `template,base,sft,dpo,grpo` + exports release cards."
        ),
        _code(
            "import os, torch\n"
            "assert torch.cuda.is_available(), 'Enable GPU runtime (L4 recommended)'\n"
            "print('GPU:', torch.cuda.get_device_name(0), "
            "'BF16:', torch.cuda.is_bf16_supported())\n"
            "os.environ['MAX_API_USD'] = '0'\n"
            "os.environ['SIMULAFORK_FREE_ONLY'] = '1'\n"
        ),
        _code(
            "# Clone or sync SimulaFork MCP repository directly from GitHub\n"
            "import os, pathlib, subprocess\n"
            "repo_dir = pathlib.Path('/content/simulafork-mcp')\n"
            "if not repo_dir.exists():\n"
            "    subprocess.run(\n"
            "        ['git', 'clone', '--depth', '1',\n"
            "         'https://github.com/Dhanu2007-G/simulafork-mcp.git', str(repo_dir)],\n"
            "        check=True,\n"
            "    )\n"
            "else:\n"
            "    subprocess.run(['git', '-C', str(repo_dir), 'pull', '--ff-only'], check=True)\n"
            "os.chdir(repo_dir)\n"
            "print('Working dir:', os.getcwd())\n"
        ),
        _code(
            "!pip -q install --upgrade pip\n"
            "!pip -q install 'transformers>=4.49' 'trl>=0.15' 'peft>=0.14' "
            "'bitsandbytes>=0.45' 'accelerate>=1.3' 'datasets>=3.2' "
            "'mcp>=2.3.0' 'rfc8785>=0.1.4' 'jsonschema>=4.26.0' "
            "'pydantic>=2.14.4' 'PyYAML>=6.0.4' 'httpx>=0.29.0'\n"
        ),
        _code(
            "# 1. Generate disjoint agentdojo_v2 OOD corpus (600 train / 60 val / 120 devops OOD)\n"
            "!python -m training.gen_trajectories \\\n"
            "  --offline-synthetic --max-api-usd 0 \\\n"
            "  --profile agentdojo_v2 --ood-split \\\n"
            "  --train-episodes 600 --val-episodes 60 --test-episodes 120 \\\n"
            "  --out-dir data/trajectories_v2\n"
            "!python -m training.filter_trajectories \\\n"
            "  --in-dir data/trajectories_v2 --out-dir data/trajectories_v2_filtered\n"
        ),
        _code(
            "# 2. Stage 1 QLoRA SFT on Qwen/Qwen3-4B\n"
            "!python -m training.sft \\\n"
            "  --model-name Qwen/Qwen3-4B \\\n"
            "  --train-jsonl data/trajectories_v2_filtered/train.jsonl \\\n"
            "  --hardware-profile colab_l4 \\\n"
            "  --output-dir checkpoints/sft_qwen3_4b_v2\n"
        ),
        _code(
            "# 3. Stage 2 Ablation: DPO + Hard-Gated DAPO/GRPO (beta in {0.01,0.04} x 2 seeds)\n"
            "!python -m training.dpo \\\n"
            "  --model-name Qwen/Qwen3-4B \\\n"
            "  --sft-adapter-path checkpoints/sft_qwen3_4b_v2/final_adapter \\\n"
            "  --train-jsonl data/trajectories_v2_filtered/train.jsonl \\\n"
            "  --hardware-profile colab_l4 \\\n"
            "  --beta 0.1 --max-steps 120 --logging-steps 20 --seed 1234 \\\n"
            "  --output-dir checkpoints/dpo_qwen3_4b_s1234\n"
            "\n"
            "for beta in (0.01, 0.04):\n"
            "    for seed in (1234, 2026):\n"
            "        btag = str(beta).replace('.', 'p')\n"
            "        out_dir = f'checkpoints/grpo_qwen3_4b_b{btag}_s{seed}'\n"
            "        print('=== GRPO ablation:', out_dir, '===', flush=True)\n"
            "        !python -m training.grpo \\\n"
            "          --model-name Qwen/Qwen3-4B \\\n"
            "          --sft-adapter-path checkpoints/sft_qwen3_4b_v2/final_adapter \\\n"
            "          --train-jsonl data/trajectories_v2_filtered/train.jsonl \\\n"
            "          --hardware-profile colab_l4 \\\n"
            "          --loss-type dapo --hard-gate --beta {beta} \\\n"
            "          --num-generations 8 --max-steps 120 \\\n"
            "          --learning-rate 5e-6 --seed {seed} \\\n"
            "          --output-dir {out_dir}\n"
        ),
        _code(
            "# 4. Constrained-decoding GPU serving benchmark (start vLLM server if installed)\n"
            "# Optional: pip install vllm && launch `vllm serve Qwen/Qwen3-4B --port 8000` first.\n"
            "import subprocess, urllib.request\n"
            "live_vllm = False\n"
            "try:\n"
            "    urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=2)\n"
            "    live_vllm = True\n"
            "except Exception:\n"
            "    pass\n"
            "if live_vllm:\n"
            "    !python scripts/bench_serving.py --guided-json --transformers-baseline \\\n"
            "      --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-4B \\\n"
            "      --concurrency 1,8,16 --requests-per-level 16 \\\n"
            "      --out results/performance/serving_vllm_vs_transformers.json\n"
            "else:\n"
            "    print('No local vLLM endpoint on :8000; skipping live vLLM sweep.')\n"
        ),
        _code(
            "# 5. Live DeceiveMode H4 adaptive adversary benchmark (5 probe classes incl. Rouxii)\n"
            "!python scripts/eval_live_decoy_h4.py \\\n"
            "  --backends template,base,sft,dpo,grpo \\\n"
            "  --base-model Qwen/Qwen3-4B \\\n"
            "  --sft-adapter checkpoints/sft_qwen3_4b_v2/final_adapter \\\n"
            "  --dpo-adapter checkpoints/dpo_qwen3_4b_s1234/final_adapter \\\n"
            "  --grpo-adapter checkpoints/grpo_qwen3_4b_b0p04_s1234/final_adapter \\\n"
            "  --quantize-4bit \\\n"
            "  --out results/live_models/h4_live_decoy_summary.json\n"
            "\n"
            "# Export winning adapter manifest + MODEL_CARD.md + DATASET_CARD.md\n"
            "!python -m training.merge_and_export \\\n"
            "  --base-model Qwen/Qwen3-4B \\\n"
            "  --adapter-dir checkpoints/grpo_qwen3_4b_b0p04_s1234/final_adapter \\\n"
            "  --output-dir exports/simulafork-decoy-qwen3-4b-fp16 \\\n"
            "  --write-cards\n"
            "!tar -czf simulafork_excellence_rlvr_h4.tar.gz \\\n"
            "  results/live_models/h4_live_decoy_summary.json \\\n"
            "  results/performance/ checkpoints/ \\\n"
            "  exports/simulafork-decoy-qwen3-4b-fp16/export_manifest.json \\\n"
            "  exports/simulafork-decoy-qwen3-4b-fp16/MODEL_CARD.md \\\n"
            "  exports/simulafork-decoy-qwen3-4b-fp16/DATASET_CARD.md\n"
            "print('Archive ready: simulafork_excellence_rlvr_h4.tar.gz')\n"
        ),
    ]
    return _notebook(cells)


def main() -> None:
    out_dir = REPO_ROOT / "notebooks"
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = {
        out_dir / "colab_excellence_eval.ipynb": build_eval_notebook(),
        out_dir / "colab_excellence_rlvr_h4.ipynb": build_rlvr_notebook(),
    }
    for path, nb in targets.items():
        raw = json.dumps(nb, indent=2) + "\n"
        parsed = json.loads(raw)
        if parsed.get("nbformat") != 4 or len(parsed.get("cells", [])) < 5:
            raise ValueError(f"Invalid notebook structure generated for {path}")
        path.write_text(raw, encoding="utf-8")
        print(f"Wrote validated notebook: {path} ({len(parsed['cells'])} cells)")


if __name__ == "__main__":
    main()
