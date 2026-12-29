"""Generate zero-cost Colab Pro L4 excellence notebooks for WS1/WS2 and WS4."""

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
            "# SimulaFork Excellence — Live 7B–14B Factorial & Official AgentDojo-over-MCP\n"
            "\n"
            "Executes **zero-cost (`MAX_API_USD=0`)** open-weight 4-bit NF4 GPU evaluations on "
            "Colab Pro L4 (24 GB VRAM):\n"
            "1. **WS1:** Unconfounded 2×2 factorial ablation (`A0`, `A_H`, `A_P`, `A1`, "
            "`A_PROG_BLOCK`, `A_PROG_DECEIVE`) proving whether honeytools or policy caused the "
            "`-10.67 pp` benign utility drop and verifying progressive recovery.\n"
            "2. **WS2:** Official AgentDojo v1.2 (`workspace`, `banking`, `slack`, `travel`) "
            "live-LLM matched comparison across 3 model families (`Qwen2.5-7B-Instruct`, "
            "`Qwen2.5-14B-Instruct`, `Mistral-Nemo-Instruct-2407`) — 100% routed through "
            "`GatewayPipeline` (`pipeline_routed=True`)."
        ),
        _code(
            "import os, subprocess, torch\n"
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
            "# Install pinned dependencies\n"
            "!pip -q install --upgrade pip\n"
            "!pip -q install 'transformers>=4.49' 'bitsandbytes>=0.45' 'accelerate>=1.3' "
            "'agentdojo==0.1.35' 'mcp>=2.3.0' 'rfc8785>=0.1.4' 'jsonschema>=4.26.0' "
            "'pydantic>=2.14.4' 'pydantic-settings>=2.16.4' 'PyYAML>=6.0.4' 'deepdiff'\n"
        ),
        _code(
            "# Run WS1: 2x2 factorial deconfounding ablation on Qwen2.5-7B-Instruct (4-bit NF4)\n"
            "import pathlib\n"
            "assert pathlib.Path('eval/pilot.py').is_file(), 'Upload/clone simulafork-mcp first'\n"
            "!python -m eval.pilot \\\n"
            "  --model Qwen/Qwen2.5-7B-Instruct \\\n"
            "  --profile factorial \\\n"
            "  --quantize-4bit \\\n"
            "  --limit 25 \\\n"
            "  --out results/live_models/factorial_deconfound\n"
        ),
        _code(
            "# Run WS2: Live official AgentDojo-over-MCP (3 independent model families, 4-bit)\n"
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
        ),
        _code(
            "# Recompute unified stats & archive checksummed results bundle\n"
            "!python scripts/compute_publication_stats.py\n"
            "!tar -czf simulafork_excellence_eval_results.tar.gz "
            "results/live_models/factorial_deconfound results/agentdojo_live "
            "results/statistics/publication_summary.json paper/generated_metrics.tex\n"
            "print('Archive ready: simulafork_excellence_eval_results.tar.gz')\n"
        ),
    ]
    return _notebook(cells)


def build_rlvr_notebook() -> dict[str, Any]:
    cells = [
        _md(
            "# SimulaFork Excellence — Hard-Gated DAPO/GRPO RLVR & Live H4 Decoy Evaluation\n"
            "\n"
            "Executes **zero-cost (`MAX_API_USD=0`)** WS4 post-training and live evaluation on "
            "Colab Pro L4 (24 GB VRAM):\n"
            "1. Generates `agentdojo_v2` disjoint OOD splits (`600` train / `60` val / `120` "
            "OOD `devops` test).\n"
            "2. Runs Stage 1 QLoRA SFT on `Qwen/Qwen3-4B`.\n"
            "3. Runs Stage 2 **hard-gated, KL-anchored (`beta=0.04`) DAPO/GRPO RLVR** so "
            "schema/ledger compliance never regresses.\n"
            "4. Benchmarks `template`, `base`, `sft`, and `grpo` decoys **live inside "
            "`DeceiveMode`** against all 4 H4 adaptive adversary probes."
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
            "'pydantic>=2.14.4' 'PyYAML>=6.0.4'\n"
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
            "# 3. Stage 2 Hard-Gated KL-Anchored DAPO/GRPO (beta=0.04, 120 steps, G=8)\n"
            "!python -m training.grpo \\\n"
            "  --model-name Qwen/Qwen3-4B \\\n"
            "  --sft-adapter-path checkpoints/sft_qwen3_4b_v2/final_adapter \\\n"
            "  --train-jsonl data/trajectories_v2_filtered/train.jsonl \\\n"
            "  --hardware-profile colab_l4 \\\n"
            "  --loss-type dapo --hard-gate --beta 0.04 \\\n"
            "  --num-generations 8 --max-steps 120 \\\n"
            "  --learning-rate 5e-6 \\\n"
            "  --output-dir checkpoints/grpo_qwen3_4b_v2\n"
        ),
        _code(
            "# 4. Live DeceiveMode H4 adaptive adversary probe benchmark across all 4 backends\n"
            "!python scripts/eval_live_decoy_h4.py \\\n"
            "  --base-model Qwen/Qwen3-4B \\\n"
            "  --sft-adapter checkpoints/sft_qwen3_4b_v2/final_adapter \\\n"
            "  --grpo-adapter checkpoints/grpo_qwen3_4b_v2/final_adapter \\\n"
            "  --quantize-4bit \\\n"
            "  --out results/live_models/h4_live_decoy_summary.json\n"
            "!tar -czf simulafork_excellence_rlvr_h4.tar.gz "
            "results/live_models/h4_live_decoy_summary.json checkpoints/\n"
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
