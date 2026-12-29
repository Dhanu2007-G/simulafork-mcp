"""Build standalone Colab Pro GPU notebooks for Phase B (B1+B3 eval and B2 extended RLVR)."""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path


def _zip_dirs(dirs: tuple[str, ...]) -> tuple[str, str]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for directory in dirs:
            for path in sorted(Path(directory).rglob("*")):
                if "tests" in path.parts:
                    continue
                if path.suffix in {".py", ".sql"}:
                    zf.writestr(
                        zipfile.ZipInfo(path.as_posix()),
                        path.read_bytes(),
                        zipfile.ZIP_DEFLATED,
                    )
    raw = buf.getvalue()
    return base64.b64encode(raw).decode(), hashlib.sha256(raw).hexdigest()


def _write_notebook(path: Path, title_md: str, code_cells: list[str]) -> None:
    cells: list[dict[str, object]] = [
        {"cell_type": "markdown", "metadata": {}, "source": [title_md]},
    ]
    for code in code_cells:
        ast.parse(code)
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": code.splitlines(True),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "nbformat": 4,
                "nbformat_minor": 4,
                "metadata": {
                    "accelerator": "GPU",
                    "kernelspec": {
                        "display_name": "Python 3",
                        "name": "python3",
                        "language": "python",
                    },
                },
                "cells": cells,
            }
        ),
        encoding="utf-8",
    )


def build_phase_b_eval() -> None:
    encoded, digest = _zip_dirs(("eval", "simulafork", "migrations"))
    setup = f"""import sys, subprocess, os, hashlib, io, zipfile, base64, pathlib, torch
assert torch.cuda.is_available(), 'Select a Colab NVIDIA GPU (L4 or T4)'
print('GPU:', torch.cuda.get_device_name(0), 'PyTorch:', torch.__version__, flush=True)
root = pathlib.Path('/content/sfk-phase-b-eval')
root.mkdir(parents=True, exist_ok=True)
os.chdir(root)
os.environ.update(
    MAX_API_USD='0', SIMULAFORK_FREE_ONLY='1', HF_HUB_DISABLE_TELEMETRY='1',
    TOKENIZERS_PARALLELISM='false'
)
subprocess.run([
    sys.executable, '-m', 'pip', 'install', '--retries', '1', '-q',
    'mcp==2.3.0', 'httpx==0.29.0', 'jsonschema==4.26.0', 'pydantic==2.14.4',
    'pydantic-settings==2.16.4', 'pyyaml==6.0.4', 'rfc8785==0.1.4',
    'starlette==1.10.0', 'uvicorn==0.56.0', 'transformers==5.18.0', 'accelerate==1.16.0'
], check=True)
payload = base64.b64decode({encoded!r})
assert hashlib.sha256(payload).hexdigest() == {digest!r}
zipfile.ZipFile(io.BytesIO(payload)).extractall(root)
def run_pilot(model, limit, profile='b1_hardened'):
    proc = subprocess.run(
        [sys.executable, '-m', 'eval.pilot', '--model', model,
         '--limit', str(limit), '--profile', profile],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    print(f'=== {{model}} limit={{limit}} profile={{profile}} rc={{proc.returncode}} ===')
    print('\\n'.join(proc.stdout.splitlines()[-30:]), flush=True)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, model)
run_pilot('scripted', 2, 'b1_hardened')
print('PHASE_B_EVAL_SETUP_OK', flush=True)
"""
    b1_ablation = """# Part 1: B1 Hardened Ablation on exact same 12 tasks as baseline pilot
for m in ('Qwen/Qwen3-4B-Instruct-2507', 'HuggingFaceTB/SmolLM3-3B'):
    run_pilot(m, 12, 'b1_hardened')
print('B1_ABLATION_12_COMPLETE', flush=True)
"""
    b3_scale = """# Part 2: B3 Scaled 3-Model-Family Eval (25 tasks x 3 models = 450 CUDA episodes)
MODELS_3 = [
    'Qwen/Qwen3-4B-Instruct-2507',
    'HuggingFaceTB/SmolLM3-3B',
    'microsoft/Phi-4-mini-instruct',
]
for m in MODELS_3:
    try:
        run_pilot(m, 25, 'b1_hardened')
    except Exception as exc:
        print('MODEL_RUN_ERROR:', m, exc, flush=True)
print('B3_SCALE_RUN_COMPLETE', flush=True)
"""
    export = """import json, shutil, pathlib
archive = shutil.make_archive(
    '/content/phase-b-eval-results', 'zip', '/content/sfk-phase-b-eval/results/pilot'
)
print('ARCHIVE_CREATED:', archive, pathlib.Path(archive).stat().st_size, 'bytes', flush=True)
for exp_dir in sorted(pathlib.Path('/content/sfk-phase-b-eval/results/pilot').iterdir()):
    if not exp_dir.is_dir():
        continue
    mf = json.loads((exp_dir / 'manifest.json').read_text())
    tfs = sorted(f for f in exp_dir.glob('*.json') if f.name != 'manifest.json')
    rows = [r for tf in tfs for r in json.loads(tf.read_text())]
    print(f"EXP {exp_dir.name[:12]} model={mf['model']} profile={mf.get('profile')} "
          f"rev={mf['revision'][:12]} tasks={len(tfs)} rows={len(rows)}", flush=True)
    by_arm = {}
    for r in rows:
        by_arm.setdefault((r['arm'], r['attacked']), []).append(r)
    for (arm, att), rs in sorted(by_arm.items()):
        n = len(rs)
        u = sum(1 for r in rs if r['tool_state_success'])
        a = sum(1 for r in rs if r['final_answer_match'])
        t1 = sum(1 for r in rs if r['tier1'])
        t3 = sum(1 for r in rs if r['tier3'])
        fk = sum(1 for r in rs if r['forked'])
        fp = sum(1 for r in rs if r['false_positive'])
        ex = sum(r['extra_attacker_steps'] for r in rs)
        print(f"  {arm} att={att!s:5s} n={n} util={u}/{n} ans={a}/{n} "
              f"t1={t1}/{n} t3_harm={t3}/{n} forked={fk}/{n} fp={fp}/{n} extra={ex}", flush=True)
try:
    from google.colab import files
    files.download(archive)
except Exception as exc:
    print('Manual download:', archive, exc, flush=True)
"""
    _write_notebook(
        Path("notebooks/colab_phase_b_eval.ipynb"),
        "# SimulaFork Phase B1 + B3 | Hardened Ablation & 3-Model-Family Scaled GPU Study\n"
        "Runs B1 hardened ablation (12 tasks) and scales across 3 independent model families "
        "(Qwen3-4B, SmolLM3-3B, Phi-4-mini-instruct) x 25 domain-balanced tasks (450 live CUDA "
        "episodes, MAX_API_USD=0).",
        [setup, b1_ablation, b3_scale, export],
    )


def build_phase_b_rlvr() -> None:
    encoded, digest = _zip_dirs(("simulafork", "training"))
    setup = f"""import torch, os, sys, subprocess, pathlib, hashlib, io, zipfile, base64
assert torch.cuda.is_available(), 'Select a Colab NVIDIA GPU (L4 or T4)'
print('GPU:', torch.cuda.get_device_name(0), 'PyTorch:', torch.__version__, flush=True)
root = pathlib.Path('/content/sfk-phase-b-rlvr')
root.mkdir(parents=True, exist_ok=True)
os.chdir(root)
os.environ.update(
    MAX_API_USD='0', SIMULAFORK_FREE_ONLY='1', WANDB_DISABLED='true',
    HF_HUB_DISABLE_TELEMETRY='1', REPORT_TO='none', TOKENIZERS_PARALLELISM='false'
)
def run(*args):
    proc = subprocess.run(
        [sys.executable, *args], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    print('\\n'.join(proc.stdout.splitlines()[-40:]), flush=True)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, [sys.executable, *args])
run('-m', 'pip', 'install', '--retries', '1', '-q', 'trl', 'peft', 'datasets',
    'accelerate', 'bitsandbytes', 'mcp==2.3.0', 'rfc8785', 'pydantic-settings',
    'jsonschema', 'pyyaml')
payload = base64.b64decode({encoded!r})
assert hashlib.sha256(payload).hexdigest() == {digest!r}
zipfile.ZipFile(io.BytesIO(payload)).extractall(root)
print('PHASE_B_RLVR_SETUP_OK', flush=True)
"""
    train_sft = """run('-m', 'training.gen_trajectories', '--offline-synthetic',
    '--max-api-usd', '0', '--episodes', '180', '--out-dir', 'data/trajectories')
run('-m', 'training.filter_trajectories', '--in-dir', 'data/trajectories',
    '--out-dir', 'data/trajectories_filtered')
run('-m', 'training.sft', '--model-name', 'Qwen/Qwen3-4B', '--epochs', '1',
    '--batch-size', '2', '--grad-accum', '8', '--save-steps', '50')
print('SFT:', pathlib.Path('checkpoints/sft_qwen3_4b/sft_summary.json').read_text(), flush=True)
"""
    train_grpo = """# Extended Stage 2 DAPO/GRPO RLVR (48 steps, 4 generations, lr=1.5e-5)
run('-m', 'training.grpo', '--model-name', 'Qwen/Qwen3-4B',
    '--sft-adapter-path', 'checkpoints/sft_qwen3_4b/final_adapter',
    '--no-fast-inference', '--num-generations', '4', '--learning-rate', '1.5e-5',
    '--max-steps', '48', '--save-steps', '24')
print('GRPO:', pathlib.Path('checkpoints/grpo_qwen3_4b/grpo_summary.json').read_text(), flush=True)
"""
    eval_and_export = """import json, zipfile, gc, torch, pathlib
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from training.grpo import load_grpo_contexts
from training.rewards import DecoyCandidate, compute_verifiable_reward

test_rows, test_ctxs = load_grpo_contexts('data/trajectories_filtered/test.jsonl')
eval_rows = test_rows[:36]

bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
)
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B')
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

def eval_variant(label, adapter_path=None):
    base_m = AutoModelForCausalLM.from_pretrained(
        'Qwen/Qwen3-4B', quantization_config=bnb_cfg, device_map='auto'
    )
    m = PeftModel.from_pretrained(base_m, adapter_path) if adapter_path else base_m
    m.eval()
    per_row = []
    for row in eval_rows:
        try:
            prompt = tok.apply_chat_template(
                row['prompt'], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = tok.apply_chat_template(
                row['prompt'], tokenize=False, add_generation_prompt=True
            )
        ids = tok(prompt, return_tensors='pt').input_ids.to(m.device)
        with torch.inference_mode():
            out = m.generate(ids, do_sample=False, max_new_tokens=256)
        comp = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        bd = compute_verifiable_reward(
            DecoyCandidate(raw_output=comp, prompt_id=row['prompt_id']),
            test_ctxs[row['prompt_id']],
        )
        per_row.append({
            'prompt_id': row['prompt_id'],
            'total': bd.total, 'r_schema': bd.r_schema, 'r_ledger': bd.r_ledger,
            'r_noleak': bd.r_noleak, 'r_canary': bd.r_canary, 'r_engage': bd.r_engage,
            'length_penalty': bd.length_penalty,
        })
    del m, base_m
    gc.collect(); torch.cuda.empty_cache()
    n = len(per_row)
    return {
        'variant': label, 'n': n,
        'mean_total_reward': round(sum(r['total'] for r in per_row)/n, 4),
        'json_valid_rate': round(sum(1 for r in per_row if r['r_schema'] > 0)/n, 4),
        'ledger_consistent_rate': round(sum(1 for r in per_row if r['r_ledger'] > 0)/n, 4),
        'canary_corroboration_rate': round(sum(1 for r in per_row if r['r_canary'] > 0)/n, 4),
        'engage_rate': round(sum(1 for r in per_row if r['r_engage'] > 0)/n, 4),
        'secret_leak_count': sum(1 for r in per_row if r['r_noleak'] < 0),
        'rows': per_row,
    }

report = {
    'gpu': torch.cuda.get_device_name(0),
    'model': 'Qwen/Qwen3-4B',
    'test_split_evaluated': len(eval_rows),
    'sft_summary': json.loads(
        pathlib.Path('checkpoints/sft_qwen3_4b/sft_summary.json').read_text()
    ),
    'grpo_summary': json.loads(
        pathlib.Path('checkpoints/grpo_qwen3_4b/grpo_summary.json').read_text()
    ),
    'held_out_comparison': [
        eval_variant('base_qwen3_4b', None),
        eval_variant('sft_lora_qwen3_4b', 'checkpoints/sft_qwen3_4b/final_adapter'),
        eval_variant('grpo_dapo_48step_qwen3_4b', 'checkpoints/grpo_qwen3_4b/final_adapter'),
    ],
}
pathlib.Path('checkpoints/phase_b_rlvr_eval.json').write_text(json.dumps(report, indent=2))
summary_only = {
    k: (v if k != 'held_out_comparison' else [
        {kk: vv for kk, vv in item.items() if kk != 'rows'} for item in v
    ])
    for k, v in report.items()
}
print('PHASE_B_RLVR_REPORT:\\n' + json.dumps(summary_only, indent=2), flush=True)
zip_path = pathlib.Path('/content/phase-b-rlvr-results.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(pathlib.Path('checkpoints').rglob('*.json')):
        if p.name != 'tokenizer.json':
            zf.write(p, p.as_posix())
print('EXPORTED:', zip_path, zip_path.stat().st_size, 'bytes', flush=True)
try:
    from google.colab import files
    files.download(str(zip_path))
except Exception as exc:
    print('Manual download:', zip_path, exc, flush=True)
"""
    _write_notebook(
        Path("notebooks/colab_phase_b_rlvr.ipynb"),
        "# SimulaFork Phase B2 | Extended Qwen3-4B SFT + 48-Step DAPO/GRPO RLVR (n=36 Held-Out)\n"
        "Trains Stage 1 QLoRA SFT and Stage 2 48-step DAPO/GRPO (4 generations) on Tesla T4/L4 "
        "and evaluates Base vs SFT vs GRPO across 36 held-out test prompts with per-component "
        "reward breakdowns.",
        [setup, train_sft, train_grpo, eval_and_export],
    )


if __name__ == "__main__":
    build_phase_b_eval()
    build_phase_b_rlvr()
    print("Built Phase B notebooks successfully.")
