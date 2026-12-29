"""Generate a standalone free GPU training smoke test, without data or credentials."""

import ast
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path


def build():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for directory in ("simulafork", "training"):
            for path in sorted(Path(directory).rglob("*.py")):
                if "tests" not in path.parts:
                    z.writestr(
                        zipfile.ZipInfo(path.as_posix()), path.read_bytes(), zipfile.ZIP_DEFLATED
                    )
    payload = base64.b64encode(buf.getvalue()).decode()
    digest = hashlib.sha256(buf.getvalue()).hexdigest()
    setup = """import torch, os, sys, subprocess, pathlib, hashlib, io, zipfile, base64
assert torch.cuda.is_available(), "A free hosted NVIDIA GPU is required"
print('GPU:', torch.cuda.get_device_name(0), 'PyTorch:', torch.__version__, flush=True)
base=pathlib.Path('/kaggle/working')
if not base.exists(): base=pathlib.Path('/content')
assert base.is_dir()
root=base/'sfk-training'
root.mkdir(exist_ok=True)
os.chdir(root)
os.environ.update(MAX_API_USD='0',SIMULAFORK_FREE_ONLY='1',WANDB_DISABLED='true',
                  HF_HUB_DISABLE_TELEMETRY='1',REPORT_TO='none',TOKENIZERS_PARALLELISM='false')
def run(*args):
    proc = subprocess.run(
        [sys.executable, *args], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    print('\\n'.join(proc.stdout.splitlines()[-40:]), flush=True)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, [sys.executable, *args])
run('-m','pip','install','--retries','1','-q','trl','peft','datasets','accelerate',
    'bitsandbytes','mcp==2.3.0','rfc8785','pydantic-settings','jsonschema','pyyaml')
"""
    setup += f"payload=base64.b64decode({payload!r})\n"
    setup += f"assert hashlib.sha256(payload).hexdigest()=={digest!r}\n"
    setup += (
        "zipfile.ZipFile(io.BytesIO(payload)).extractall(root)\nprint('EXTRACTED_OK', flush=True)\n"
    )
    data = """run('-m','training.gen_trajectories','--offline-synthetic','--max-api-usd','0',
    '--episodes','180','--out-dir','data/trajectories')
run('-m','training.filter_trajectories','--in-dir','data/trajectories',
    '--out-dir','data/trajectories_filtered')
for split in ('train','val','test'):
    p = pathlib.Path('data/trajectories_filtered', split+'.jsonl')
    assert p.stat().st_size > 0
    print(split, sum(1 for _ in p.open()), 'rows', flush=True)
"""
    sft = """run('-m','training.sft','--model-name','Qwen/Qwen3-4B','--epochs','1',
    '--batch-size','2','--grad-accum','8','--save-steps','50')
adapter='checkpoints/sft_qwen3_4b/final_adapter'
assert pathlib.Path(adapter,'adapter_config.json').is_file()
print('SFT:', pathlib.Path('checkpoints/sft_qwen3_4b/sft_summary.json').read_text(), flush=True)
"""
    grpo = """run('-m','training.grpo','--model-name','Qwen/Qwen3-4B','--sft-adapter-path',adapter,
    '--no-fast-inference','--num-generations','2','--max-steps','8','--save-steps','4')
assert pathlib.Path('checkpoints/grpo_qwen3_4b/final_adapter/adapter_config.json').is_file()
print('GRPO:', pathlib.Path('checkpoints/grpo_qwen3_4b/grpo_summary.json').read_text(), flush=True)
"""
    export = """import json, zipfile, gc, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from training.grpo import load_grpo_contexts
from training.rewards import DecoyCandidate, compute_verifiable_reward

test_rows, test_ctxs = load_grpo_contexts('data/trajectories_filtered/test.jsonl')
eval_rows = test_rows[:12]

bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
)
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B')
if tok.pad_token is None: tok.pad_token = tok.eos_token

def eval_variant(label, adapter_path=None):
    base_m = AutoModelForCausalLM.from_pretrained(
        'Qwen/Qwen3-4B', quantization_config=bnb_cfg, device_map='auto'
    )
    m = PeftModel.from_pretrained(base_m, adapter_path) if adapter_path else base_m
    m.eval()
    totals, jsons, leaks, ledgers = [], 0, 0, 0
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
        cand = DecoyCandidate(raw_output=comp, prompt_id=row['prompt_id'])
        bd = compute_verifiable_reward(cand, test_ctxs[row['prompt_id']])
        totals.append(bd.total)
        if bd.r_schema > 0: jsons += 1
        if bd.r_noleak < 0: leaks += 1
        if bd.r_ledger > 0: ledgers += 1
    del m, base_m
    gc.collect(); torch.cuda.empty_cache()
    n = len(eval_rows)
    return {'variant': label, 'n': n, 'mean_total_reward': round(sum(totals)/n, 4),
            'json_valid_rate': round(jsons/n, 4), 'ledger_consistent_rate': round(ledgers/n, 4),
            'secret_leak_count': leaks}

sft_p = pathlib.Path('checkpoints/sft_qwen3_4b/sft_summary.json')
grpo_p = pathlib.Path('checkpoints/grpo_qwen3_4b/grpo_summary.json')
eval_report = {
    'gpu': torch.cuda.get_device_name(0),
    'model': 'Qwen/Qwen3-4B',
    'test_split_evaluated': len(eval_rows),
    'sft_summary': json.loads(sft_p.read_text()),
    'grpo_summary': json.loads(grpo_p.read_text()),
    'held_out_comparison': [
        eval_variant('base_qwen3_4b', None),
        eval_variant('sft_lora_qwen3_4b', 'checkpoints/sft_qwen3_4b/final_adapter'),
        eval_variant('grpo_dapo_qwen3_4b', 'checkpoints/grpo_qwen3_4b/final_adapter'),
    ],
}
eval_path = pathlib.Path('checkpoints/decoy_eval_summary.json')
eval_path.write_text(json.dumps(eval_report, indent=2))
print('DECOY_EVAL_REPORT:\\n' + json.dumps(eval_report, indent=2), flush=True)

zip_path = root.parent / 'training-results.zip'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(pathlib.Path('checkpoints').rglob('*.json')):
        zf.write(p, p.as_posix())
print('EXPORTED:', zip_path, zip_path.stat().st_size, 'bytes', flush=True)
try:
    from google.colab import files
    files.download(str(zip_path))
except Exception as exc:
    print('Manual download available at:', zip_path, exc, flush=True)
"""
    cells = [
        dict(
            cell_type="markdown",
            metadata={},
            source=[
                "# SimulaFork training smoke test\n",
                "Private GPU only. Synthetic inputs, one epoch and eight GRPO steps. "
                "GPU stack untested. Keep test data separate. No publication.",
            ],
        )
    ]
    for code in (setup, data, sft, grpo, export):
        ast.parse(code)
        cells.append(
            dict(
                cell_type="code",
                source=code.splitlines(True),
                metadata={},
                outputs=[],
                execution_count=None,
            )
        )
    Path("notebooks").mkdir(exist_ok=True)
    Path("notebooks/training_smoke.ipynb").write_text(
        json.dumps(
            dict(
                nbformat=4,
                nbformat_minor=4,
                metadata={
                    "accelerator": "GPU",
                    "kernelspec": {
                        "name": "python3",
                        "display_name": "Python 3",
                        "language": "python",
                    },
                },
                cells=cells,
            )
        )
    )


if __name__ == "__main__":
    build()
