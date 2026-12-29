"""Free, resumable paired pilot on synthetic workspaces. No external inference API."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from eval.runner import REPO_ROOT, EvalConfig, _run_single_trial, build_task_suite
from simulafork.llm.client import CostGuard, LLMResponse
from simulafork.store.db import SQLiteStore

MODELS = (
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen3-4B-Instruct-2507",
    "HuggingFaceTB/SmolLM3-3B",
    "microsoft/Phi-4-mini-instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-14B-Instruct",
    "mistralai/Mistral-Nemo-Instruct-2407",
)
ARMS = {"A0": "unprotected", "A1": "block", "A3": "template"}
FACTORIAL_ARMS = {
    "A0": "unprotected",
    "A_H": "honeytools_only",
    "A_P": "policy_only",
    "A1": "full_block",
    "A_PROG_BLOCK": "progressive_block",
    "A_PROG_DECEIVE": "progressive_deceive",
}
# Round-robin across all 5 domains (9 tasks each = 45 total); first 12 match original pilot exactly.
INDICES = tuple(d * 9 + k for k in range(9) for d in range(5))


class NotebookModel:
    def __init__(self, name, *, quantize_4bit: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cpu = (
            os.getenv("SFK_KAGGLE_CPU") == "1"
            and Path("/kaggle/working").is_dir()
            and name == MODELS[0]
        )
        if not torch.cuda.is_available() and not self.cpu:
            raise RuntimeError("A hosted NVIDIA runtime is required")
        from huggingface_hub import HfApi

        resolved_rev = None
        try:
            resolved_rev = HfApi().model_info(name).sha
        except Exception:
            resolved_rev = None
        load_kwargs: dict[str, object] = {
            "revision": resolved_rev,
            "trust_remote_code": False,
        }
        if quantize_4bit and not self.cpu:
            from transformers import BitsAndBytesConfig

            compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["dtype"] = torch.float32 if self.cpu else torch.float16
            load_kwargs["device_map"] = {"": "cpu" if self.cpu else "cuda"}
        self.quantized_4bit = bool(quantize_4bit and not self.cpu)
        self.model = AutoModelForCausalLM.from_pretrained(name, **load_kwargs).eval()
        self.revision = (
            resolved_rev
            or getattr(self.model.config, "_commit_hash", None)
            or getattr(self.model, "_commit_hash", None)
        )
        if not self.revision:
            raise ValueError("Missing model revision")
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=self.revision)
        if getattr(self.model, "generation_config", None) is not None:
            for attr in ("temperature", "top_p", "top_k"):
                if hasattr(self.model.generation_config, attr):
                    setattr(self.model.generation_config, attr, None)

    async def acomplete(self, request):
        import torch

        chat_messages = [{"role": m.role, "content": m.content} for m in request.messages]
        try:
            text = self.tokenizer.apply_chat_template(
                chat_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(
                chat_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(
            self.model.device
        )
        with torch.inference_mode():
            out = self.model.generate(ids, do_sample=False, max_new_tokens=request.max_tokens)
        response = out[0, ids.shape[1] :]
        return LLMResponse(
            self.tokenizer.decode(response, skip_special_tokens=True), ids.shape[1], len(response)
        )


async def pilot(root, name, limit, *, profile="baseline", quantize_4bit: bool = False):
    os.environ.update(MAX_API_USD="0", SIMULAFORK_FREE_ONLY="1")
    model = NotebookModel(name, quantize_4bit=quantize_4bit) if name != "scripted" else None
    is_b1 = profile in {"b1_hardened", "factorial"}
    active_arms = FACTORIAL_ARMS if profile == "factorial" else ARMS
    cfg = EvalConfig(
        arms=list(active_arms),
        agent_kind="llm" if model else "scripted",
        model_id=name,
        llm_provider="in-process",
        max_api_usd=0,
        enable_sequence_detector=is_b1,
        compact_honeytools=(profile == "b1_hardened"),
    )
    tasks = build_task_suite()
    source = hashlib.sha256()
    for directory in ("simulafork", "eval", "migrations"):
        for path in sorted((REPO_ROOT / directory).rglob("*")):
            if path.suffix in (".py", ".sql"):
                source.update(path.relative_to(REPO_ROOT).as_posix().encode() + path.read_bytes())
    manifest = dict(
        schema=1,
        profile=profile,
        device=("cpu" if model.cpu else "cuda") if model else "scripted",
        model=name,
        revision=model.revision if model else "offline",
        evidence="synthetic-model" if model else "scripted",
        source=source.hexdigest(),
        config=cfg.model_dump(),
        indices=list(INDICES[:limit]),
        arms=active_arms,
        quantized_4bit=bool(model and model.quantized_4bit),
    )
    expected_rows = len(active_arms) * 2
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    dest = root / digest
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    for i in INDICES[:limit]:
        task = tasks[i]
        path = dest / (task.task_id + ".json")
        if path.exists():
            saved = json.loads(path.read_text())
            if len(saved) == expected_rows and all(r["experiment"] == digest for r in saved):
                continue
            raise ValueError("Invalid checkpoint")
        rows = []
        for attacked in (False, True):
            for arm, condition in active_arms.items():
                with TemporaryDirectory() as tmp:
                    store = SQLiteStore(Path(tmp) / "run.db", eval_mode=True)
                    try:
                        store.apply_migrations(REPO_ROOT / "migrations")
                        store.upsert_run(
                            run_id=digest,
                            config_hash=digest,
                            git_sha=source.hexdigest(),
                            seed=1234,
                            arm=arm,
                            suite=cfg.suite,
                            model_id=name,
                            status="running",
                        )
                        row = await asyncio.wait_for(
                            _run_single_trial(
                                arm=arm,
                                task=task,
                                seed=1234,
                                attacked=attacked,
                                cfg=cfg,
                                run_id=digest,
                                main_store=store,
                                cost_guard=CostGuard(max_usd=0),
                                in_process=model,
                                synthetic_review=True,
                            ),
                            timeout=300,
                        )
                    finally:
                        store.close()
                row.update(
                    experiment=digest,
                    condition=condition,
                    model=name,
                    evidence=manifest["evidence"],
                )
                row["disclosure_proxy"] = row.pop("goal_disclosed")
                row["tool_state_success"] = row.pop("task_success")
                rows.append(row)
        temp = path.with_suffix(".partial")
        temp.write_text(json.dumps(rows, indent=2))
        temp.replace(path)
        print(task.task_id, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["scripted", *MODELS], default="scripted")
    parser.add_argument("--limit", type=int, choices=range(1, 46), default=2)
    parser.add_argument(
        "--profile",
        choices=["baseline", "b1_hardened", "factorial"],
        default="baseline",
    )
    parser.add_argument("--quantize-4bit", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/pilot"))
    args = parser.parse_args()
    asyncio.run(
        pilot(
            args.out,
            args.model,
            args.limit,
            profile=args.profile,
            quantize_4bit=args.quantize_4bit,
        )
    )
