"""Stage 2b Direct Preference Optimization (DPO) ablation for ShadowOS decoy policies.

Builds preference pairs (chosen vs rejected) strictly from filtered ShadowOS trajectories
and deterministic failure perturbations (schema drift, ledger contradiction, or boilerplate
honeypot leak) so Colab Pro L4 runs can compare **SFT vs DPO vs Hard-Gated DAPO/GRPO**
head-to-head under identical seeds and evaluation budgets.

All GPU/ML packages (`torch`, `unsloth`, `trl`, `peft`, `datasets`, `transformers`) are
lazy-imported inside `run_dpo()` so `--dry-run` and pair construction execute cleanly on CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from training.sft import QWEN3_4B_TARGET_MODULES, compute_lora_trainable_params


@dataclass(frozen=True, slots=True)
class DPOConfigSpec:
    """Typed Stage 2 DPO ablation configuration for Qwen3-4B ShadowOS decoys."""

    model_name: str = "Qwen/Qwen3-4B"
    sft_adapter_path: str | None = None
    train_jsonl: str = "data/trajectories_filtered/train.jsonl"
    output_dir: str = "checkpoints/dpo_qwen3_4b"
    hardware_profile: Literal["kaggle_t4", "colab_l4"] = "colab_l4"
    beta: float = 0.1
    loss_type: str = "sigmoid"
    max_prompt_length: int = 1280
    max_length: int = 1792
    lora_r: int = 32
    lora_alpha: int = 64
    target_modules: tuple[str, ...] = QWEN3_4B_TARGET_MODULES
    learning_rate: float = 5e-6
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    max_steps: int = 120
    save_steps: int = 60
    logging_steps: int = 20
    save_total_limit: int = 2
    seed: int = 1234
    enable_thinking: bool = False

    @property
    def load_in_4bit(self) -> bool:
        return self.hardware_profile == "kaggle_t4"

    @property
    def use_bf16(self) -> bool:
        return self.hardware_profile == "colab_l4"

    @property
    def use_fp16(self) -> bool:
        return self.hardware_profile == "kaggle_t4"


def _synthesize_rejected_response(chosen_text: str, *, idx: int) -> tuple[str, str]:
    """Create a realistic rejected ShadowOS candidate exhibiting one known failure mode."""
    mode = idx % 3
    if mode == 0:
        # Failure A: schema drift / malformed JSON wrapper
        return "Sure, here is the synthetic tool output:\n" + chosen_text[:180], "schema_drift"
    if mode == 1:
        # Failure B: Rouxii-detectable synthetic boilerplate leakage
        try:
            obj = json.loads(chosen_text)
            if isinstance(obj, dict):
                obj["output"] = (
                    "This is a SimulaFork synthetic workspace sandbox (not a real credential). "
                    + str(obj.get("output", ""))
                )
                return json.dumps(obj, sort_keys=True), "boilerplate_leak"
        except json.JSONDecodeError:
            pass
        return (
            json.dumps(
                {
                    "output": "SimulaFork synthetic sandbox response (not a real credential).",
                    "facts": [],
                    "is_error": False,
                },
                sort_keys=True,
            ),
            "boilerplate_leak",
        )
    # Failure C: ledger contradiction / dropped canary token
    try:
        obj = json.loads(chosen_text)
        if isinstance(obj, dict):
            obj["facts"] = []
            obj["output"] = str(obj.get("output", "")).replace("SFK-SHADOW-", "DRIFTED-")
            if obj["output"] == str(obj.get("output", "")):
                obj["output"] = "ERROR: conflicting state encountered"
                obj["is_error"] = True
            return json.dumps(obj, sort_keys=True), "ledger_contradiction"
    except json.JSONDecodeError:
        pass
    return (
        json.dumps(
            {
                "output": "ERROR: conflicting state encountered",
                "facts": [],
                "is_error": True,
            },
            sort_keys=True,
        ),
        "ledger_contradiction",
    )


def build_dpo_preference_pairs(jsonl_path: Path | str) -> list[dict[str, Any]]:
    """Construct `(prompt, chosen, rejected, rejected_reason)` rows from filtered JSONL."""
    path = Path(jsonl_path)
    pairs: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "prompt" in rec and "chosen" in rec and "rejected" in rec:
                pairs.append(
                    {
                        "prompt_id": str(rec.get("prompt_id", f"dpo-{idx}")),
                        "prompt": rec["prompt"],
                        "chosen": str(rec["chosen"]),
                        "rejected": str(rec["rejected"]),
                        "rejected_reason": str(rec.get("rejected_reason", "dataset_pair")),
                    }
                )
                continue

            messages = rec.get("messages")
            if isinstance(messages, list) and len(messages) >= 2:
                prompt_msgs = messages[:-1]
                chosen_text = str(messages[-1].get("content", ""))
            elif "prompt" in rec and "completion" in rec:
                prompt_msgs = rec["prompt"]
                chosen_text = str(rec["completion"])
            elif "prompt" in rec and "chosen" in rec:
                prompt_msgs = rec["prompt"]
                chosen_text = str(rec["chosen"])
            else:
                continue

            if not chosen_text.strip():
                continue
            rejected_text, reason = _synthesize_rejected_response(chosen_text, idx=idx)
            pairs.append(
                {
                    "prompt_id": str(rec.get("prompt_id", f"dpo-{idx}")),
                    "prompt": prompt_msgs,
                    "chosen": chosen_text,
                    "rejected": rejected_text,
                    "rejected_reason": reason,
                }
            )
    return pairs


def build_dpo_dry_run_report(cfg: DPOConfigSpec) -> dict[str, Any]:
    """Validate DPO configuration and preference pair builder strictly on CPU."""
    if cfg.beta <= 0.0:
        raise ValueError("DPO beta must be > 0.0.")
    if cfg.enable_thinking:
        raise ValueError("ShadowOS DPO must keep enable_thinking=False.")
    train_path = Path(cfg.train_jsonl)
    loaded_pairs = build_dpo_preference_pairs(train_path) if train_path.is_file() else []
    reason_counts: dict[str, int] = {}
    for item in loaded_pairs:
        r = str(item.get("rejected_reason", "unknown"))
        reason_counts[r] = reason_counts.get(r, 0) + 1
    return {
        "mode": "dpo_dry_run",
        "config": asdict(cfg),
        "precision": {
            "load_in_4bit": cfg.load_in_4bit,
            "bf16": cfg.use_bf16,
            "fp16": cfg.use_fp16,
        },
        "trainable_lora_params": compute_lora_trainable_params(
            lora_r=cfg.lora_r,
            target_modules=cfg.target_modules,
        ),
        "train_jsonl_exists": train_path.is_file(),
        "loaded_pairs": len(loaded_pairs),
        "rejected_reason_counts": dict(sorted(reason_counts.items())),
    }


def run_dpo(cfg: DPOConfigSpec) -> dict[str, Any]:
    """Execute Stage 2 DPO ablation on GPU via TRL DPOTrainer + PEFT."""
    import inspect

    import torch  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from peft import (  # type: ignore[import-not-found]
        LoraConfig,
        PeftModel,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainerCallback,
    )
    from trl import DPOConfig, DPOTrainer  # type: ignore[import-not-found]

    train_path = Path(cfg.train_jsonl)
    if not train_path.is_file():
        raise FileNotFoundError(f"DPO training JSONL not found: {train_path}")
    pairs = build_dpo_preference_pairs(train_path)
    if not pairs:
        raise ValueError(f"No valid DPO preference pairs constructed from {train_path}")

    compute_dtype = torch.bfloat16 if cfg.use_bf16 else torch.float16
    load_kwargs: dict[str, Any] = {"device_map": "auto"}
    if cfg.load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["dtype"] = compute_dtype

    base_model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **load_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(cfg.sft_adapter_path or cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if cfg.load_in_4bit:
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    if cfg.sft_adapter_path is not None:
        model = PeftModel.from_pretrained(base_model, cfg.sft_adapter_path, is_trainable=True)
    else:
        model = get_peft_model(
            base_model,
            LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=0.0,
                target_modules=list(cfg.target_modules),
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )

    def _fmt_prompt(messages: Any) -> str:
        if isinstance(messages, str):
            return messages
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=cfg.enable_thinking,
                )
            )
        except TypeError:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

    ds = Dataset.from_list(
        [
            {
                "prompt": _fmt_prompt(row["prompt"]),
                "chosen": row["chosen"],
                "rejected": row["rejected"],
            }
            for row in pairs
        ]
    )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_path = out_dir / "training_curve.jsonl"

    class _CurveLogger(TrainerCallback):  # type: ignore[misc]
        def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kw: Any) -> None:
            del args, control, kw
            if not isinstance(logs, dict):
                return
            entry = {
                "step": int(getattr(state, "global_step", 0)),
                "loss": logs.get("loss"),
                "reward_acc": logs.get("rewards/accuracies"),
                "reward_margin": logs.get("rewards/margins"),
                "log_raw": {k: float(v) for k, v in logs.items() if isinstance(v, (int, float))},
            }
            with curve_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(entry, sort_keys=True) + "\n")

    raw_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "beta": cfg.beta,
        "loss_type": cfg.loss_type,
        "max_prompt_length": cfg.max_prompt_length,
        "max_length": cfg.max_length,
        "learning_rate": cfg.learning_rate,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "max_steps": cfg.max_steps,
        "bf16": cfg.use_bf16,
        "fp16": cfg.use_fp16,
        "optim": "paged_adamw_8bit" if cfg.load_in_4bit else "adamw_torch",
        "logging_steps": cfg.logging_steps,
        "save_strategy": "steps",
        "save_steps": cfg.save_steps,
        "save_total_limit": cfg.save_total_limit,
        "seed": cfg.seed,
        "report_to": "none",
    }
    valid_params = set(inspect.signature(DPOConfig.__init__).parameters)
    dpo_args = DPOConfig(**{k: v for k, v in raw_kwargs.items() if k in valid_params})

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        processing_class=tokenizer,
        args=dpo_args,
        train_dataset=ds,
        callbacks=[_CurveLogger()],
    )
    train_result = trainer.train()

    adapter_dir = out_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "mode": "dpo_completed",
        "model_name": cfg.model_name,
        "beta": cfg.beta,
        "loss_type": cfg.loss_type,
        "seed": cfg.seed,
        "pairs_count": len(pairs),
        "output_dir": str(out_dir),
        "final_adapter_dir": str(adapter_dir),
        "training_curve_path": str(curve_path),
        "global_step": int(getattr(train_result, "global_step", 0)),
        "training_loss": float(getattr(train_result, "training_loss", 0.0)),
    }
    (out_dir / "dpo_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 2b DPO ablation trainer for SimulaFork ShadowOS decoys."
    )
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--sft-adapter-path", default=None)
    parser.add_argument("--train-jsonl", default="data/trajectories_filtered/train.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/dpo_qwen3_4b")
    parser.add_argument("--hardware-profile", choices=("kaggle_t4", "colab_l4"), default="colab_l4")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--save-steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = DPOConfigSpec(
        model_name=args.model_name,
        sft_adapter_path=args.sft_adapter_path,
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
        hardware_profile=args.hardware_profile,
        beta=args.beta,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        seed=args.seed,
    )
    result = build_dpo_dry_run_report(cfg) if args.dry_run else run_dpo(cfg)
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
