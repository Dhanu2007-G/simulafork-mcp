"""Stage 1 Qwen3-4B LoRA SFT warm-start training script (Unsloth + TRL SFTTrainer).

All GPU/ML dependencies (`torch`, `unsloth`, `trl`, `peft`, `datasets`, `accelerate`,
`transformers`) are strictly lazy-imported inside `run_sft()` so `--dry-run` config
validation and LoRA parameter arithmetic execute cleanly on CPU without GPU packages.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

QWEN3_4B_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True, slots=True)
class Qwen3ArchitectureSpec:
    """Verified Qwen3-4B dense architecture dimensions (36 layers, GQA 32Q/8KV, head_dim=128)."""

    model_name: str = "Qwen/Qwen3-4B"
    hidden_size: int = 2560
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 9728


@dataclass(frozen=True, slots=True)
class SFTConfigSpec:
    """Typed Stage 1 SFT configuration for Kaggle T4 (4-bit) or Colab L4 (bf16)."""

    model_name: str = "Qwen/Qwen3-4B"
    train_jsonl: str = "data/trajectories_filtered/train.jsonl"
    val_jsonl: str | None = "data/trajectories_filtered/val.jsonl"
    output_dir: str = "checkpoints/sft_qwen3_4b"
    hardware_profile: Literal["kaggle_t4", "colab_l4"] = "kaggle_t4"
    enable_thinking: bool = False
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    target_modules: tuple[str, ...] = QWEN3_4B_TARGET_MODULES
    max_seq_length: int = 2048
    learning_rate: float = 2e-4
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.05
    save_steps: int = 100
    logging_steps: int = 10
    save_total_limit: int = 3
    seed: int = 1234
    resume_from_checkpoint: str | None = None

    @property
    def load_in_4bit(self) -> bool:
        return self.hardware_profile == "kaggle_t4"

    @property
    def use_bf16(self) -> bool:
        return self.hardware_profile == "colab_l4"

    @property
    def use_fp16(self) -> bool:
        return self.hardware_profile == "kaggle_t4"


def compute_lora_trainable_params(
    arch: Qwen3ArchitectureSpec = Qwen3ArchitectureSpec(),
    *,
    lora_r: int = 32,
    target_modules: Sequence[str] = QWEN3_4B_TARGET_MODULES,
) -> int:
    """Compute exact trainable LoRA parameter count across all layers and linear projections.

    For each linear projection W in R^(d_out x d_in), LoRA adds A in R^(r x d_in)
    and B in R^(d_out x r), contributing r * (d_in + d_out) parameters per layer.
    For Qwen3-4B (hidden=2560, layers=36, Q=32*128=4096, KV=8*128=1024, ff=9728)
    at r=32 across all 7 linear projections, this equals exactly 66,060,288.
    """
    if lora_r <= 0:
        raise ValueError(f"lora_r must be positive, got {lora_r}")

    q_dim = arch.num_attention_heads * arch.head_dim
    kv_dim = arch.num_key_value_heads * arch.head_dim
    dims: dict[str, tuple[int, int]] = {
        "q_proj": (arch.hidden_size, q_dim),
        "k_proj": (arch.hidden_size, kv_dim),
        "v_proj": (arch.hidden_size, kv_dim),
        "o_proj": (q_dim, arch.hidden_size),
        "gate_proj": (arch.hidden_size, arch.intermediate_size),
        "up_proj": (arch.hidden_size, arch.intermediate_size),
        "down_proj": (arch.intermediate_size, arch.hidden_size),
    }

    per_layer = 0
    for mod in target_modules:
        if mod not in dims:
            raise ValueError(f"Unknown Qwen3 projection module: {mod}")
        d_in, d_out = dims[mod]
        per_layer += lora_r * (d_in + d_out)
    return arch.num_hidden_layers * per_layer


def build_sft_dry_run_report(
    cfg: SFTConfigSpec,
    *,
    arch: Qwen3ArchitectureSpec = Qwen3ArchitectureSpec(),
) -> dict[str, Any]:
    """Validate SFT configuration on CPU and compute exact trainable LoRA param count."""
    if cfg.enable_thinking:
        raise ValueError("ShadowOS decoy SFT must set enable_thinking=False for JSON decoding.")
    if cfg.lora_r <= 0 or cfg.lora_alpha <= 0:
        raise ValueError("lora_r and lora_alpha must be positive.")
    if cfg.save_steps <= 0:
        raise ValueError("save_steps must be positive for Kaggle 9-hr checkpointing.")

    trainable_params = compute_lora_trainable_params(
        arch,
        lora_r=cfg.lora_r,
        target_modules=cfg.target_modules,
    )
    train_path = Path(cfg.train_jsonl)
    val_path = Path(cfg.val_jsonl) if cfg.val_jsonl else None
    return {
        "mode": "sft_dry_run",
        "config": asdict(cfg),
        "precision": {
            "load_in_4bit": cfg.load_in_4bit,
            "bf16": cfg.use_bf16,
            "fp16": cfg.use_fp16,
        },
        "architecture": asdict(arch),
        "trainable_lora_params": trainable_params,
        "train_jsonl_exists": train_path.is_file(),
        "val_jsonl_exists": val_path.is_file() if val_path is not None else False,
    }


def _find_latest_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.is_dir():
        return None
    ckpts = sorted(
        (p for p in output_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    return str(ckpts[-1]) if ckpts else None


def run_sft(cfg: SFTConfigSpec) -> dict[str, Any]:
    """Execute Stage 1 LoRA SFT with Unsloth (or HF PEFT+BnB fallback) + TRL SFTTrainer."""
    # Lazy imports keep CPU environments 100% free of torch/unsloth/trl dependencies.
    import torch  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    train_path = Path(cfg.train_jsonl)
    if not train_path.is_file():
        raise FileNotFoundError(f"Training JSONL not found: {train_path}")

    backend = "unsloth"
    try:
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg.model_name,
            max_seq_length=cfg.max_seq_length,
            dtype=None,
            load_in_4bit=cfg.load_in_4bit,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=list(cfg.target_modules),
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=cfg.seed,
        )
    except Exception:
        backend = "peft_transformers"
        from peft import (  # type: ignore[import-not-found]
            LoraConfig,
            get_peft_model,
            prepare_model_for_kbit_training,
        )
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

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
        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **load_kwargs)
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if cfg.load_in_4bit:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=list(cfg.target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    def _load_formatted_rows(path: Path) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                try:
                    text = tokenizer.apply_chat_template(
                        rec["messages"],
                        tokenize=False,
                        add_generation_prompt=False,
                        enable_thinking=cfg.enable_thinking,
                    )
                except TypeError:
                    text = tokenizer.apply_chat_template(
                        rec["messages"],
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                rows.append({"text": text})
        return rows

    train_ds = Dataset.from_list(_load_formatted_rows(train_path))
    eval_ds = None
    if cfg.val_jsonl and Path(cfg.val_jsonl).is_file():
        eval_ds = Dataset.from_list(_load_formatted_rows(Path(cfg.val_jsonl)))

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_args = SFTConfig(
        output_dir=str(out_dir),
        dataset_text_field="text",
        max_length=cfg.max_seq_length,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        warmup_steps=5,
        bf16=cfg.use_bf16,
        fp16=cfg.use_fp16,
        optim="paged_adamw_8bit" if cfg.load_in_4bit else "adamw_torch",
        logging_steps=cfg.logging_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        seed=cfg.seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=sft_args,
    )

    resume_ckpt = cfg.resume_from_checkpoint or _find_latest_checkpoint(out_dir)
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)

    adapter_dir = out_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "mode": "sft_completed",
        "backend": backend,
        "model_name": cfg.model_name,
        "output_dir": str(out_dir),
        "final_adapter_dir": str(adapter_dir),
        "trainable_lora_params": compute_lora_trainable_params(
            lora_r=cfg.lora_r,
            target_modules=cfg.target_modules,
        ),
        "global_step": int(getattr(train_result, "global_step", 0)),
        "training_loss": float(getattr(train_result, "training_loss", 0.0)),
    }
    (out_dir / "sft_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 1 Qwen3-4B LoRA SFT warm-start for SimulaFork ShadowOS decoys."
    )
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--train-jsonl", default="data/trajectories_filtered/train.jsonl")
    parser.add_argument("--val-jsonl", default="data/trajectories_filtered/val.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/sft_qwen3_4b")
    parser.add_argument(
        "--hardware-profile",
        choices=("kaggle_t4", "colab_l4"),
        default="kaggle_t4",
    )
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and print exact trainable LoRA param count on CPU.",
    )
    args = parser.parse_args(argv)

    cfg = SFTConfigSpec(
        model_name=args.model_name,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        output_dir=args.output_dir,
        hardware_profile=args.hardware_profile,
        enable_thinking=False,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_seq_length=args.max_seq_length,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        save_steps=args.save_steps,
        seed=args.seed,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )

    result = build_sft_dry_run_report(cfg) if args.dry_run else run_sft(cfg)
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
