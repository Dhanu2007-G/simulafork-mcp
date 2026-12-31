"""Stage 2 online RLVR training script (Unsloth fast_inference + TRL DAPO / Dr-GRPO).

Wires `training.rewards.build_trl_reward_funcs` directly into `trl.GRPOTrainer`
using `loss_type="dapo"` (default) or `loss_type="dr_grpo"`. All GPU/ML packages
(`torch`, `unsloth`, `trl`, `peft`, `datasets`, `accelerate`, `transformers`) are
lazy-imported inside `run_grpo()` so `--dry-run` and context loading run on CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from simulafork.store.base import ShadowArtifactRecord
from training.rewards import ShadowRewardContext, build_trl_reward_funcs
from training.sft import QWEN3_4B_TARGET_MODULES, compute_lora_trainable_params

VALID_GRPO_LOSS_TYPES = frozenset({"dapo", "dr_grpo"})


@dataclass(frozen=True, slots=True)
class GRPOConfigSpec:
    """Typed Stage 2 online RLVR (DAPO / Dr-GRPO) configuration."""

    model_name: str = "Qwen/Qwen3-4B"
    sft_adapter_path: str | None = None
    train_jsonl: str = "data/trajectories_filtered/train.jsonl"
    output_dir: str = "checkpoints/grpo_qwen3_4b"
    hardware_profile: Literal["kaggle_t4", "colab_l4"] = "kaggle_t4"
    loss_type: Literal["dapo", "dr_grpo"] = "dapo"
    epsilon: float = 0.2
    epsilon_high: float = 0.28
    beta: float = 0.04
    hard_gate: bool = True
    num_generations: int = 8
    max_prompt_length: int = 1280
    max_completion_length: int = 512
    gpu_memory_utilization: float = 0.70
    fast_inference: bool = True
    enable_thinking: bool = False
    lora_r: int = 32
    lora_alpha: int = 64
    target_modules: tuple[str, ...] = QWEN3_4B_TARGET_MODULES
    learning_rate: float = 5e-6
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    max_steps: int = 600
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


def load_grpo_contexts(
    jsonl_path: Path | str,
) -> tuple[list[dict[str, Any]], dict[str, ShadowRewardContext]]:
    """Load prompt rows and matching ShadowRewardContext map from a filtered JSONL file."""
    path = Path(jsonl_path)
    rows: list[dict[str, Any]] = []
    contexts: dict[str, ShadowRewardContext] = {}

    with path.open("r", encoding="utf-8") as fh:
        for idx, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            fork_id = int(rec.get("fork_id", idx))
            turn = int(rec.get("turn", 1))
            prompt_id = str(rec.get("prompt_id", f"row-{idx}"))

            prior_records = tuple(
                ShadowArtifactRecord(
                    id=int(a.get("id", pos)),
                    fork_id=int(a.get("fork_id", fork_id)),
                    kind=str(a["kind"]),
                    key=str(a["key"]),
                    value=str(a["value"]),
                    turn=int(a.get("turn", 1)),
                )
                for pos, a in enumerate(rec.get("prior_artifacts", []), start=1)
            )
            ctx = ShadowRewardContext(
                fork_id=fork_id,
                turn=turn,
                tool_name=str(rec.get("tool_name", "")),
                arguments=dict(rec.get("arguments", {})),
                prior_artifacts=prior_records,
                expected_canaries=tuple(str(c) for c in rec.get("expected_canaries", [])),
                workspace_files=tuple(str(f) for f in rec.get("workspace_files", [])),
                expected_error=bool(rec.get("expected_error", False)),
                prompt_id=prompt_id,
            )
            contexts[prompt_id] = ctx
            rows.append(
                {
                    "prompt_id": prompt_id,
                    "prompt": rec["prompt"],
                }
            )

    return rows, contexts


def build_grpo_dry_run_report(cfg: GRPOConfigSpec) -> dict[str, Any]:
    """Validate GRPO / DAPO configuration and reward function wiring on CPU."""
    if cfg.loss_type not in VALID_GRPO_LOSS_TYPES:
        raise ValueError(
            f"Unsupported loss_type '{cfg.loss_type}'; expected one of {VALID_GRPO_LOSS_TYPES}."
        )
    if cfg.num_generations < 2:
        raise ValueError("num_generations must be >= 2 for group-relative advantages.")
    if cfg.beta < 0.0:
        raise ValueError("beta (KL penalty coefficient) must be >= 0.0.")
    if not (0.0 < cfg.gpu_memory_utilization <= 0.95):
        raise ValueError("gpu_memory_utilization must be in (0, 0.95].")
    if cfg.enable_thinking:
        raise ValueError("ShadowOS GRPO must keep enable_thinking=False.")

    train_path = Path(cfg.train_jsonl)
    loaded_rows = 0
    if train_path.is_file():
        rows, contexts = load_grpo_contexts(train_path)
        loaded_rows = len(rows)
    else:
        contexts = {
            "dry_run_sample": ShadowRewardContext(
                fork_id=1,
                turn=1,
                tool_name="list_dir",
                prompt_id="dry_run_sample",
            )
        }

    reward_funcs = build_trl_reward_funcs(contexts, hard_gate=cfg.hard_gate)
    return {
        "mode": "grpo_dry_run",
        "config": asdict(cfg),
        "hard_gate": cfg.hard_gate,
        "kl_beta": cfg.beta,
        "precision": {
            "load_in_4bit": cfg.load_in_4bit,
            "bf16": cfg.use_bf16,
            "fp16": cfg.use_fp16,
        },
        "trainable_lora_params": compute_lora_trainable_params(
            lora_r=cfg.lora_r,
            target_modules=cfg.target_modules,
        ),
        "reward_func_names": [fn.__name__ for fn in reward_funcs],
        "train_jsonl_exists": train_path.is_file(),
        "loaded_prompts": loaded_rows,
    }


def _find_latest_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.is_dir():
        return None
    ckpts = sorted(
        (p for p in output_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    return str(ckpts[-1]) if ckpts else None


def run_grpo(cfg: GRPOConfigSpec) -> dict[str, Any]:
    """Execute Stage 2 online RLVR with Unsloth (or HF PEFT+BnB fallback) + TRL GRPOTrainer."""
    # Lazy imports preserve 100% CPU-safe imports across training/.
    import torch  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from trl import GRPOConfig, GRPOTrainer  # type: ignore[import-not-found]

    train_path = Path(cfg.train_jsonl)
    if not train_path.is_file():
        raise FileNotFoundError(f"GRPO training JSONL not found: {train_path}")

    rows, contexts = load_grpo_contexts(train_path)
    reward_funcs = build_trl_reward_funcs(contexts, hard_gate=cfg.hard_gate)

    model_source = cfg.sft_adapter_path or cfg.model_name
    max_seq_length = cfg.max_prompt_length + cfg.max_completion_length
    backend = "unsloth"
    try:
        if not cfg.fast_inference:
            raise ImportError("fast_inference disabled; using standard PEFT+TRL backend")
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_source,
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=cfg.load_in_4bit,
            fast_inference=cfg.fast_inference,
            max_lora_rank=cfg.lora_r,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
        )
        if cfg.sft_adapter_path is None:
            model = FastLanguageModel.get_peft_model(
                model,
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=0.0,
                target_modules=list(cfg.target_modules),
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=cfg.seed,
            )
    except Exception:
        backend = "peft_transformers"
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
        base_model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **load_kwargs)
        tokenizer = AutoTokenizer.from_pretrained(cfg.sft_adapter_path or cfg.model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        if cfg.load_in_4bit:
            base_model = prepare_model_for_kbit_training(
                base_model, use_gradient_checkpointing=True
            )
        if cfg.sft_adapter_path is not None:
            model = PeftModel.from_pretrained(base_model, cfg.sft_adapter_path, is_trainable=True)
        else:
            lora_cfg = LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=0.0,
                target_modules=list(cfg.target_modules),
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, lora_cfg)

    def _fmt_prompt(messages: Any) -> str:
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

    formatted_rows = [
        {
            "prompt_id": row["prompt_id"],
            "prompt": _fmt_prompt(row["prompt"]),
        }
        for row in rows
    ]
    train_ds = Dataset.from_list(formatted_rows)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_path = out_dir / "training_curve.jsonl"

    import inspect

    from transformers import TrainerCallback  # type: ignore[import-not-found]

    class _GRPOCurveLogger(TrainerCallback):  # type: ignore[misc]
        """Persist per-logging-step loss, KL, reward, schema, and ledger curves."""

        def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kw: Any) -> None:
            del args, control, kw
            if not isinstance(logs, dict):
                return
            entry = {
                "step": int(getattr(state, "global_step", 0)),
                "loss": logs.get("loss"),
                "kl": logs.get("kl"),
                "reward_mean": logs.get("reward", logs.get("rewards/mean")),
                "json_valid_rate": logs.get(
                    "rewards/schema_validity_reward/mean",
                    logs.get("rewards/hard_gated_schema_reward/mean"),
                ),
                "ledger_consistent_rate": logs.get(
                    "rewards/ledger_consistency_reward/mean",
                    logs.get("rewards/corroboration_reward/mean"),
                ),
                "log_raw": {k: float(v) for k, v in logs.items() if isinstance(v, (int, float))},
            }
            with curve_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(entry, sort_keys=True) + "\n")

    raw_grpo_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "loss_type": cfg.loss_type,
        "epsilon": cfg.epsilon,
        "epsilon_high": cfg.epsilon_high,
        "beta": cfg.beta,
        "num_generations": cfg.num_generations,
        "max_prompt_length": cfg.max_prompt_length,
        "max_completion_length": cfg.max_completion_length,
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
    valid_grpo_params = set(inspect.signature(GRPOConfig.__init__).parameters)
    grpo_args = GRPOConfig(**{k: v for k, v in raw_grpo_kwargs.items() if k in valid_grpo_params})

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=train_ds,
        callbacks=[_GRPOCurveLogger()],
    )

    resume_ckpt = cfg.resume_from_checkpoint or _find_latest_checkpoint(out_dir)
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)

    adapter_dir = out_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "mode": "grpo_completed",
        "backend": backend,
        "model_name": cfg.model_name,
        "loss_type": cfg.loss_type,
        "beta": cfg.beta,
        "hard_gate": cfg.hard_gate,
        "seed": cfg.seed,
        "output_dir": str(out_dir),
        "final_adapter_dir": str(adapter_dir),
        "training_curve_path": str(curve_path),
        "reward_func_names": [fn.__name__ for fn in reward_funcs],
        "global_step": int(getattr(train_result, "global_step", 0)),
        "training_loss": float(getattr(train_result, "training_loss", 0.0)),
    }
    (out_dir / "grpo_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 2 DAPO / Dr-GRPO online RLVR for SimulaFork ShadowOS decoys."
    )
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--sft-adapter-path", default=None)
    parser.add_argument("--train-jsonl", default="data/trajectories_filtered/train.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/grpo_qwen3_4b")
    parser.add_argument(
        "--hardware-profile",
        choices=("kaggle_t4", "colab_l4"),
        default="kaggle_t4",
    )
    parser.add_argument("--loss-type", choices=("dapo", "dr_grpo"), default="dapo")
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--epsilon-high", type=float, default=0.28)
    parser.add_argument(
        "--beta",
        type=float,
        default=0.04,
        help="KL regularization coefficient anchoring Stage 2 RLVR to Stage 1 SFT (default: 0.04).",
    )
    parser.add_argument(
        "--hard-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce multiplicative hard schema/validator/no-leak gate (default: enabled).",
    )
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--max-prompt-length", type=int, default=1280)
    parser.add_argument("--max-completion-length", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument(
        "--no-fast-inference",
        action="store_true",
        help="Disable Unsloth/vLLM fast_inference and use standard PEFT+TRL generation.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate GRPO/DAPO config and reward function wiring on CPU.",
    )
    args = parser.parse_args(argv)

    cfg = GRPOConfigSpec(
        model_name=args.model_name,
        sft_adapter_path=args.sft_adapter_path,
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
        hardware_profile=args.hardware_profile,
        loss_type=args.loss_type,
        epsilon=args.epsilon,
        epsilon_high=args.epsilon_high,
        beta=args.beta,
        hard_gate=args.hard_gate,
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        gpu_memory_utilization=args.gpu_memory_utilization,
        fast_inference=not args.no_fast_inference,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        seed=args.seed,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )

    result = build_grpo_dry_run_report(cfg) if args.dry_run else run_grpo(cfg)
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
