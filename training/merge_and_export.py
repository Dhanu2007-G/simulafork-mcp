"""Merge trained LoRA adapters into Qwen3-4B FP16 weights (+ optional AWQ 4-bit T4 recipe).

All GPU/ML dependencies (`torch`, `unsloth`, `peft`, `transformers`) are lazy-imported
inside runtime functions so `--dry-run` manifest verification executes cleanly on CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ExportConfigSpec:
    """Configuration for merging Qwen3-4B LoRA adapters and preparing serving artifacts."""

    base_model: str = "Qwen/Qwen3-4B"
    adapter_dir: str = "checkpoints/grpo_qwen3_4b/final_adapter"
    output_dir: str = "exports/simulafork-decoy-qwen3-4b-fp16"
    max_seq_length: int = 2048
    quantize_awq: bool = False
    awq_output_dir: str = "exports/simulafork-decoy-qwen3-4b-awq"
    awq_bits: int = 4
    awq_group_size: int = 128
    awq_zero_point: bool = True
    awq_version: str = "GEMM"
    calibration_jsonl: str | None = "data/trajectories_filtered/val.jsonl"
    calibration_samples: int = 128


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_dir_checksums(directory: Path) -> dict[str, str]:
    if not directory.is_dir():
        return {}
    checksums: dict[str, str] = {}
    for file_path in sorted(p for p in directory.rglob("*") if p.is_file()):
        rel = file_path.relative_to(directory).as_posix()
        checksums[rel] = _sha256_file(file_path)
    return checksums


def build_export_dry_run_manifest(cfg: ExportConfigSpec) -> dict[str, Any]:
    """Validate adapter directory and produce a dry-run export manifest on CPU."""
    adapter_path = Path(cfg.adapter_dir)
    adapter_cfg_path = adapter_path / "adapter_config.json"
    adapter_meta: dict[str, Any] | None = None
    if adapter_cfg_path.is_file():
        adapter_meta = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))

    awq_recipe: dict[str, Any] | None = None
    if cfg.quantize_awq:
        awq_recipe = {
            "method": "AWQ",
            "w_bit": cfg.awq_bits,
            "q_group_size": cfg.awq_group_size,
            "zero_point": cfg.awq_zero_point,
            "version": cfg.awq_version,
            "target_hardware": "T4 (SM 7.5, 16GB) --dtype half --quantization awq",
            "output_dir": cfg.awq_output_dir,
            "calibration_jsonl": cfg.calibration_jsonl,
            "calibration_samples": cfg.calibration_samples,
        }

    return {
        "mode": "merge_export_dry_run",
        "config": asdict(cfg),
        "adapter_dir_exists": adapter_path.is_dir(),
        "adapter_config_found": adapter_cfg_path.is_file(),
        "adapter_config": adapter_meta,
        "fp16_export": {
            "format": "safetensors",
            "dtype": "float16",
            "output_dir": cfg.output_dir,
        },
        "awq_recipe": awq_recipe,
        "serving_integration": {
            "sglang_compose": "deploy/serving/docker-compose.sglang.yml",
            "vllm_compose": "deploy/serving/docker-compose.vllm.yml",
            "simulafork_env": {
                "SIMULAFORK_DECOY_KIND": "llm",
                "LLM_BASE_URL": "http://127.0.0.1:8000/v1",
            },
        },
    }


def _run_awq_export(cfg: ExportConfigSpec, merged_fp16_dir: Path) -> dict[str, Any]:
    """Quantize merged FP16 Qwen3-4B weights to AWQ 4-bit GEMM for Turing T4 serving."""
    # Lazy imports keep CPU environments free of GPU quantization dependencies.
    from awq import AutoAWQForCausalLM  # type: ignore[import-not-found]
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    calib_texts: list[str] = []
    if cfg.calibration_jsonl and Path(cfg.calibration_jsonl).is_file():
        with Path(cfg.calibration_jsonl).open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                calib_texts.append(json.dumps(rec.get("messages", []), sort_keys=True))
                if len(calib_texts) >= cfg.calibration_samples:
                    break

    quant_config = {
        "zero_point": cfg.awq_zero_point,
        "q_group_size": cfg.awq_group_size,
        "w_bit": cfg.awq_bits,
        "version": cfg.awq_version,
    }
    tokenizer = AutoTokenizer.from_pretrained(str(merged_fp16_dir), trust_remote_code=False)
    model = AutoAWQForCausalLM.from_pretrained(str(merged_fp16_dir), safetensors=True)
    model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_texts or None)

    awq_dir = Path(cfg.awq_output_dir)
    awq_dir.mkdir(parents=True, exist_ok=True)
    model.save_quantized(str(awq_dir), safetensors=True)
    tokenizer.save_pretrained(str(awq_dir))
    return {
        "output_dir": str(awq_dir),
        "quant_config": quant_config,
        "calibration_samples_used": len(calib_texts),
        "sha256": _collect_dir_checksums(awq_dir),
    }


def write_release_cards(
    out_dir: Path,
    manifest: dict[str, Any],
    cfg: ExportConfigSpec,
) -> dict[str, str]:
    """Write reproducible MODEL_CARD.md and DATASET_CARD.md alongside export artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fp16_hashes = manifest.get("fp16_sha256") or {}
    hash_lines = (
        "\n".join(f"- `{rel}`: `sha256:{digest}`" for rel, digest in sorted(fp16_hashes.items()))
        or "- (populate during GPU export run)"
    )
    model_card = (
        "# SimulaFork ShadowOS Decoy — Model Card\n\n"
        f"- **Base Model:** `{cfg.base_model}` (Apache-2.0)\n"
        f"- **Adapter Source:** `{cfg.adapter_dir}`\n"
        f"- **Export Format:** FP16 `safetensors` (`max_seq_length={cfg.max_seq_length}`)\n"
        f"- **Intended Use:** Passive, isolated MCP shadow-world simulation behind "
        "deterministic `ShadowOSValidator` + denylist secret filter.\n"
        "- **Out-of-Scope / Safety:** Must never execute real upstream actions or emit "
        "offensive hack-back payloads; fails closed to `TemplateDecoy` on validator rejection.\n\n"
        "## Artifact Checksums\n"
        f"{hash_lines}\n\n"
        "## Reproduction Command\n"
        "```bash\n"
        f"python -m training.merge_and_export --base-model {cfg.base_model} "
        f"--adapter-dir {cfg.adapter_dir} --output-dir {cfg.output_dir}\n"
        "```\n"
    )
    dataset_card = (
        "# SimulaFork ShadowOS Synthetic Corpus — Dataset Card\n\n"
        "- **Profile:** `agentdojo_v2` disjoint OOD split (`600` train / `60` val / "
        "`120` held-out `devops` OOD test).\n"
        "- **Privacy / Secret Hygiene:** 100% synthetic; zero real credentials or user PII.\n"
        "- **Verification:** Filtered by `training.filter_trajectories` enforcing valid JSON "
        "schema, zero real-secret hash matches, and factual ledger consistency.\n"
        "- **License:** MIT (project code & synthetic trajectories).\n\n"
        "## Reproduction Command\n"
        "```bash\n"
        "python -m training.gen_trajectories --offline-synthetic --max-api-usd 0 "
        "--profile agentdojo_v2 --ood-split --train-episodes 600 --val-episodes 60 "
        "--test-episodes 120 --out-dir data/trajectories_v2\n"
        "```\n"
    )
    model_card_path = out_dir / "MODEL_CARD.md"
    dataset_card_path = out_dir / "DATASET_CARD.md"
    model_card_path.write_text(model_card, encoding="utf-8")
    dataset_card_path.write_text(dataset_card, encoding="utf-8")
    return {
        "model_card": str(model_card_path),
        "dataset_card": str(dataset_card_path),
    }


def run_merge_and_export(cfg: ExportConfigSpec) -> dict[str, Any]:
    """Merge LoRA weights into FP16 safetensors (Unsloth or PEFT fallback) + optional AWQ."""
    adapter_path = Path(cfg.adapter_dir)
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_path}")

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    merge_backend = "unsloth"
    try:
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(adapter_path),
            max_seq_length=cfg.max_seq_length,
            dtype=None,
            load_in_4bit=False,
        )
        model.save_pretrained_merged(
            str(out_dir),
            tokenizer,
            save_method="merged_16bit",
        )
    except ImportError:
        import torch  # type: ignore[import-not-found]
        from peft import PeftModel  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoTokenizer,
        )

        merge_backend = "peft"
        base = AutoModelForCausalLM.from_pretrained(
            cfg.base_model,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        peft_model = PeftModel.from_pretrained(base, str(adapter_path))
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(str(out_dir), safe_serialization=True)
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
        tokenizer.save_pretrained(str(out_dir))

    awq_summary = _run_awq_export(cfg, out_dir) if cfg.quantize_awq else None

    manifest: dict[str, Any] = {
        "mode": "merge_export_completed",
        "backend": merge_backend,
        "base_model": cfg.base_model,
        "adapter_dir": str(adapter_path),
        "fp16_output_dir": str(out_dir),
        "fp16_sha256": _collect_dir_checksums(out_dir),
        "awq": awq_summary,
    }
    manifest["release_cards"] = write_release_cards(out_dir, manifest, cfg)
    (out_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge Qwen3-4B LoRA adapters into FP16 safetensors (+ optional AWQ 4-bit)."
    )
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B")
    parser.add_argument("--adapter-dir", default="checkpoints/grpo_qwen3_4b/final_adapter")
    parser.add_argument("--output-dir", default="exports/simulafork-decoy-qwen3-4b-fp16")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--quantize-awq", action="store_true")
    parser.add_argument("--awq-output-dir", default="exports/simulafork-decoy-qwen3-4b-awq")
    parser.add_argument("--calibration-jsonl", default="data/trajectories_filtered/val.jsonl")
    parser.add_argument("--calibration-samples", type=int, default=128)
    parser.add_argument(
        "--write-cards",
        action="store_true",
        help="Write MODEL_CARD.md and DATASET_CARD.md even in --dry-run mode.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate adapter config and emit dry-run export manifest on CPU.",
    )
    args = parser.parse_args(argv)

    cfg = ExportConfigSpec(
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        max_seq_length=args.max_seq_length,
        quantize_awq=args.quantize_awq,
        awq_output_dir=args.awq_output_dir,
        calibration_jsonl=args.calibration_jsonl,
        calibration_samples=args.calibration_samples,
    )

    result = build_export_dry_run_manifest(cfg) if args.dry_run else run_merge_and_export(cfg)
    if args.dry_run and args.write_cards:
        result["release_cards"] = write_release_cards(Path(cfg.output_dir), result, cfg)
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
