"""Export a Hugging Face sequence-classification model to ONNX (+ optional dynamic INT8)."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any


def _require_module(name: str, install_hint: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise RuntimeError(f"Missing optional dependency '{name}'. {install_hint}") from exc


def export_sequence_classifier_to_onnx(
    *,
    model_id_or_dir: str,
    output_dir: Path,
    max_seq_len: int = 512,
    opset: int = 17,
    quantize_int8: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Export a sequence classifier to ONNX and optionally apply dynamic INT8 quantization."""
    fp32_path = output_dir / "model.onnx"
    int8_path = output_dir / "model.int8.onnx"
    plan: dict[str, Any] = {
        "model": model_id_or_dir,
        "output_dir": str(output_dir),
        "fp32_onnx": str(fp32_path),
        "int8_onnx": str(int8_path) if quantize_int8 else None,
        "max_seq_len": max_seq_len,
        "opset": opset,
        "quantize_int8": quantize_int8,
        "dry_run": dry_run,
    }
    if dry_run:
        return plan

    hint = "Install ML export dependencies: pip install 'simulafork[ml]' torch transformers"
    torch_mod = _require_module("torch", hint)
    transformers_mod = _require_module("transformers", hint)

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(model_id_or_dir)
    model = transformers_mod.AutoModelForSequenceClassification.from_pretrained(model_id_or_dir)
    model.eval()
    tokenizer.save_pretrained(str(output_dir))

    dummy = tokenizer(
        "SimulaFork ONNX export dummy prompt",
        return_tensors="pt",
        max_length=min(max_seq_len, 32),
        truncation=True,
        padding="max_length",
    )
    input_names = ["input_ids", "attention_mask"]
    dummy_inputs = (dummy["input_ids"], dummy["attention_mask"])
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }

    with torch_mod.no_grad():
        torch_mod.onnx.export(
            model,
            dummy_inputs,
            str(fp32_path),
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
        )

    plan["exported_fp32_bytes"] = fp32_path.stat().st_size

    if quantize_int8:
        quant_mod = _require_module(
            "onnxruntime.quantization",
            "Install ONNX Runtime: pip install 'simulafork[ml]'",
        )
        quant_mod.quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=quant_mod.QuantType.QInt8,
        )
        plan["exported_int8_bytes"] = int8_path.stat().st_size

    return plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a Hugging Face prompt-injection classifier to ONNX (+ optional INT8)."
    )
    parser.add_argument(
        "--model",
        default="ProtectAI/deberta-v3-base-prompt-injection-v2",
        help="Local model directory or Hugging Face repo ID.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home() / ".cache" / "simulafork" / "onnx" / "deberta-v3",
        help="Output directory for ONNX graph and tokenizer files.",
    )
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--quantize-int8",
        action="store_true",
        help="Also emit dynamic INT8 quantized ONNX model (model.int8.onnx).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned export paths without importing torch/transformers.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = export_sequence_classifier_to_onnx(
            model_id_or_dir=args.model,
            output_dir=args.output_dir,
            max_seq_len=args.max_seq_len,
            opset=args.opset,
            quantize_int8=args.quantize_int8,
            dry_run=args.dry_run,
        )
    except RuntimeError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
