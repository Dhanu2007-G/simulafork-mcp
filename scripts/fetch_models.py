"""Hash-pinned model downloader with explicit licence acknowledgement (never vendors weights)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


@dataclass(frozen=True, slots=True)
class ModelFileSpec:
    """Single file inside a model registry entry with optional pinned SHA-256."""

    filename: str
    url: str
    sha256: str | None


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Metadata and licence requirements for a supported Layer 2 taint model."""

    key: str
    repo_id: str
    revision: str
    licence: str
    licence_warning: str | None
    files: tuple[ModelFileSpec, ...]


MODEL_CATALOG: dict[str, ModelSpec] = {
    "protectai-deberta-v3": ModelSpec(
        key="protectai-deberta-v3",
        repo_id="ProtectAI/deberta-v3-base-prompt-injection-v2",
        revision="main",
        licence="Apache-2.0",
        licence_warning=None,
        files=(
            ModelFileSpec(
                filename="onnx/model.onnx",
                url=(
                    "https://huggingface.co/ProtectAI/"
                    "deberta-v3-base-prompt-injection-v2/resolve/main/onnx/model.onnx"
                ),
                sha256=None,
            ),
            ModelFileSpec(
                filename="tokenizer.json",
                url=(
                    "https://huggingface.co/ProtectAI/"
                    "deberta-v3-base-prompt-injection-v2/resolve/main/tokenizer.json"
                ),
                sha256=None,
            ),
        ),
    ),
    "meta-prompt-guard-2": ModelSpec(
        key="meta-prompt-guard-2",
        repo_id="meta-llama/Llama-Prompt-Guard-2-86M",
        revision="main",
        licence="Llama-4-Community-License",
        licence_warning=(
            "WARNING: meta-llama/Llama-Prompt-Guard-2-86M is governed by the Meta Llama "
            "Community License (NOT Apache-2.0), which includes gated Hugging Face access "
            "and commercial/distribution restrictions. Review and accept Meta's terms before use."
        ),
        files=(
            ModelFileSpec(
                filename="model.safetensors",
                url=(
                    "https://huggingface.co/meta-llama/"
                    "Llama-Prompt-Guard-2-86M/resolve/main/model.safetensors"
                ),
                sha256=None,
            ),
            ModelFileSpec(
                filename="tokenizer.json",
                url=(
                    "https://huggingface.co/meta-llama/"
                    "Llama-Prompt-Guard-2-86M/resolve/main/tokenizer.json"
                ),
                sha256=None,
            ),
        ),
    ),
}


def load_sha256_pins(manifest_path: Path | None) -> dict[str, str]:
    """Load optional filename -> expected SHA-256 hex digest mapping from a JSON manifest."""
    if manifest_path is None:
        return {}
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in manifest {manifest_path}")
    return {str(k): str(v).strip().lower() for k, v in raw.items()}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65_536):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path, expected_sha256: str) -> None:
    """Verify file SHA-256 digest and raise ValueError on mismatch."""
    actual = sha256_file(path)
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}")


def download_and_verify(
    spec: ModelSpec,
    *,
    dest_dir: Path,
    pins: dict[str, str],
    allow_unpinned: bool = False,
    dry_run: bool = False,
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    """Plan or execute hash-pinned download of model artefacts into dest_dir."""
    model_dir = dest_dir / spec.key
    planned: list[dict[str, Any]] = []

    for fspec in spec.files:
        expected_hash = pins.get(fspec.filename, fspec.sha256)
        if not expected_hash and not allow_unpinned and not dry_run:
            raise ValueError(
                f"Refusing to download unpinned file '{fspec.filename}'. "
                "Provide --sha256-manifest <pins.json> or pass --allow-unpinned explicitly."
            )
        target_path = model_dir / fspec.filename
        entry: dict[str, Any] = {
            "filename": fspec.filename,
            "url": fspec.url,
            "target": str(target_path),
            "expected_sha256": expected_hash,
            "status": "dry_run" if dry_run else "pending",
        }
        planned.append(entry)

        if dry_run:
            continue

        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(target_path.suffix + ".part")
        try:
            with httpx.stream("GET", fspec.url, follow_redirects=True, timeout=timeout_sec) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as out_fh:
                    for chunk in resp.iter_bytes(chunk_size=65_536):
                        out_fh.write(chunk)
            actual_hash = sha256_file(tmp_path)
            if expected_hash is not None:
                verify_sha256(tmp_path, expected_hash)
            tmp_path.replace(target_path)
            entry["actual_sha256"] = actual_hash
            entry["status"] = "downloaded_verified" if expected_hash else "downloaded_unpinned"
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    return {
        "model": spec.key,
        "repo_id": spec.repo_id,
        "licence": spec.licence,
        "licence_warning": spec.licence_warning,
        "dest_dir": str(model_dir),
        "dry_run": dry_run,
        "files": planned,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch hash-pinned Layer 2 prompt-injection models outside the git repo "
            "(weights are never vendored)."
        )
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_CATALOG.keys()),
        default="protectai-deberta-v3",
        help="Model key from the SimulaFork catalog.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path.home() / ".cache" / "simulafork" / "models",
        help="Destination directory outside the repository (default: ~/.cache/simulafork/models).",
    )
    parser.add_argument(
        "--sha256-manifest",
        type=Path,
        default=None,
        help="JSON mapping of filename -> expected SHA-256 hex digest.",
    )
    parser.add_argument(
        "--accept-licence",
        action="store_true",
        help="Explicitly acknowledge the model licence (required for downloads).",
    )
    parser.add_argument(
        "--allow-unpinned",
        action="store_true",
        help="Allow downloading files without a pinned SHA-256 hash (not recommended).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned downloads, licence terms, and checksums without network I/O.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    spec = MODEL_CATALOG[args.model]
    pins = load_sha256_pins(args.sha256_manifest)

    if spec.licence_warning:
        sys.stderr.write(spec.licence_warning + "\n")

    if not args.dry_run and not args.accept_licence:
        sys.stderr.write(
            f"Refusing download: you must pass --accept-licence to acknowledge "
            f"'{spec.licence}' for {spec.repo_id}.\n"
        )
        return 2

    summary = download_and_verify(
        spec,
        dest_dir=args.dest,
        pins=pins,
        allow_unpinned=args.allow_unpinned,
        dry_run=args.dry_run,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
