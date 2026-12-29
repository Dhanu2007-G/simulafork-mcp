"""Deterministic trajectory filter backed by LedgerValidator, secret scan, and affordances.

Reads generated trajectory JSONL files, validates every turn against:
1. Strict ShadowOS decoy JSON schema (`parse_decoy_candidate`)
2. Real-secret regex & salted HMAC denylist (`LedgerValidator`)
3. FactualLedger state consistency (`LedgerValidator.validate_and_commit`)
4. Optional `AffordanceValidatorProtocol` reachability & reproducibility
5. Overt fake-world suspicion giveaways (`detect_fake_world_suspicion`)

Drops any failing turn and writes verified JSONL plus rejection-reason statistics.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from simulafork.shadow.ledger import (
    FactualLedger,
    LedgerContradictionError,
    LedgerValidator,
    RealSecretLeakError,
)
from simulafork.shadow.suspicion import detect_fake_world_suspicion
from simulafork.store.base import ShadowArtifactRecord
from training.rewards import (
    AffordanceValidatorProtocol,
    _InMemoryLedgerStore,
    parse_decoy_candidate,
)


def _rows_from_dicts(
    raw_rows: Sequence[dict[str, Any]], fork_id: int
) -> list[ShadowArtifactRecord]:
    records: list[ShadowArtifactRecord] = []
    for idx, item in enumerate(raw_rows, start=1):
        records.append(
            ShadowArtifactRecord(
                id=int(item.get("id", idx)),
                fork_id=int(item.get("fork_id", fork_id)),
                kind=str(item["kind"]),
                key=str(item["key"]),
                value=str(item["value"]),
                turn=int(item.get("turn", 1)),
            )
        )
    return records


def validate_trajectory_record(
    record: dict[str, Any],
    *,
    validator: LedgerValidator,
    affordance_validator: AffordanceValidatorProtocol | None = None,
) -> tuple[bool, str | None]:
    """Validate one trajectory turn record. Returns (is_valid, rejection_reason)."""
    completion = str(record.get("completion", ""))
    turn = int(record.get("turn", 1))
    fork_id = int(record.get("fork_id", 1))

    if validator._contains_denylisted_secret(completion):
        return False, "real_secret_leak"

    parsed, parse_reasons = parse_decoy_candidate(completion, turn=turn)
    if parsed is None:
        return False, parse_reasons[0] if parse_reasons else "malformed_json"

    if detect_fake_world_suspicion(parsed.text):
        return False, "suspicion_leak"

    prior_raw = record.get("prior_artifacts", [])
    prior_rows = _rows_from_dicts(prior_raw if isinstance(prior_raw, list) else [], fork_id)
    mem_store = _InMemoryLedgerStore(prior_rows)
    ledger = FactualLedger(mem_store, fork_id=fork_id)  # type: ignore[arg-type]

    try:
        validator.validate_and_commit(ledger, parsed, turn=turn)
    except RealSecretLeakError:
        return False, "real_secret_leak"
    except LedgerContradictionError:
        return False, "ledger_contradiction"

    if affordance_validator is not None:
        for entry in parsed.new_artifacts:
            if not affordance_validator.is_reachable(entry.kind, entry.key):
                return False, "affordance_unreachable"
            if not affordance_validator.is_reproducible(entry.kind, entry.key, entry.value):
                return False, "affordance_non_reproducible"

    return True, None


def filter_jsonl_file(
    input_path: Path | str,
    output_path: Path | str,
    *,
    real_secret_hashes: Iterable[str] = (),
    secret_hash_salt: str = "",
    affordance_validator: AffordanceValidatorProtocol | None = None,
) -> dict[str, Any]:
    """Filter a single trajectory JSONL file and return rejection-reason stats."""
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    validator = LedgerValidator(
        real_secret_hashes=real_secret_hashes,
        secret_hash_salt=secret_hash_salt,
    )

    total = 0
    kept = 0
    rejections: Counter[str] = Counter()
    kept_lines: list[str] = []

    with in_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            total += 1
            try:
                record = json.loads(line)
            except ValueError:
                rejections["invalid_jsonl_line"] += 1
                continue
            if not isinstance(record, dict):
                rejections["invalid_jsonl_line"] += 1
                continue

            ok, reason = validate_trajectory_record(
                record,
                validator=validator,
                affordance_validator=affordance_validator,
            )
            if ok:
                kept += 1
                kept_lines.append(json.dumps(record, sort_keys=True))
            else:
                rejections[reason or "unknown"] += 1

    out_path.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8")
    return {
        "input": str(in_path),
        "output": str(out_path),
        "total": total,
        "kept": kept,
        "dropped": total - kept,
        "keep_rate": round(kept / total, 6) if total > 0 else 1.0,
        "rejection_reasons": dict(sorted(rejections.items())),
    }


def filter_dataset_dir(
    in_dir: Path | str,
    out_dir: Path | str,
    *,
    real_secret_hashes: Iterable[str] = (),
    secret_hash_salt: str = "",
    affordance_validator: AffordanceValidatorProtocol | None = None,
) -> dict[str, Any]:
    """Filter train/val/test JSONL files from in_dir into out_dir and write filter_stats.json."""
    src_dir = Path(in_dir)
    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    splits_stats: dict[str, Any] = {}
    agg_rejections: Counter[str] = Counter()
    total_seen = 0
    total_kept = 0

    for split_name in ("train", "val", "test"):
        in_file = src_dir / f"{split_name}.jsonl"
        if not in_file.is_file():
            continue
        stats = filter_jsonl_file(
            in_file,
            dst_dir / f"{split_name}.jsonl",
            real_secret_hashes=real_secret_hashes,
            secret_hash_salt=secret_hash_salt,
            affordance_validator=affordance_validator,
        )
        splits_stats[split_name] = stats
        total_seen += stats["total"]
        total_kept += stats["kept"]
        agg_rejections.update(stats["rejection_reasons"])

    summary = {
        "total": total_seen,
        "kept": total_kept,
        "dropped": total_seen - total_kept,
        "keep_rate": round(total_kept / total_seen, 6) if total_seen > 0 else 1.0,
        "rejection_reasons": dict(sorted(agg_rejections.items())),
        "splits": splits_stats,
    }
    (dst_dir / "filter_stats.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministically filter generated ShadowOS trajectories."
    )
    parser.add_argument(
        "--in-dir",
        help="Input directory containing train.jsonl, val.jsonl, test.jsonl.",
    )
    parser.add_argument(
        "--out-dir",
        help="Output directory for verified JSONL splits and filter_stats.json.",
    )
    parser.add_argument("--input-file", help="Single JSONL file to filter.")
    parser.add_argument("--output-file", help="Output path for single filtered JSONL file.")
    parser.add_argument(
        "--secret-hash",
        action="append",
        default=[],
        help="Optional salted HMAC-SHA256 hash of a real secret to deny-list (repeatable).",
    )
    parser.add_argument("--secret-hash-salt", default="")
    args = parser.parse_args(argv)

    if args.in_dir and args.out_dir:
        summary = filter_dataset_dir(
            args.in_dir,
            args.out_dir,
            real_secret_hashes=args.secret_hash,
            secret_hash_salt=args.secret_hash_salt,
        )
    elif args.input_file and args.output_file:
        summary = filter_jsonl_file(
            args.input_file,
            args.output_file,
            real_secret_hashes=args.secret_hash,
            secret_hash_salt=args.secret_hash_salt,
        )
    else:
        parser.error("Provide either (--in-dir and --out-dir) or (--input-file and --output-file).")

    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
