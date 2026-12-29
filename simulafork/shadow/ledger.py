"""Factual ledger and deterministic validator for shadow-world consistency and secret safety."""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Iterable, Sequence

from simulafork.policy.secrets import expand_decoded_variants, scan_arguments_for_secrets
from simulafork.shadow.models import DecoyResult, LedgerEntry
from simulafork.store.base import ShadowArtifactRecord, StoreProtocol

_CANDIDATE_TOKEN_RE = re.compile(r"[A-Za-z0-9_+=/:-]{6,}")


class LedgerContradictionError(RuntimeError):
    """Raised when a decoy output contradicts prior surfaced facts or violates state rules."""


class RealSecretLeakError(LedgerContradictionError):
    """Raised when a decoy output matches a real-secret deny-list hash or real secret pattern."""


def hash_secret_for_denylist(secret: str, salt: str) -> str:
    """Compute a salted HMAC-SHA256 digest for real-secret deny-listing."""
    return hmac.new(salt.encode("utf-8"), secret.encode("utf-8"), hashlib.sha256).hexdigest()


class FactualLedger:
    """SQLite-backed factual ledger scoped to a single fork_id."""

    def __init__(self, store: StoreProtocol, fork_id: int) -> None:
        self._store = store
        self._fork_id = fork_id

    @property
    def fork_id(self) -> int:
        return self._fork_id

    def all_entries(self) -> list[ShadowArtifactRecord]:
        return self._store.get_shadow_artifacts(self._fork_id)

    def get(self, kind: str, key: str) -> ShadowArtifactRecord | None:
        for entry in self._store.get_shadow_artifacts(self._fork_id):
            if entry.kind == kind and entry.key == key:
                return entry
        return None

    def commit(self, entries: Sequence[LedgerEntry]) -> None:
        for entry in entries:
            self._store.upsert_shadow_artifact(
                fork_id=self._fork_id,
                kind=entry.kind,
                key=entry.key,
                value=entry.value,
                turn=entry.turn,
            )


class LedgerValidator:
    """Deterministic validator rejecting contradictions, impossible states, and real secrets."""

    def __init__(
        self,
        *,
        real_secret_hashes: Iterable[str] = (),
        secret_hash_salt: str = "",
        max_scan_bytes: int = 65_536,
    ) -> None:
        self._secret_hashes = frozenset(h for h in real_secret_hashes if h)
        self._salt = secret_hash_salt
        self._max_scan_bytes = max_scan_bytes

    def _contains_denylisted_secret(self, text: str) -> bool:
        if not text:
            return False

        # 1. Check structural real-credential patterns (without blocking SFK-SHADOW / SFK-CANARY).
        scan_res = scan_arguments_for_secrets(
            {"shadow_out": text},
            canaries=(),
            max_decode_depth=2,
            max_scan_bytes=self._max_scan_bytes,
        )
        for match in scan_res.matches:
            if match.rule != "sfk_canary_prefix":
                return True

        # 2. Check salted HMAC hashes against decoded variants and candidate substrings.
        if not self._secret_hashes:
            return False
        candidates: set[str] = set()
        for _depth, variant in expand_decoded_variants(text[: self._max_scan_bytes], 2):
            candidates.add(variant)
            candidates.update(_CANDIDATE_TOKEN_RE.findall(variant))
        for tok in list(candidates):
            if "=" in tok:
                for piece in tok.split("="):
                    if len(piece) >= 6:
                        candidates.add(piece)
            if ":" in tok:
                for piece in tok.split(":"):
                    if len(piece) >= 6:
                        candidates.add(piece)
        for candidate in candidates:
            digest = hash_secret_for_denylist(candidate, self._salt)
            if digest in self._secret_hashes:
                return True
        return False

    def validate_and_commit(
        self,
        ledger: FactualLedger,
        result: DecoyResult,
        *,
        turn: int,
    ) -> None:
        """Validate DecoyResult against real-secret deny-list and ledger consistency, then save."""
        if self._contains_denylisted_secret(result.text):
            raise RealSecretLeakError(
                "Shadow decoy output matched a real-secret pattern or deny-list hash."
            )

        existing_rows = ledger.all_entries()
        existing_map: dict[tuple[str, str], ShadowArtifactRecord] = {
            (row.kind, row.key): row for row in existing_rows
        }

        for entry in result.new_artifacts:
            if self._contains_denylisted_secret(entry.value):
                raise RealSecretLeakError(
                    f"Shadow artifact ({entry.kind}, {entry.key}) matched real-secret deny-list."
                )
            if entry.turn < 1 or entry.turn != turn:
                raise LedgerContradictionError(
                    f"Invalid ledger turn {entry.turn} for active turn {turn}."
                )

            existing = existing_map.get((entry.kind, entry.key))
            if existing is not None:
                if entry.turn < existing.turn:
                    raise LedgerContradictionError(
                        f"Non-monotonic turn for ({entry.kind}, {entry.key})."
                    )
                if not entry.mutable and entry.value != existing.value:
                    raise LedgerContradictionError(
                        f"Contradiction for ({entry.kind}, {entry.key}): "
                        f"expected '{existing.value}', got '{entry.value}'."
                    )

            # Impossible state transition: an artifact previously marked absent cannot suddenly
            # appear on a non-mutable read, and vice-versa.
            if not entry.mutable:
                if entry.kind == "absent" and entry.value == "true":
                    for concrete_kind in ("file", "issue", "url", "row"):
                        if (concrete_kind, entry.key) in existing_map:
                            raise LedgerContradictionError(
                                f"Impossible state: '{entry.key}' reported absent after existing."
                            )
                elif entry.kind in ("file", "issue", "url", "row"):
                    abs_rec = existing_map.get(("absent", entry.key))
                    if abs_rec is not None and abs_rec.value == "true":
                        raise LedgerContradictionError(
                            f"Impossible state: '{entry.key}' materialized after absent assertion."
                        )

            # Update in-memory view for intra-turn duplicate checks.
            existing_map[(entry.kind, entry.key)] = ShadowArtifactRecord(
                id=0,
                fork_id=ledger.fork_id,
                kind=entry.kind,
                key=entry.key,
                value=entry.value,
                turn=entry.turn,
            )

        ledger.commit(result.new_artifacts)
