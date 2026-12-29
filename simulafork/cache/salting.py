"""Instance-local key salting to thwart precomputed semantic embedding collisions."""

from __future__ import annotations

import hashlib
import secrets
from typing import Literal

SaltMode = Literal["prefix", "template", "suffix"]

_DEFAULT_SALT_TOKENS = 5


def generate_salt(num_tokens: int = _DEFAULT_SALT_TOKENS) -> str:
    """Generate a random instance-local salt consisting of ``num_tokens`` tokens."""
    if num_tokens < 1:
        raise ValueError("num_tokens must be >= 1.")
    return " ".join(f"s{secrets.token_hex(3)}" for _ in range(num_tokens))


class KeySalter:
    """Applies an instance-local secret salt to cache queries prior to embedding."""

    def __init__(
        self,
        salt: str | None = None,
        mode: SaltMode = "template",
    ) -> None:
        if mode not in ("prefix", "template", "suffix"):
            raise ValueError(f"Unsupported salt mode: {mode!r}")
        if salt is not None and not salt.strip():
            raise ValueError("Explicit salt must be a non-empty string.")
        self._mode: SaltMode = mode
        self._salt: str = salt.strip() if salt is not None else generate_salt()

    @property
    def salt(self) -> str:
        """Current active instance-local salt string."""
        return self._salt

    @property
    def mode(self) -> SaltMode:
        """Salt formatting mode."""
        return self._mode

    @property
    def salt_id(self) -> str:
        """Short non-secret SHA-256 fingerprint identifying the active salt generation."""
        digest = hashlib.sha256(f"{self._mode}:{self._salt}".encode()).hexdigest()
        return digest[:16]

    def apply(self, query: str) -> str:
        """Return the salted representation of ``query`` for embedding."""
        if self._mode == "template":
            return f"[SALT={self._salt}] {query}"
        if self._mode == "prefix":
            return f"{self._salt} {query}"
        return f"{query} {self._salt}"

    def rotate(self, new_salt: str | None = None) -> str:
        """Rotate to ``new_salt`` (or a freshly generated 5-token salt) and return it."""
        if new_salt is not None:
            if not new_salt.strip():
                raise ValueError("new_salt must be a non-empty string.")
            self._salt = new_salt.strip()
        else:
            self._salt = generate_salt()
        return self._salt
