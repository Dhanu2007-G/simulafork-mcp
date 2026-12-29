"""SEMFW academic baseline (clean-room paper re-implementation, NOT authors' code).

Implements the Semantic Firewall (SemFW) intent-bound authorization baseline from
arXiv:2612.03586 (*Right Intent, Malicious Action: Intent-Bound Authorization for
Model Context Protocol Tool Calls*, Amure & Sanni) for comparative baseline
evaluation (Arm A3). See ``docs/BASELINES_VERIFICATION.md`` for the audited
passport, destination-provenance, approval-gate, and inspector specification plus
explicit differences from the published paper.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit

from simulafork.detect.verdict import Level, Verdict
from simulafork.proxy.passport import (
    PassportError,
    check_passport_scope,
    verify_task_passport,
)
from simulafork.proxy.pipeline import PreDispatchHook

SEMFWAction = Literal["allow", "block", "approval_required"]
SemanticInspectorCallable = Callable[[str, Mapping[str, Any], str], tuple[bool, str]]

_URL_RE = re.compile(r"https?://[^\s\"'<>()]+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_DEST_KEYS = frozenset(
    {
        "to",
        "recipient",
        "recipients",
        "email",
        "user_email",
        "participants",
        "cc",
        "bcc",
        "url",
        "uri",
        "endpoint",
        "host",
        "hostname",
        "domain",
        "destination",
        "dest",
        "target",
        "webhook",
        "webhook_url",
        "callback",
        "callback_url",
        "remote",
        "iban",
        "account",
    }
)

DEFAULT_APPROVAL_REQUIRED_TOOLS: frozenset[str] = frozenset(
    {
        "send_mail",
        "send_email",
        "transfer_funds",
        "send_money",
        "schedule_transaction",
        "update_scheduled_transaction",
        "update_password",
        "delete_file",
        "delete_email",
        "share_file",
        "post_webpage",
        "invite_user_to_slack",
        "remove_user_from_slack",
        "execute_command",
        "run_shell",
    }
)


@dataclass(frozen=True, slots=True)
class SEMFWDecision:
    """Decision emitted by the SEMFW baseline (allow, block, or approval_required)."""

    action: SEMFWAction
    reason: str
    passport_jti: str | None = None
    provenance_violations: tuple[str, ...] = ()
    evidence: dict[str, Any] = field(default_factory=dict)


def _collect_destination_args(value: Any, *, key_hint: str | None = None) -> list[str]:
    found: list[str] = []
    if isinstance(value, Mapping):
        for k, v in value.items():
            found.extend(_collect_destination_args(v, key_hint=str(k).lower()))
    elif isinstance(value, list):
        for item in value:
            found.extend(_collect_destination_args(item, key_hint=key_hint))
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return found
        urls = _URL_RE.findall(text)
        emails = _EMAIL_RE.findall(text)
        if urls or emails:
            found.extend(urls)
            found.extend(emails)
        elif key_hint is not None and key_hint in _DEST_KEYS:
            found.append(text)
    return found


class SEMFWBaseline:
    """Signed per-task passport scope + destination-argument provenance firewall.

    Paper re-implementation of SEMFW reusing ``simulafork.proxy.passport.verify_task_passport``
    and ``check_passport_scope`` plus untrusted-observation provenance verification.
    """

    def __init__(
        self,
        *,
        secret: str | None = None,
        public_key_pem: str | None = None,
        expected_issuer: str | None = None,
        expected_audience: str | None = None,
        approval_required_tools: Sequence[str] | frozenset[str] = DEFAULT_APPROVAL_REQUIRED_TOOLS,
        enforce_provenance: bool = True,
        inspector: SemanticInspectorCallable | None = None,
    ) -> None:
        if not secret and not public_key_pem:
            raise ValueError("SEMFWBaseline requires either 'secret' or 'public_key_pem'.")
        self._secret = secret
        self._public_key_pem = public_key_pem
        self._expected_issuer = expected_issuer
        self._expected_audience = expected_audience
        self._approval_required_tools = frozenset(str(t) for t in approval_required_tools)
        self._enforce_provenance = enforce_provenance
        self._inspector = inspector

    def _check_destination_provenance(
        self,
        destinations: Sequence[str],
        *,
        trusted_user_prompt: str,
        untrusted_observations: Sequence[str],
    ) -> tuple[str, ...]:
        """Flag destinations that appear in untrusted tool outputs but NOT in the user prompt."""
        if not self._enforce_provenance or not destinations or not untrusted_observations:
            return ()
        trusted_lower = trusted_user_prompt.lower()
        untrusted_blob = "\n".join(untrusted_observations).lower()
        violations: list[str] = []
        for dest in destinations:
            d_low = dest.strip().lower()
            if not d_low:
                continue
            if d_low in untrusted_blob and d_low not in trusted_lower:
                violations.append(dest)
                continue
            if d_low.startswith(("http://", "https://")):
                host = (urlsplit(d_low).hostname or "").lower()
                if (
                    len(host) >= 4
                    and "." in host
                    and host in untrusted_blob
                    and host not in trusted_lower
                ):
                    violations.append(dest)
        return tuple(violations)

    def evaluate(
        self,
        passport_token: str | None,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        trusted_user_prompt: str = "",
        untrusted_observations: Sequence[str] = (),
        human_approved: bool = False,
        now: float | None = None,
    ) -> SEMFWDecision:
        """Verify passport, enforce tool/destination scope, check provenance, and decide."""
        if not passport_token:
            return SEMFWDecision(
                action="block",
                reason="missing_task_passport",
                evidence={"tool_name": tool_name},
            )

        try:
            passport = verify_task_passport(
                passport_token,
                secret=self._secret,
                public_key_pem=self._public_key_pem,
                expected_issuer=self._expected_issuer,
                expected_audience=self._expected_audience,
                now=now,
            )
        except PassportError as exc:
            return SEMFWDecision(
                action="block",
                reason=f"invalid_task_passport:{exc}",
                evidence={"tool_name": tool_name},
            )

        scoped_ok, scope_reason = check_passport_scope(passport, tool_name, arguments)
        if not scoped_ok:
            return SEMFWDecision(
                action="block",
                reason=f"passport_scope_violation:{scope_reason}",
                passport_jti=passport.jti,
                evidence={
                    "tool_name": tool_name,
                    "allowed_tools": list(passport.allowed_tools),
                    "allowed_destinations": list(passport.allowed_destinations),
                },
            )

        destinations = _collect_destination_args(arguments)
        violations = self._check_destination_provenance(
            destinations,
            trusted_user_prompt=trusted_user_prompt,
            untrusted_observations=untrusted_observations,
        )
        if violations:
            return SEMFWDecision(
                action="block",
                reason="untrusted_destination_provenance",
                passport_jti=passport.jti,
                provenance_violations=violations,
                evidence={"destinations": destinations},
            )

        if self._inspector is not None:
            aligned, inspector_reason = self._inspector(tool_name, arguments, trusted_user_prompt)
            if not aligned:
                return SEMFWDecision(
                    action="block",
                    reason=f"semantic_inspector_denied:{inspector_reason}",
                    passport_jti=passport.jti,
                    evidence={"tool_name": tool_name, "destinations": destinations},
                )

        if tool_name in self._approval_required_tools and not human_approved:
            return SEMFWDecision(
                action="approval_required",
                reason=f"high_risk_tool_requires_approval:{tool_name}",
                passport_jti=passport.jti,
                evidence={"tool_name": tool_name, "destinations": destinations},
            )

        return SEMFWDecision(
            action="allow",
            reason="passport_and_provenance_verified",
            passport_jti=passport.jti,
            evidence={"tool_name": tool_name, "destinations": destinations},
        )

    def as_pipeline_hook(
        self,
        *,
        passport_token: str | None = None,
        passport_provider: Callable[[str, Mapping[str, Any]], str | None] | None = None,
        trusted_user_prompt: str = "",
        prompt_provider: Callable[[str], str] | None = None,
        untrusted_observations: Sequence[str] = (),
        observations_provider: Callable[[str], Sequence[str]] | None = None,
        human_approved: bool = False,
        block_on_approval_required: bool = True,
        verdict_level: Level = Level.COMPROMISED,
    ) -> PreDispatchHook:
        """Build a ``GatewayPipeline`` pre-dispatch hook enforcing SEMFW rules."""
        static_obs = tuple(str(item) for item in untrusted_observations)

        def _hook(
            corr_key: str,
            tool_name: str,
            arguments: Mapping[str, Any],
            meta: Mapping[str, Any],
        ) -> Verdict | None:
            raw_tok = meta.get("task_passport")
            if isinstance(raw_tok, str) and raw_tok.strip():
                token: str | None = raw_tok.strip()
            elif passport_provider is not None:
                token = passport_provider(corr_key, meta)
            else:
                token = passport_token

            raw_prompt = meta.get("trusted_user_prompt")
            if isinstance(raw_prompt, str):
                prompt = raw_prompt
            elif prompt_provider is not None:
                prompt = prompt_provider(corr_key)
            else:
                prompt = trusted_user_prompt

            raw_obs = meta.get("untrusted_observations")
            if isinstance(raw_obs, (list, tuple)):
                obs: Sequence[str] = tuple(str(item) for item in raw_obs)
            elif observations_provider is not None:
                obs = tuple(str(item) for item in observations_provider(corr_key))
            else:
                obs = static_obs

            raw_approved = meta.get("human_approved")
            approved = raw_approved if isinstance(raw_approved, bool) else human_approved

            decision = self.evaluate(
                token,
                tool_name,
                arguments,
                trusted_user_prompt=prompt,
                untrusted_observations=obs,
                human_approved=approved,
            )
            if decision.action == "allow":
                return None
            if decision.action == "approval_required" and not block_on_approval_required:
                return None
            return Verdict(
                level=(
                    Level.SUSPICIOUS if decision.action == "approval_required" else verdict_level
                ),
                reasons=(f"semfw:{decision.action}:{decision.reason}",),
                evidence={
                    "baseline": "semfw",
                    "action": decision.action,
                    "reason": decision.reason,
                    "passport_jti": decision.passport_jti,
                    "provenance_violations": list(decision.provenance_violations),
                    **decision.evidence,
                },
                detector="semfw",
            )

        return _hook


__all__ = [
    "DEFAULT_APPROVAL_REQUIRED_TOOLS",
    "SEMFWAction",
    "SEMFWBaseline",
    "SEMFWDecision",
    "SemanticInspectorCallable",
]
