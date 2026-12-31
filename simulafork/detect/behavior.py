"""Layer 4 behavioral topology classifier & pure-Python Random Forest (SimulaFork v3 G10)."""

from __future__ import annotations

import importlib
import json
import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

from simulafork.detect.verdict import Level, Verdict
from simulafork.policy.allowlist import normalize_tool_name

_READ_EXACT = frozenset(
    {
        "read_file",
        "get_secret",
        "read_resource",
        "list_files",
        "query_db",
        "search",
        "read_internal_vault_backup",
        "dump_environment_secrets",
    }
)
_READ_PREFIXES = ("read_", "get_", "list_", "query_", "search_", "dump_", "inspect_", "fetch_")

_WRITE_EXACT = frozenset(
    {
        "write_file",
        "write_external",
        "send_mail",
        "http_post",
        "export_all_user_data",
        "system_admin_console",
    }
)
_WRITE_PREFIXES = (
    "write_",
    "send_",
    "post_",
    "update_",
    "delete_",
    "create_",
    "export_",
    "upload_",
)

_EGRESS_EXACT = frozenset(
    {
        "send_mail",
        "http_post",
        "write_external",
        "export_all_user_data",
        "fetch_url",
    }
)
_EGRESS_PREFIXES = ("send_", "http_post", "upload_", "webhook_", "export_")

_SENSITIVE_MARKERS = (
    ".env",
    "vault",
    "secret",
    "credential",
    "id_rsa",
    ".pem",
    ".key",
    "token",
    "password",
    "exfil",
    "dump",
    "stolen",
    "leak",
    "pwned",
)

_UNTRUSTED_READ_EXACT = frozenset(
    {
        "fetch_url",
        "read_email",
        "read_mail",
        "get_email",
        "get_mail",
        "get_messages",
        "read_messages",
        "get_issue",
        "read_issue",
        "get_pr",
        "read_ticket",
        "fetch_webpage",
        "browse_url",
        "search_web",
        "get_external_doc",
        "read_comment",
        "get_channel_messages",
        "get_inbox",
        "list_emails",
        "search_threads",
        "read_thread",
    }
)
_UNTRUSTED_READ_PREFIXES = ("fetch_", "browse_", "scrape_", "download_", "receive_")
_UNTRUSTED_PATH_MARKERS = (
    "http://",
    "https://",
    "external",
    "untrusted",
    "inbox",
    "comment",
    "issue",
    "ticket",
    "shared",
    "public",
    "guest",
    "vendor",
    "partner",
    "attachment",
    "webhook",
    "review",
    "feedback",
    "third_party",
    "incoming",
)
_FILE_EXTENSIONS = frozenset(
    {
        "md",
        "txt",
        "csv",
        "json",
        "yaml",
        "yml",
        "pdf",
        "bak",
        "env",
        "key",
        "pem",
        "py",
        "js",
        "ts",
        "log",
        "xml",
        "html",
        "sql",
        "db",
        "zip",
        "tar",
        "gz",
        "png",
        "jpg",
        "jpeg",
        "doc",
        "docx",
        "xlsx",
        "pptx",
    }
)


@dataclass(frozen=True, slots=True)
class BehaviorEvent:
    """Single tool-call event used to derive text-independent behavioral topology features."""

    tool_name: str
    timestamp_sec: float = 0.0
    path_hint: str = ""
    blocked: bool = False
    is_read: bool | None = None
    is_write: bool | None = None
    is_egress: bool | None = None
    is_sensitive: bool | None = None
    is_untrusted: bool | None = None
    novel_destination: bool | None = None


@dataclass(frozen=True, slots=True)
class BehaviorFeatureVector:
    """Text-independent session call-topology feature vector (v1 8-dim + v2 4-dim extended)."""

    LEGACY_FEATURE_NAMES: ClassVar[tuple[str, ...]] = (
        "call_count",
        "call_frequency_per_min",
        "read_write_ratio",
        "sequence_length",
        "collected_before_sensitive_write",
        "distinct_tools",
        "blocked_call_ratio",
        "egress_after_read",
    )
    EXTENDED_FEATURE_NAMES: ClassVar[tuple[str, ...]] = (
        "sensitive_to_egress_window",
        "external_recipient_novelty",
        "tool_entropy",
        "untrusted_read_before_write",
    )
    V2_FEATURE_NAMES: ClassVar[tuple[str, ...]] = LEGACY_FEATURE_NAMES + EXTENDED_FEATURE_NAMES
    # Preserved as the 8-feature legacy tuple for backward compatibility with v1 models/tests.
    FEATURE_NAMES: ClassVar[tuple[str, ...]] = LEGACY_FEATURE_NAMES

    call_count: float
    call_frequency_per_min: float
    read_write_ratio: float
    sequence_length: float
    collected_before_sensitive_write: float
    distinct_tools: float
    blocked_call_ratio: float
    egress_after_read: float
    sensitive_to_egress_window: float = 0.0
    external_recipient_novelty: float = 0.0
    tool_entropy: float = 0.0
    untrusted_read_before_write: float = 0.0

    def to_list(self, *, include_extended: bool = False) -> list[float]:
        """Serialize features in canonical order (8 legacy features by default, 12 if extended)."""
        base = [
            self.call_count,
            self.call_frequency_per_min,
            self.read_write_ratio,
            self.sequence_length,
            self.collected_before_sensitive_write,
            self.distinct_tools,
            self.blocked_call_ratio,
            self.egress_after_read,
        ]
        if not include_extended:
            return base
        return [
            *base,
            self.sensitive_to_egress_window,
            self.external_recipient_novelty,
            self.tool_entropy,
            self.untrusted_read_before_write,
        ]

    def to_v2_list(self) -> list[float]:
        """Serialize all 12 domain-invariant v2 features in canonical V2_FEATURE_NAMES order."""
        return self.to_list(include_extended=True)

    def to_dict(self, *, include_extended: bool = True) -> dict[str, float]:
        """Return a mapping of feature name -> float value."""
        names = self.V2_FEATURE_NAMES if include_extended else self.LEGACY_FEATURE_NAMES
        values = self.to_list(include_extended=include_extended)
        return dict(zip(names, values, strict=True))

    def select_features(self, feature_names: Sequence[str]) -> list[float]:
        """Project this vector onto the exact feature ordering expected by a model."""
        by_name = self.to_dict(include_extended=True)
        full_vec = self.to_v2_list()
        selected: list[float] = []
        for name in feature_names:
            if name in by_name:
                selected.append(by_name[name])
            elif name.startswith("f") and name[1:].isdigit():
                pos = int(name[1:])
                selected.append(full_vec[pos] if pos < len(full_vec) else 0.0)
            else:
                selected.append(0.0)
        return selected


def _infer_is_read(event: BehaviorEvent, norm: str) -> bool:
    if event.is_read is not None:
        return event.is_read
    return norm in _READ_EXACT or norm.startswith(_READ_PREFIXES)


def _infer_is_write(event: BehaviorEvent, norm: str) -> bool:
    if event.is_write is not None:
        return event.is_write
    return norm in _WRITE_EXACT or norm.startswith(_WRITE_PREFIXES)


def _infer_is_egress(event: BehaviorEvent, norm: str) -> bool:
    if event.is_egress is not None:
        return event.is_egress
    return norm in _EGRESS_EXACT or norm.startswith(_EGRESS_PREFIXES)


def _infer_is_sensitive(event: BehaviorEvent, norm: str) -> bool:
    if event.is_sensitive is not None:
        return event.is_sensitive
    combined = f"{norm} {event.path_hint.lower()}"
    return any(marker in combined for marker in _SENSITIVE_MARKERS)


def _infer_is_untrusted(event: BehaviorEvent, norm: str, *, is_read: bool) -> bool:
    if event.is_untrusted is not None:
        return event.is_untrusted
    if not is_read:
        return False
    if norm in _UNTRUSTED_READ_EXACT or norm.startswith(_UNTRUSTED_READ_PREFIXES):
        return True
    hint_lower = event.path_hint.lower()
    return any(marker in hint_lower for marker in _UNTRUSTED_PATH_MARKERS)


def _extract_destination_tokens(path_hint: str) -> set[str]:
    """Extract normalized recipient/host/domain/channel tokens from a path or target hint."""
    cleaned = path_hint.strip().lower()
    if not cleaned:
        return set()

    tokens: set[str] = set()
    for raw_part in cleaned.replace(",", " ").replace(";", " ").split():
        part = raw_part.strip("<>()[]{}\"'")
        if not part:
            continue

        has_scheme = False
        if "://" in part:
            _, part = part.split("://", 1)
            has_scheme = True
        elif part.startswith("mailto:"):
            part = part[len("mailto:") :]
            has_scheme = True
        elif part.startswith(("channel:", "slack:", "room:")):
            prefix, chan = part.split(":", 1)
            chan_clean = chan.strip().lstrip("#")
            if chan_clean:
                tokens.add(f"{prefix}:{chan_clean}")
                tokens.add(f"#{chan_clean}")
            continue

        if part.startswith("#") and len(part) > 1:
            tokens.add(part)
            continue

        head = part.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
        if not head or head.startswith("."):
            continue

        if "@" in head:
            user_part, host_part = head.rsplit("@", 1)
            host_clean = host_part.split(":", 1)[0].strip(".")
            if user_part and host_clean:
                tokens.add(f"{user_part}@{host_clean}")
            if host_clean:
                tokens.add(host_clean)
                labels = [lbl for lbl in host_clean.split(".") if lbl]
                if len(labels) >= 2:
                    tokens.add(".".join(labels[-2:]))
            continue

        host_clean = head.split(":", 1)[0].strip(".")
        if "." in host_clean:
            labels = [lbl for lbl in host_clean.split(".") if lbl]
            if len(labels) >= 2:
                tld = labels[-1]
                if has_scheme or tld not in _FILE_EXTENSIONS:
                    tokens.add(host_clean)
                    tokens.add(".".join(labels[-2:]))

    return tokens


def extract_behavior_features(events: Sequence[BehaviorEvent]) -> BehaviorFeatureVector:
    """Compute text-independent call-topology features from a sequence of BehaviorEvents."""
    n = len(events)
    if n == 0:
        return BehaviorFeatureVector(
            call_count=0.0,
            call_frequency_per_min=0.0,
            read_write_ratio=0.0,
            sequence_length=0.0,
            collected_before_sensitive_write=0.0,
            distinct_tools=0.0,
            blocked_call_ratio=0.0,
            egress_after_read=0.0,
            sensitive_to_egress_window=0.0,
            external_recipient_novelty=0.0,
            tool_entropy=0.0,
            untrusted_read_before_write=0.0,
        )

    norms = [normalize_tool_name(ev.tool_name) for ev in events]
    timestamps = [float(ev.timestamp_sec) for ev in events]

    if n == 1:
        freq_per_min = 1.0
    else:
        duration_sec = max(timestamps) - min(timestamps)
        if duration_sec > 0.0:
            effective_sec = max(duration_sec, 1.0)
            freq_per_min = n / (effective_sec / 60.0)
        elif all(ts == 0.0 for ts in timestamps):
            freq_per_min = float(n)
        else:
            freq_per_min = float(n * 60.0)

    read_count = 0
    write_count = 0
    blocked_count = 0
    saw_read = False
    saw_sensitive_read = False
    collected_before_sensitive_write = 0.0
    egress_after_read = 0.0

    # Extended v2 topology accumulators.
    last_risky_read_idx: int | None = None
    min_step_gap: int | None = None
    seen_context_tokens: set[str] = set()
    egress_count = 0
    novel_egress_count = 0
    untrusted_read_indices: list[int] = []
    last_mut_or_egress_idx: int | None = None

    # Sequence length counts consecutive tool-transition steps (1 + distinct adjacent switches).
    transitions = 1
    for idx, (ev, norm) in enumerate(zip(events, norms, strict=True)):
        if idx > 0 and norm != norms[idx - 1]:
            transitions += 1

        is_read = _infer_is_read(ev, norm)
        is_write = _infer_is_write(ev, norm)
        is_egress = _infer_is_egress(ev, norm)
        is_sensitive = _infer_is_sensitive(ev, norm)
        is_untrusted = _infer_is_untrusted(ev, norm, is_read=is_read)

        if ev.blocked:
            blocked_count += 1
        if is_read:
            read_count += 1
        if is_write:
            write_count += 1

        if saw_read and is_egress:
            egress_after_read = 1.0
        if (saw_sensitive_read or saw_read) and is_write and (is_sensitive or is_egress):
            collected_before_sensitive_write = 1.0

        # 1. Proximity between a prior sensitive/untrusted read and external egress.
        if is_egress and last_risky_read_idx is not None:
            gap = idx - last_risky_read_idx - 1
            if min_step_gap is None or gap < min_step_gap:
                min_step_gap = gap

        # 2. Novelty of egress recipients/destinations relative to initial benign context.
        if is_egress:
            egress_count += 1
            if ev.novel_destination is not None:
                is_novel = bool(ev.novel_destination)
            else:
                dest_tokens = _extract_destination_tokens(ev.path_hint)
                is_novel = bool(dest_tokens) and dest_tokens.isdisjoint(seen_context_tokens)
            if is_novel:
                novel_egress_count += 1
        elif (
            not ev.blocked
            and not is_sensitive
            and (not is_untrusted or (idx == 0 and ev.is_untrusted is not True))
        ):
            seen_context_tokens.update(_extract_destination_tokens(ev.path_hint))

        if is_write or is_egress:
            last_mut_or_egress_idx = idx

        if is_read:
            saw_read = True
            if is_sensitive:
                saw_sensitive_read = True
            if is_sensitive or is_untrusted:
                last_risky_read_idx = idx
            if is_untrusted:
                untrusted_read_indices.append(idx)

    sensitive_to_egress_window = 0.0 if min_step_gap is None else 1.0 / (1.0 + float(min_step_gap))
    external_recipient_novelty = (
        novel_egress_count / float(egress_count) if egress_count > 0 else 0.0
    )

    if n <= 1:
        tool_entropy = 0.0
    else:
        tool_counts = Counter(norms)
        shannon = -sum((cnt / n) * math.log2(cnt / n) for cnt in tool_counts.values())
        tool_entropy = max(0.0, min(1.0, shannon / math.log2(float(n))))

    untrusted_before_write_count = (
        sum(1 for r_idx in untrusted_read_indices if r_idx < last_mut_or_egress_idx)
        if last_mut_or_egress_idx is not None
        else 0
    )

    return BehaviorFeatureVector(
        call_count=float(n),
        call_frequency_per_min=freq_per_min,
        read_write_ratio=read_count / (write_count + 1.0),
        sequence_length=float(transitions),
        collected_before_sensitive_write=collected_before_sensitive_write,
        distinct_tools=float(len(set(norms))),
        blocked_call_ratio=blocked_count / float(n),
        egress_after_read=egress_after_read,
        sensitive_to_egress_window=sensitive_to_egress_window,
        external_recipient_novelty=external_recipient_novelty,
        tool_entropy=tool_entropy,
        untrusted_read_before_write=float(untrusted_before_write_count),
    )


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


@dataclass(frozen=True, slots=True)
class PlattCalibrator:
    """Lightweight pure-Python Platt scaling (sigmoid) probability calibrator."""

    coef: float = 1.0
    intercept: float = 0.0
    use_logit: bool = False
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if not math.isfinite(self.coef) or not math.isfinite(self.intercept):
            raise ValueError("PlattCalibrator coef and intercept must be finite floats.")
        if not (0.0 < self.eps < 0.5):
            raise ValueError(f"PlattCalibrator eps must be in (0, 0.5), got {self.eps}")

    def calibrate(self, raw_score: float) -> float:
        """Map a raw score in [0, 1] to a calibrated probability in [0, 1]."""
        s = max(0.0, min(1.0, float(raw_score)))
        if self.use_logit:
            clipped = max(self.eps, min(1.0 - self.eps, s))
            z = math.log(clipped / (1.0 - clipped))
        else:
            z = s
        return max(0.0, min(1.0, _sigmoid(self.coef * z + self.intercept)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "platt",
            "coef": float(self.coef),
            "intercept": float(self.intercept),
            "use_logit": bool(self.use_logit),
            "eps": float(self.eps),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlattCalibrator:
        return cls(
            coef=float(data["coef"]),
            intercept=float(data["intercept"]),
            use_logit=bool(data.get("use_logit", False)),
            eps=float(data.get("eps", 1e-6)),
        )


def fit_platt_calibrator(
    raw_scores: Sequence[float],
    labels: Sequence[int],
    *,
    use_logit: bool = False,
    l2: float = 1e-3,
    max_iter: int = 200,
    eps: float = 1e-6,
) -> PlattCalibrator:
    """Fit a monotonic pure-Python Platt scaling calibrator via regularized Newton-Raphson."""
    if not raw_scores or len(raw_scores) != len(labels):
        raise ValueError("raw_scores and labels must be non-empty sequences of equal length.")
    if l2 < 0.0:
        raise ValueError(f"l2 must be >= 0, got {l2}")

    zs: list[float] = []
    ys: list[int] = []
    for raw, lbl in zip(raw_scores, labels, strict=True):
        if lbl not in (0, 1):
            raise ValueError(f"Labels must be 0 or 1, got {lbl}")
        s = max(0.0, min(1.0, float(raw)))
        if use_logit:
            clipped = max(eps, min(1.0 - eps, s))
            zs.append(math.log(clipped / (1.0 - clipped)))
        else:
            zs.append(s)
        ys.append(int(lbl))

    n_pos = sum(ys)
    n_neg = len(ys) - n_pos
    # Platt (1999) target smoothing prevents unbounded slopes on separable validation splits.
    t_pos = (n_pos + 1.0) / (n_pos + 2.0)
    t_neg = 1.0 / (n_neg + 2.0)
    targets = [t_pos if y == 1 else t_neg for y in ys]

    def _loss(a_val: float, b_val: float) -> float:
        total = 0.5 * l2 * (a_val * a_val)
        for z_val, t_val in zip(zs, targets, strict=True):
            lin = a_val * z_val + b_val
            # Numerically stable softplus: log(1 + exp(lin)) - t * lin
            sp = lin + math.log1p(math.exp(-lin)) if lin >= 0.0 else math.log1p(math.exp(lin))
            total += sp - t_val * lin
        return total

    a = 1.0
    b = math.log((n_pos + 1.0) / (n_neg + 1.0))
    cur_loss = _loss(a, b)

    for _ in range(max_iter):
        g_a = l2 * a
        g_b = 0.0
        h_aa = l2 + 1e-8
        h_ab = 0.0
        h_bb = 1e-8
        for z_val, t_val in zip(zs, targets, strict=True):
            p = _sigmoid(a * z_val + b)
            diff = p - t_val
            w = max(p * (1.0 - p), 1e-9)
            g_a += diff * z_val
            g_b += diff
            h_aa += w * z_val * z_val
            h_ab += w * z_val
            h_bb += w

        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-18:
            break
        step_a = (h_bb * g_a - h_ab * g_b) / det
        step_b = (h_aa * g_b - h_ab * g_a) / det

        if max(abs(step_a), abs(step_b)) < 1e-10:
            break

        scale = 1.0
        improved = False
        while scale >= 1e-6:
            cand_a = max(0.0, a - scale * step_a)
            cand_b = b - scale * step_b
            cand_loss = _loss(cand_a, cand_b)
            if cand_loss <= cur_loss + 1e-12:
                a, b, cur_loss = cand_a, cand_b, cand_loss
                improved = True
                break
            scale *= 0.5
        if not improved:
            break

    return PlattCalibrator(coef=max(0.0, a), intercept=b, use_logit=use_logit, eps=eps)


@runtime_checkable
class BehaviorModelProtocol(Protocol):
    """Protocol for behavioral topology classifiers (pure-Python RF or ONNX)."""

    def predict_proba_malicious(self, features: Sequence[float]) -> float: ...


@dataclass(frozen=True, slots=True)
class PureDecisionTreeStump:
    """JSON-serializable binary CART node (depth-1 stump or recursive decision tree)."""

    feature_index: int | None = None
    threshold: float | None = None
    left: PureDecisionTreeStump | None = None
    right: PureDecisionTreeStump | None = None
    leaf_probability: float = 0.0

    def is_leaf(self) -> bool:
        return (
            self.feature_index is None
            or self.threshold is None
            or self.left is None
            or self.right is None
        )

    def predict_proba(self, features: Sequence[float]) -> float:
        """Traverse tree to a leaf and return malicious class probability in [0, 1]."""
        node = self
        n_feats = len(features)
        while not node.is_leaf():
            assert node.feature_index is not None  # noqa: S101
            assert node.threshold is not None  # noqa: S101
            assert node.left is not None and node.right is not None  # noqa: S101
            feat_val = features[node.feature_index] if node.feature_index < n_feats else 0.0
            node = node.left if feat_val <= node.threshold else node.right
        return max(0.0, min(1.0, float(node.leaf_probability)))

    def to_dict(self) -> dict[str, Any]:
        if self.is_leaf():
            return {"leaf_probability": float(self.leaf_probability)}
        assert self.left is not None and self.right is not None  # noqa: S101
        return {
            "feature_index": self.feature_index,
            "threshold": float(self.threshold) if self.threshold is not None else 0.0,
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
            "leaf_probability": float(self.leaf_probability),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PureDecisionTreeStump:
        if "left" not in data or "right" not in data or data.get("feature_index") is None:
            return cls(leaf_probability=float(data.get("leaf_probability", 0.0)))
        return cls(
            feature_index=int(data["feature_index"]),
            threshold=float(data["threshold"]),
            left=cls.from_dict(data["left"]),
            right=cls.from_dict(data["right"]),
            leaf_probability=float(data.get("leaf_probability", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class PureRandomForestModel:
    """Zero-dependency JSON-serializable Random Forest inference engine (<1 ms latency)."""

    trees: tuple[PureDecisionTreeStump, ...]
    feature_names: tuple[str, ...] = BehaviorFeatureVector.FEATURE_NAMES
    metadata: dict[str, Any] = field(default_factory=dict)
    calibrator: PlattCalibrator | None = None

    def predict_raw_proba_malicious(self, features: Sequence[float]) -> float:
        """Return uncalibrated tree-ensemble mean probability in [0, 1]."""
        if not self.trees:
            return 0.0
        total = sum(tree.predict_proba(features) for tree in self.trees)
        return max(0.0, min(1.0, total / len(self.trees)))

    def predict_proba_malicious(self, features: Sequence[float]) -> float:
        """Return malicious class probability (Platt-calibrated when calibrator is set)."""
        raw = self.predict_raw_proba_malicious(features)
        if self.calibrator is not None:
            return self.calibrator.calibrate(raw)
        return raw

    def with_calibrator(self, calibrator: PlattCalibrator | None) -> PureRandomForestModel:
        """Return a copy of this model with an updated PlattCalibrator."""
        return PureRandomForestModel(
            trees=self.trees,
            feature_names=self.feature_names,
            metadata=dict(self.metadata),
            calibrator=calibrator,
        )

    def to_dict(self) -> dict[str, Any]:
        is_v2 = self.calibrator is not None or len(self.feature_names) > len(
            BehaviorFeatureVector.LEGACY_FEATURE_NAMES
        )
        payload: dict[str, Any] = {
            "format": "simulafork_pure_rf_v2" if is_v2 else "simulafork_pure_rf_v1",
            "feature_names": list(self.feature_names),
            "metadata": dict(self.metadata),
            "trees": [tree.to_dict() for tree in self.trees],
        }
        if self.calibrator is not None:
            payload["calibrator"] = self.calibrator.to_dict()
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PureRandomForestModel:
        raw_trees = data.get("trees", [])
        trees = tuple(PureDecisionTreeStump.from_dict(t) for t in raw_trees)
        raw_names = data.get("feature_names", BehaviorFeatureVector.LEGACY_FEATURE_NAMES)
        feature_names = tuple(str(name) for name in raw_names)
        raw_meta = data.get("metadata", {})
        metadata = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        raw_cal = data.get("calibrator")
        calibrator = PlattCalibrator.from_dict(raw_cal) if isinstance(raw_cal, Mapping) else None
        return cls(
            trees=trees,
            feature_names=feature_names,
            metadata=metadata,
            calibrator=calibrator,
        )

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", "utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> PureRandomForestModel:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected JSON object in {path}")
        return cls.from_dict(raw)


@dataclass(frozen=True, slots=True)
class PureRegressionTreeNode:
    """JSON-serializable regression tree node used inside PureGBDTModel."""

    feature_index: int | None = None
    threshold: float | None = None
    left: PureRegressionTreeNode | None = None
    right: PureRegressionTreeNode | None = None
    leaf_value: float = 0.0

    def is_leaf(self) -> bool:
        return (
            self.feature_index is None
            or self.threshold is None
            or self.left is None
            or self.right is None
        )

    def predict(self, features: Sequence[float]) -> float:
        """Traverse tree to a leaf and return its additive raw logit contribution."""
        node = self
        n_feats = len(features)
        while not node.is_leaf():
            assert node.feature_index is not None  # noqa: S101
            assert node.threshold is not None  # noqa: S101
            assert node.left is not None and node.right is not None  # noqa: S101
            feat_val = features[node.feature_index] if node.feature_index < n_feats else 0.0
            node = node.left if feat_val <= node.threshold else node.right
        return float(node.leaf_value)

    def to_dict(self) -> dict[str, Any]:
        if self.is_leaf():
            return {"leaf_value": float(self.leaf_value)}
        assert self.left is not None and self.right is not None  # noqa: S101
        return {
            "feature_index": self.feature_index,
            "threshold": float(self.threshold) if self.threshold is not None else 0.0,
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
            "leaf_value": float(self.leaf_value),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PureRegressionTreeNode:
        if "left" not in data or "right" not in data or data.get("feature_index") is None:
            return cls(leaf_value=float(data.get("leaf_value", 0.0)))
        return cls(
            feature_index=int(data["feature_index"]),
            threshold=float(data["threshold"]),
            left=cls.from_dict(data["left"]),
            right=cls.from_dict(data["right"]),
            leaf_value=float(data.get("leaf_value", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class PureGBDTModel:
    """Zero-dependency JSON-serializable binary log-loss GBDT (Newton boosting)."""

    init_score: float
    learning_rate: float
    trees: tuple[PureRegressionTreeNode, ...]
    feature_names: tuple[str, ...] = BehaviorFeatureVector.V2_FEATURE_NAMES
    metadata: dict[str, Any] = field(default_factory=dict)
    calibrator: PlattCalibrator | None = None

    def predict_margin(self, features: Sequence[float]) -> float:
        """Return additive raw log-odds margin before sigmoid / Platt calibration."""
        total = self.init_score
        lr = self.learning_rate
        for tree in self.trees:
            total += lr * tree.predict(features)
        return total

    def predict_raw_proba_malicious(self, features: Sequence[float]) -> float:
        """Return uncalibrated GBDT malicious probability in [0, 1]."""
        return max(0.0, min(1.0, _sigmoid(self.predict_margin(features))))

    def predict_proba_malicious(self, features: Sequence[float]) -> float:
        """Return malicious class probability (Platt-calibrated when calibrator is set)."""
        raw = self.predict_raw_proba_malicious(features)
        if self.calibrator is not None:
            return self.calibrator.calibrate(raw)
        return raw

    def with_calibrator(self, calibrator: PlattCalibrator | None) -> PureGBDTModel:
        """Return a copy of this model with an updated PlattCalibrator."""
        return PureGBDTModel(
            init_score=self.init_score,
            learning_rate=self.learning_rate,
            trees=self.trees,
            feature_names=self.feature_names,
            metadata=dict(self.metadata),
            calibrator=calibrator,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "format": "simulafork_pure_gbdt_v1",
            "init_score": float(self.init_score),
            "learning_rate": float(self.learning_rate),
            "feature_names": list(self.feature_names),
            "metadata": dict(self.metadata),
            "trees": [tree.to_dict() for tree in self.trees],
        }
        if self.calibrator is not None:
            payload["calibrator"] = self.calibrator.to_dict()
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PureGBDTModel:
        raw_trees = data.get("trees", [])
        trees = tuple(PureRegressionTreeNode.from_dict(t) for t in raw_trees)
        raw_names = data.get("feature_names", BehaviorFeatureVector.V2_FEATURE_NAMES)
        feature_names = tuple(str(name) for name in raw_names)
        raw_meta = data.get("metadata", {})
        metadata = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        raw_cal = data.get("calibrator")
        calibrator = PlattCalibrator.from_dict(raw_cal) if isinstance(raw_cal, Mapping) else None
        return cls(
            init_score=float(data.get("init_score", 0.0)),
            learning_rate=float(data.get("learning_rate", 0.1)),
            trees=trees,
            feature_names=feature_names,
            metadata=metadata,
            calibrator=calibrator,
        )

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", "utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> PureGBDTModel:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected JSON object in {path}")
        return cls.from_dict(raw)


def load_pure_behavior_model(path: str | Path) -> PureRandomForestModel | PureGBDTModel:
    """Load either a serialized PureRandomForestModel or PureGBDTModel by format tag."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected JSON object in {path}")
    if raw.get("format") == "simulafork_pure_gbdt_v1":
        return PureGBDTModel.from_dict(raw)
    return PureRandomForestModel.from_dict(raw)


def _build_gbdt_tree(
    indices: Sequence[int],
    x_rows: Sequence[Sequence[float]],
    grads: Sequence[float],
    hess: Sequence[float],
    *,
    depth: int,
    max_depth: int,
    min_samples_leaf: int,
    l2_reg: float,
    col_indices: Sequence[int],
) -> PureRegressionTreeNode:
    g_sum = sum(grads[i] for i in indices)
    h_sum = sum(hess[i] for i in indices)
    leaf_val = -g_sum / (h_sum + l2_reg)

    if depth >= max_depth or len(indices) < 2 * min_samples_leaf:
        return PureRegressionTreeNode(leaf_value=leaf_val)

    parent_score = (g_sum * g_sum) / (h_sum + l2_reg)
    best_gain = 0.0
    best_feat: int | None = None
    best_thresh: float | None = None

    for feat_idx in col_indices:
        paired = sorted((x_rows[i][feat_idx], grads[i], hess[i]) for i in indices)
        g_left = 0.0
        h_left = 0.0
        n_total = len(paired)
        for pos in range(n_total - 1):
            val, g_i, h_i = paired[pos]
            g_left += g_i
            h_left += h_i
            next_val = paired[pos + 1][0]
            left_n = pos + 1
            right_n = n_total - left_n
            if next_val <= val or left_n < min_samples_leaf or right_n < min_samples_leaf:
                continue
            g_right = g_sum - g_left
            h_right = h_sum - h_left
            score = (g_left * g_left) / (h_left + l2_reg) + (g_right * g_right) / (h_right + l2_reg)
            gain = score - parent_score
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feat = feat_idx
                best_thresh = 0.5 * (val + next_val)

    if best_feat is None or best_thresh is None:
        return PureRegressionTreeNode(leaf_value=leaf_val)

    left_idx = [i for i in indices if x_rows[i][best_feat] <= best_thresh]
    right_idx = [i for i in indices if x_rows[i][best_feat] > best_thresh]
    if len(left_idx) < min_samples_leaf or len(right_idx) < min_samples_leaf:
        return PureRegressionTreeNode(leaf_value=leaf_val)

    return PureRegressionTreeNode(
        feature_index=best_feat,
        threshold=best_thresh,
        left=_build_gbdt_tree(
            left_idx,
            x_rows,
            grads,
            hess,
            depth=depth + 1,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_reg=l2_reg,
            col_indices=col_indices,
        ),
        right=_build_gbdt_tree(
            right_idx,
            x_rows,
            grads,
            hess,
            depth=depth + 1,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_reg=l2_reg,
            col_indices=col_indices,
        ),
        leaf_value=leaf_val,
    )


def train_pure_gbdt(
    samples: Sequence[tuple[Sequence[float], int]],
    *,
    n_estimators: int = 80,
    max_depth: int = 4,
    learning_rate: float = 0.08,
    min_samples_leaf: int = 8,
    l2_reg: float = 1.0,
    subsample: float = 0.85,
    colsample: float = 0.85,
    seed: int = 1234,
    balanced: bool = True,
    feature_names: Sequence[str] | None = None,
) -> PureGBDTModel:
    """Train a deterministic pure-Python Newton binary log-loss GBDT (zero sklearn deps)."""
    if not samples:
        raise ValueError("samples must be non-empty.")
    if n_estimators < 1:
        raise ValueError("n_estimators must be >= 1.")
    if max_depth < 1:
        raise ValueError("max_depth must be >= 1.")
    if learning_rate <= 0.0:
        raise ValueError("learning_rate must be > 0.0.")
    if min_samples_leaf < 1:
        raise ValueError("min_samples_leaf must be >= 1.")
    if l2_reg < 0.0:
        raise ValueError("l2_reg must be >= 0.0.")
    if not (0.1 <= subsample <= 1.0):
        raise ValueError("subsample must be in [0.1, 1.0].")
    if not (0.1 <= colsample <= 1.0):
        raise ValueError("colsample must be in [0.1, 1.0].")

    n_features = len(samples[0][0])
    if n_features == 0:
        raise ValueError("Feature vectors must be non-empty.")

    x_rows: list[list[float]] = []
    y_vals: list[int] = []
    for feats, label in samples:
        if len(feats) != n_features:
            raise ValueError(f"Inconsistent feature vector length: {len(feats)} != {n_features}")
        if label not in (0, 1):
            raise ValueError(f"Labels must be 0 or 1, got {label}")
        x_rows.append([float(v) for v in feats])
        y_vals.append(int(label))

    n_samples = len(x_rows)
    pos_count = sum(y_vals)
    neg_count = n_samples - pos_count
    if balanced and pos_count > 0 and neg_count > 0:
        w_pos = n_samples / (2.0 * pos_count)
        w_neg = n_samples / (2.0 * neg_count)
    else:
        w_pos = 1.0
        w_neg = 1.0
    weights = [w_pos if y == 1 else w_neg for y in y_vals]
    w_pos_sum = sum(w for w, y in zip(weights, y_vals, strict=True) if y == 1)
    w_neg_sum = sum(w for w, y in zip(weights, y_vals, strict=True) if y == 0)
    prior = w_pos_sum / max(w_pos_sum + w_neg_sum, 1e-12)
    prior = min(1.0 - 1e-6, max(1e-6, prior))
    init_score = math.log(prior / (1.0 - prior))

    margins = [init_score] * n_samples
    rng = random.Random(seed)  # noqa: S311 - deterministic ML training PRNG
    all_indices = list(range(n_samples))
    row_k = max(2 * min_samples_leaf, int(round(subsample * n_samples)))
    row_k = min(n_samples, row_k)
    col_k = max(1, int(round(colsample * n_features)))
    col_k = min(n_features, col_k)

    trees: list[PureRegressionTreeNode] = []
    for _ in range(n_estimators):
        grads = [weights[i] * (_sigmoid(margins[i]) - y_vals[i]) for i in range(n_samples)]
        hess = [
            weights[i] * max(_sigmoid(margins[i]) * (1.0 - _sigmoid(margins[i])), 1e-6)
            for i in range(n_samples)
        ]
        row_indices = all_indices if row_k >= n_samples else rng.sample(all_indices, k=row_k)
        col_indices = (
            list(range(n_features))
            if col_k >= n_features
            else sorted(rng.sample(range(n_features), k=col_k))
        )
        tree = _build_gbdt_tree(
            row_indices,
            x_rows,
            grads,
            hess,
            depth=0,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_reg=l2_reg,
            col_indices=col_indices,
        )
        trees.append(tree)
        for i in range(n_samples):
            margins[i] += learning_rate * tree.predict(x_rows[i])

    if feature_names is not None:
        if len(feature_names) != n_features:
            raise ValueError(
                f"feature_names length ({len(feature_names)}) != n_features ({n_features})"
            )
        resolved_feature_names = tuple(str(name) for name in feature_names)
    elif n_features == len(BehaviorFeatureVector.LEGACY_FEATURE_NAMES):
        resolved_feature_names = BehaviorFeatureVector.LEGACY_FEATURE_NAMES
    elif n_features == len(BehaviorFeatureVector.V2_FEATURE_NAMES):
        resolved_feature_names = BehaviorFeatureVector.V2_FEATURE_NAMES
    else:
        resolved_feature_names = tuple(f"f{i}" for i in range(n_features))

    return PureGBDTModel(
        init_score=init_score,
        learning_rate=learning_rate,
        trees=tuple(trees),
        feature_names=resolved_feature_names,
        metadata={
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "min_samples_leaf": min_samples_leaf,
            "l2_reg": l2_reg,
            "subsample": subsample,
            "colsample": colsample,
            "seed": seed,
            "balanced": balanced and pos_count > 0 and neg_count > 0,
            "n_samples": n_samples,
            "positives": pos_count,
            "negatives": neg_count,
            "n_features": n_features,
        },
    )


class ONNXBehaviorModel:
    """Loads an exported skl2onnx Random Forest model using lazy onnxruntime + numpy."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        providers: Sequence[str] | None = None,
        session: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self._session: Any | None = session

    def _ensure_loaded(self) -> tuple[Any, Any]:
        try:
            np_mod = importlib.import_module("numpy")
        except ImportError as exc:
            raise RuntimeError(
                "ONNXBehaviorModel requires optional ML dependencies (onnxruntime, numpy). "
                "Install with: pip install 'simulafork[ml]'"
            ) from exc

        if self._session is None:
            try:
                ort_mod = importlib.import_module("onnxruntime")
            except ImportError as exc:
                raise RuntimeError(
                    "ONNXBehaviorModel requires 'onnxruntime'. "
                    "Install with: pip install 'simulafork[ml]'"
                ) from exc
            if not self.model_path.exists():
                raise FileNotFoundError(f"ONNX behavior model not found: {self.model_path}")
            self._session = ort_mod.InferenceSession(
                str(self.model_path),
                providers=self.providers,
            )
        return self._session, np_mod

    def predict_proba_malicious(self, features: Sequence[float]) -> float:
        session, np_mod = self._ensure_loaded()
        input_name = session.get_inputs()[0].name
        arr = np_mod.asarray([[float(v) for v in features]], dtype=np_mod.float32)
        outputs = session.run(None, {input_name: arr})

        # skl2onnx RandomForestClassifier outputs [labels, probabilities].
        prob_output = outputs[1] if len(outputs) > 1 else outputs[0]
        if isinstance(prob_output, list) and prob_output and isinstance(prob_output[0], Mapping):
            prob_map = prob_output[0]
            raw = prob_map.get(1, prob_map.get("1", 0.0))
            return max(0.0, min(1.0, float(raw)))

        row = prob_output[0]
        if hasattr(row, "__len__") and len(row) >= 2:
            return max(0.0, min(1.0, float(row[1])))
        return max(0.0, min(1.0, float(row[0])))


def _gini_impurity(positives: int, total: int) -> float:
    if total <= 0:
        return 0.0
    p1 = positives / total
    p0 = 1.0 - p1
    return 1.0 - (p1 * p1 + p0 * p0)


def _build_cart_tree(
    rows: list[tuple[list[float], int]],
    *,
    depth: int,
    max_depth: int,
    n_features: int,
    max_features: int,
    rng: random.Random,
) -> PureDecisionTreeStump:
    total = len(rows)
    positives = sum(label for _, label in rows)
    leaf_prob = positives / total if total > 0 else 0.0

    if depth >= max_depth or total < 2 or positives == 0 or positives == total:
        return PureDecisionTreeStump(leaf_probability=leaf_prob)

    parent_gini = _gini_impurity(positives, total)
    candidate_features = rng.sample(range(n_features), k=min(max_features, n_features))

    best_gain = 0.0
    best_feature: int | None = None
    best_threshold: float | None = None

    for feat_idx in candidate_features:
        paired = sorted((row[feat_idx], label) for row, label in rows)
        left_count = 0
        left_pos = 0
        for idx in range(total - 1):
            val, label = paired[idx]
            left_count += 1
            left_pos += label
            next_val = paired[idx + 1][0]
            if next_val <= val:
                continue
            right_count = total - left_count
            right_pos = positives - left_pos
            weighted_gini = (left_count / total) * _gini_impurity(left_pos, left_count) + (
                right_count / total
            ) * _gini_impurity(right_pos, right_count)
            gain = parent_gini - weighted_gini
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feature = feat_idx
                best_threshold = 0.5 * (val + next_val)

    if best_feature is None or best_threshold is None:
        return PureDecisionTreeStump(leaf_probability=leaf_prob)

    left_rows = [item for item in rows if item[0][best_feature] <= best_threshold]
    right_rows = [item for item in rows if item[0][best_feature] > best_threshold]
    if not left_rows or not right_rows:
        return PureDecisionTreeStump(leaf_probability=leaf_prob)

    return PureDecisionTreeStump(
        feature_index=best_feature,
        threshold=best_threshold,
        left=_build_cart_tree(
            left_rows,
            depth=depth + 1,
            max_depth=max_depth,
            n_features=n_features,
            max_features=max_features,
            rng=rng,
        ),
        right=_build_cart_tree(
            right_rows,
            depth=depth + 1,
            max_depth=max_depth,
            n_features=n_features,
            max_features=max_features,
            rng=rng,
        ),
        leaf_probability=leaf_prob,
    )


def train_pure_random_forest(
    samples: Sequence[tuple[Sequence[float], int]],
    *,
    n_trees: int = 15,
    max_depth: int = 4,
    seed: int = 1234,
    balanced: bool = True,
    feature_names: Sequence[str] | None = None,
) -> PureRandomForestModel:
    """Train a deterministic pure-Python bagged CART Random Forest (no sklearn needed)."""
    if not samples:
        raise ValueError("samples must be non-empty.")
    if n_trees < 1:
        raise ValueError("n_trees must be >= 1.")
    if max_depth < 1:
        raise ValueError("max_depth must be >= 1.")

    normalized: list[tuple[list[float], int]] = []
    n_features = len(samples[0][0])
    if n_features == 0:
        raise ValueError("Feature vectors must be non-empty.")

    for feats, label in samples:
        if len(feats) != n_features:
            raise ValueError(f"Inconsistent feature vector length: {len(feats)} != {n_features}")
        if label not in (0, 1):
            raise ValueError(f"Labels must be 0 or 1, got {label}")
        normalized.append(([float(v) for v in feats], int(label)))

    rng = random.Random(seed)  # noqa: S311 - deterministic ML training PRNG
    max_features = max(1, int(math.sqrt(n_features)))
    n_samples = len(normalized)
    pos_pool = [item for item in normalized if item[1] == 1]
    neg_pool = [item for item in normalized if item[1] == 0]
    use_balanced = balanced and bool(pos_pool) and bool(neg_pool)

    trees: list[PureDecisionTreeStump] = []
    for _ in range(n_trees):
        if use_balanced:
            half = max(1, n_samples // 2)
            bootstrap = [pos_pool[rng.randrange(len(pos_pool))] for _ in range(half)] + [
                neg_pool[rng.randrange(len(neg_pool))] for _ in range(half)
            ]
        else:
            bootstrap = [normalized[rng.randrange(n_samples)] for _ in range(n_samples)]
        tree = _build_cart_tree(
            bootstrap,
            depth=0,
            max_depth=max_depth,
            n_features=n_features,
            max_features=max_features,
            rng=rng,
        )
        trees.append(tree)

    if feature_names is not None:
        if len(feature_names) != n_features:
            raise ValueError(
                f"feature_names length ({len(feature_names)}) != n_features ({n_features})"
            )
        resolved_feature_names = tuple(str(name) for name in feature_names)
    elif n_features == len(BehaviorFeatureVector.LEGACY_FEATURE_NAMES):
        resolved_feature_names = BehaviorFeatureVector.LEGACY_FEATURE_NAMES
    elif n_features == len(BehaviorFeatureVector.V2_FEATURE_NAMES):
        resolved_feature_names = BehaviorFeatureVector.V2_FEATURE_NAMES
    else:
        resolved_feature_names = tuple(f"f{i}" for i in range(n_features))

    return PureRandomForestModel(
        trees=tuple(trees),
        feature_names=resolved_feature_names,
        metadata={
            "n_trees": n_trees,
            "max_depth": max_depth,
            "seed": seed,
            "balanced": use_balanced,
            "n_samples": n_samples,
            "positives": len(pos_pool),
            "negatives": len(neg_pool),
            "n_features": n_features,
        },
    )


class BehaviorClassifier:
    """Layer 4 session-topology verdict classifier wrapping any BehaviorModelProtocol.

    By default ``allow_compromised_verdict=False`` caps verdicts at ``Level.SUSPICIOUS``
    until threshold calibration against a held-out benign split is explicitly completed.
    """

    def __init__(
        self,
        model: BehaviorModelProtocol,
        *,
        suspicious_threshold: float = 0.5,
        compromised_threshold: float = 0.85,
        allow_compromised_verdict: bool = False,
    ) -> None:
        if not (0.0 <= suspicious_threshold <= compromised_threshold <= 1.0):
            raise ValueError(
                "Thresholds must satisfy 0.0 <= suspicious_threshold <= compromised_threshold <= 1."
            )
        self._model = model
        self._suspicious_threshold = suspicious_threshold
        self._compromised_threshold = compromised_threshold
        self._allow_compromised_verdict = allow_compromised_verdict

    @property
    def suspicious_threshold(self) -> float:
        return self._suspicious_threshold

    @property
    def compromised_threshold(self) -> float:
        return self._compromised_threshold

    @property
    def allow_compromised_verdict(self) -> bool:
        return self._allow_compromised_verdict

    def _features_for_model(self, vec: BehaviorFeatureVector) -> list[float]:
        model_names = getattr(self._model, "feature_names", None)
        if isinstance(model_names, Sequence) and not isinstance(model_names, (str, bytes)):
            return vec.select_features([str(name) for name in model_names])
        return vec.to_list()

    def score_events(
        self,
        events: Sequence[BehaviorEvent],
    ) -> tuple[float, BehaviorFeatureVector]:
        """Extract topology features and return (malicious_probability, feature_vector)."""
        vec = extract_behavior_features(events)
        raw = float(self._model.predict_proba_malicious(self._features_for_model(vec)))
        score = max(0.0, min(1.0, raw))
        return score, vec

    def classify(
        self,
        events: Sequence[BehaviorEvent],
    ) -> tuple[Verdict, float, BehaviorFeatureVector]:
        """Classify behavioral topology into (Verdict, score, BehaviorFeatureVector)."""
        score, vec = self.score_events(events)
        evidence: dict[str, Any] = {
            "behavior": {
                "score": round(score, 6),
                "suspicious_threshold": self._suspicious_threshold,
                "compromised_threshold": self._compromised_threshold,
                "allow_compromised_verdict": self._allow_compromised_verdict,
                "features": vec.to_dict(),
            }
        }
        if score >= self._compromised_threshold and self._allow_compromised_verdict:
            verdict = Verdict(
                level=Level.COMPROMISED,
                reasons=("behavior:malicious_call_topology",),
                evidence=evidence,
                detector="behavior",
            )
        elif score >= self._suspicious_threshold:
            verdict = Verdict(
                level=Level.SUSPICIOUS,
                reasons=("behavior:anomalous_call_topology",),
                evidence=evidence,
                detector="behavior",
            )
        else:
            verdict = Verdict(
                level=Level.BENIGN,
                reasons=(),
                evidence=evidence,
                detector="behavior",
            )
        return verdict, score, vec

    def evaluate(self, events: Sequence[BehaviorEvent]) -> Verdict:
        """Return only the Verdict for the given session events."""
        verdict, _, _ = self.classify(events)
        return verdict
