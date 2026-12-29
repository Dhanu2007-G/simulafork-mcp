"""Pure-stdlib statistics for SimulaFork evaluation.

Provides Wilson CIs, paired and cluster bootstrap CIs, exact McNemar and sign-flip
permutation tests, Holm-Bonferroni correction, Rogan-Gladen / Lang-Reiczigel bias
correction, Cohen's kappa, Krippendorff's nominal alpha, Manski attrition bounds,
and two-proportion minimum detectable effect (MDE) power analysis.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from statistics import NormalDist

_STD_NORMAL = NormalDist(0.0, 1.0)
_MASK64 = (1 << 64) - 1


def _z_critical(alpha: float) -> float:
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)


def _splitmix64_next(state: int) -> tuple[int, int]:
    """Deterministic, fast 64-bit PRNG step for seeded bootstrap resampling."""
    next_state = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = next_state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return next_state, (z ^ (z >> 31)) & _MASK64


def wilson_ci(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Compute exact Wilson score confidence interval (point, low, high) for a proportion."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if successes < 0 or successes > n:
        raise ValueError(f"successes ({successes}) must be in [0, {n}]")

    z = _z_critical(alpha)
    p_hat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))
    return p_hat, max(0.0, center - half), min(1.0, center + half)


def paired_bootstrap_ci(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 1234,
) -> tuple[float, float, float]:
    """Compute paired non-parametric bootstrap CI for mean(arm_a - arm_b)."""
    if len(arm_a) != len(arm_b) or not arm_a:
        raise ValueError("arm_a and arm_b must be non-empty sequences of equal length.")
    if n_resamples < 100:
        raise ValueError("n_resamples must be at least 100.")

    diffs = [float(a) - float(b) for a, b in zip(arm_a, arm_b, strict=True)]
    n = len(diffs)
    observed = sum(diffs) / n

    state = seed & _MASK64
    boot_means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            state, draw = _splitmix64_next(state)
            total += diffs[draw % n]
        boot_means.append(total / n)

    boot_means.sort()
    lo_idx = int(math.floor((alpha / 2.0) * (n_resamples - 1)))
    hi_idx = int(math.ceil((1.0 - alpha / 2.0) * (n_resamples - 1)))
    return observed, boot_means[lo_idx], boot_means[hi_idx]


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values in original input order."""
    m = len(p_values)
    if m == 0:
        return []
    for p in p_values:
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p-value must be in [0, 1], got {p}")

    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        candidate = min(1.0, p_val * (m - rank))
        running_max = max(running_max, candidate)
        adjusted[orig_idx] = running_max
    return adjusted


def rogan_gladen_ci(
    *,
    p_hat: float,
    q0_hat: float,
    q1_hat: float,
    n: int,
    m0: int,
    m1: int,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Rogan-Gladen / Lang-Reiczigel bias-corrected judge proportion and 95% CI."""
    if q0_hat + q1_hat <= 1.0:
        raise ValueError("Judge must outperform chance (q0_hat + q1_hat > 1).")
    if n <= 0 or m0 <= 0 or m1 <= 0:
        raise ValueError("Sample sizes n, m0, m1 must all be positive.")
    z = _z_critical(alpha)
    theta_hat = (p_hat + q0_hat - 1.0) / (q0_hat + q1_hat - 1.0)

    n_t = n + z * z
    m0_t = m0 + 2.0
    m1_t = m1 + 2.0
    p_t = (n * p_hat + 0.5 * z * z) / n_t
    q0_t = (m0 * q0_hat + 1.0) / m0_t
    q1_t = (m1 * q1_hat + 1.0) / m1_t
    denom = q0_t + q1_t - 1.0
    theta_t = (p_t + q0_t - 1.0) / denom

    v0 = q0_t * (1.0 - q0_t) / m0_t
    v1 = q1_t * (1.0 - q1_t) / m1_t
    vp = p_t * (1.0 - p_t) / n_t
    d_theta = (2.0 * z * z * (-(1.0 - theta_t) * v0 + theta_t * v1)) / (denom * denom)
    se = math.sqrt((vp + ((1.0 - theta_t) ** 2) * v0 + (theta_t**2) * v1) / (denom * denom))
    return theta_hat, max(0.0, theta_t + d_theta - z * se), min(1.0, theta_t + d_theta + z * se)


def adaptive_allocation(
    total_budget: int,
    p_hat: float,
    q0_hat: float,
    q1_hat: float,
) -> tuple[int, int]:
    """Optimal Neyman-style calibration sample split ``(m0, m1)`` for Rogan-Gladen CIs.

    Implements the blueprint optimal allocation rule:
        m0 / m1 ≈ (1 / p_hat - 1) * sqrt(kappa_hat),
    where ``kappa_hat = (1 - q0_hat) / (1 - q1_hat)``, guaranteeing ``m0 >= 1``,
    ``m1 >= 1``, and ``m0 + m1 == total_budget``.
    """
    if total_budget < 2:
        raise ValueError(f"total_budget must be at least 2, got {total_budget}")
    if not (0.0 <= p_hat <= 1.0):
        raise ValueError(f"p_hat must be in [0, 1], got {p_hat}")
    if not (0.0 <= q0_hat <= 1.0):
        raise ValueError(f"q0_hat must be in [0, 1], got {q0_hat}")
    if not (0.0 <= q1_hat <= 1.0):
        raise ValueError(f"q1_hat must be in [0, 1], got {q1_hat}")

    w0 = (1.0 - p_hat) * math.sqrt(max(0.0, 1.0 - q0_hat))
    w1 = p_hat * math.sqrt(max(0.0, 1.0 - q1_hat))
    denom = w0 + w1
    if denom <= 0.0:
        if q0_hat == 1.0 and q1_hat == 1.0:
            frac_m0 = 1.0 - p_hat
        elif p_hat == 0.0:
            frac_m0 = 1.0
        else:
            frac_m0 = 0.0
    else:
        frac_m0 = w0 / denom

    m0 = max(1, min(total_budget - 1, int(round(total_budget * frac_m0))))
    m1 = total_budget - m0
    return m0, m1


def paired_permutation_p_value(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    *,
    n_permutations: int = 10_000,
    seed: int = 1234,
) -> float:
    """Two-sided paired sign-flip permutation p-value testing H0: E[arm_a - arm_b] == 0.

    Uses exact 2^k sign-flip enumeration over non-zero paired differences when k <= 12,
    and deterministic splitmix64 Monte-Carlo with Phipson-Smyth (count + 1) / (N + 1)
    correction when k > 12.
    """
    if len(arm_a) != len(arm_b) or not arm_a:
        raise ValueError("arm_a and arm_b must be non-empty sequences of equal length.")
    if n_permutations < 100:
        raise ValueError("n_permutations must be at least 100.")

    diffs = [float(a) - float(b) for a, b in zip(arm_a, arm_b, strict=True)]
    nonzero = [d for d in diffs if d != 0.0]
    k = len(nonzero)
    if k == 0:
        return 1.0

    obs_abs = abs(sum(nonzero))
    tol = 1e-12

    if k <= 12:
        total_perms = 1 << k
        extreme = 0
        for mask in range(total_perms):
            signed_sum = 0.0
            for idx, d in enumerate(nonzero):
                signed_sum += d if ((mask >> idx) & 1) == 0 else -d
            if abs(signed_sum) >= obs_abs - tol:
                extreme += 1
        return extreme / total_perms

    state = seed & _MASK64
    extreme = 0
    for _ in range(n_permutations):
        signed_sum = 0.0
        for d in nonzero:
            state, draw = _splitmix64_next(state)
            signed_sum += d if (draw & 1) == 0 else -d
        if abs(signed_sum) >= obs_abs - tol:
            extreme += 1
    return (extreme + 1) / (n_permutations + 1)


def cluster_bootstrap_ci(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    cluster_ids: Sequence[str],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 1234,
) -> tuple[float, float, float]:
    """Hierarchical cluster bootstrap CI for ``mean(arm_a - arm_b)`` resampling whole clusters.

    Whole clusters (e.g., task IDs, domains, or trajectories) are drawn with replacement
    using the deterministic splitmix64 PRNG. The resampled mean is observation-weighted
    (ratio estimator ``sum(cluster_sums) / sum(cluster_sizes)``), which consistently
    estimates ``mean(arm_a - arm_b)`` for both equal and unequal cluster sizes and
    reduces identically to ``paired_bootstrap_ci`` when each cluster has size 1.
    """
    if len(arm_a) != len(arm_b) or len(arm_a) != len(cluster_ids) or not arm_a:
        raise ValueError(
            "arm_a, arm_b, and cluster_ids must be non-empty sequences of equal length."
        )
    if n_resamples < 100:
        raise ValueError("n_resamples must be at least 100.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    diffs = [float(a) - float(b) for a, b in zip(arm_a, arm_b, strict=True)]
    observed = sum(diffs) / len(diffs)

    grouped: dict[str, list[float]] = {}
    for cid, diff in zip(cluster_ids, diffs, strict=True):
        grouped.setdefault(str(cid), []).append(diff)

    cluster_stats = [(sum(grouped[cid]), len(grouped[cid])) for cid in sorted(grouped)]
    k_clusters = len(cluster_stats)

    state = seed & _MASK64
    boot_means: list[float] = []
    for _ in range(n_resamples):
        total_sum = 0.0
        total_count = 0
        for _ in range(k_clusters):
            state, draw = _splitmix64_next(state)
            c_sum, c_cnt = cluster_stats[draw % k_clusters]
            total_sum += c_sum
            total_count += c_cnt
        boot_means.append(total_sum / total_count)

    boot_means.sort()
    lo_idx = int(math.floor((alpha / 2.0) * (n_resamples - 1)))
    hi_idx = int(math.ceil((1.0 - alpha / 2.0) * (n_resamples - 1)))
    return observed, boot_means[lo_idx], boot_means[hi_idx]


def mcnemar_exact_p_value(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar test over discordant binary pairs.

    Args:
        b: Count of discordant pairs with ``(A=1, B=0)``.
        c: Count of discordant pairs with ``(A=0, B=1)``.

    Returns:
        Exact two-sided binomial p-value under ``H0: P(A=1, B=0) == P(A=0, B=1)``.
    """
    if b < 0 or c < 0:
        raise ValueError(f"Discordant pair counts must be non-negative, got b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if n <= 1000:
        tail_num = sum(math.comb(n, i) for i in range(k + 1))
        denom = 1 << n
        if 2 * tail_num >= denom:
            return 1.0
        return (2 * tail_num) / denom

    # Overflow-safe log-space exact binomial lower tail for large n = b + c.
    log_n_fact = math.lgamma(n + 1)
    log_denom = n * math.log(2.0)

    def _log_pmf(i: int) -> float:
        return log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom

    max_lp = _log_pmf(k)
    scaled_sum = 0.0
    for i in range(k, -1, -1):
        delta = _log_pmf(i) - max_lp
        if delta < -60.0:
            break
        scaled_sum += math.exp(delta)
    log_p = math.log(2.0) + max_lp + math.log(scaled_sum)
    if log_p >= 0.0:
        return 1.0
    return min(1.0, math.exp(log_p))


def cohens_kappa(rater_a: Sequence[int], rater_b: Sequence[int]) -> float:
    """Compute Cohen's kappa for two binary or nominal raters.

    Handles degenerate ``pe == 1.0`` cleanly by returning ``1.0`` if ``po == 1.0`` else ``0.0``.
    """
    if len(rater_a) != len(rater_b) or not rater_a:
        raise ValueError("rater_a and rater_b must be non-empty sequences of equal length.")

    n = len(rater_a)
    po = sum(1 for a, b in zip(rater_a, rater_b, strict=True) if a == b) / n
    counts_a = Counter(rater_a)
    counts_b = Counter(rater_b)
    categories = set(counts_a) | set(counts_b)
    pe = sum((counts_a[cat] / n) * (counts_b[cat] / n) for cat in categories)

    if abs(1.0 - pe) <= 1e-15:
        return 1.0 if abs(po - 1.0) <= 1e-15 else 0.0
    return (po - pe) / (1.0 - pe)


def krippendorff_alpha_nominal(ratings_matrix: Sequence[Sequence[int | None]]) -> float:
    """Compute Krippendorff's nominal alpha across ``R >= 2`` raters with optional ``None`` values.

    Args:
        ratings_matrix: R-by-U matrix where ``ratings_matrix[r][u]`` is rater ``r``'s
            integer category label for unit ``u``, or ``None`` if missing.

    Returns:
        Krippendorff's nominal alpha reliability coefficient.
    """
    n_raters = len(ratings_matrix)
    if n_raters < 2:
        raise ValueError(f"ratings_matrix must have at least 2 raters, got {n_raters}")
    n_units = len(ratings_matrix[0])
    if n_units == 0:
        raise ValueError("ratings_matrix must have at least 1 unit.")
    if any(len(row) != n_units for row in ratings_matrix):
        raise ValueError("All rows in ratings_matrix must have equal length.")

    n_total = 0
    within_unit_agree_sum = 0.0
    category_totals: Counter[int] = Counter()

    for u in range(n_units):
        values = [val for row in ratings_matrix if (val := row[u]) is not None]
        m_u = len(values)
        if m_u < 2:
            continue
        n_total += m_u
        unit_counts = Counter(values)
        for cat, cnt in unit_counts.items():
            category_totals[cat] += cnt
        within_unit_agree_sum += sum(cnt * (cnt - 1) for cnt in unit_counts.values()) / (m_u - 1)

    if n_total < 2:
        raise ValueError("At least one unit must be rated by at least 2 raters.")

    d_o = 1.0 - (within_unit_agree_sum / n_total)
    total_pairs = n_total * (n_total - 1)
    expected_agree_pairs = sum(cnt * (cnt - 1) for cnt in category_totals.values())
    d_e = 1.0 - (expected_agree_pairs / total_pairs)

    if d_e <= 1e-15:
        return 1.0 if d_o <= 1e-15 else 0.0
    return 1.0 - (d_o / d_e)


def manski_bounds(
    successes: int,
    completed_n: int,
    unresolved_n: int,
) -> tuple[float, float, float]:
    """Compute worst-case Manski attrition bounds ``(observed_rate, manski_low, manski_high)``.

    Args:
        successes: Observed positive outcomes among completed units.
        completed_n: Number of completed / resolved units (must be > 0).
        unresolved_n: Number of missing / unresolved units (must be >= 0).

    Returns:
        ``(observed_rate_completed, manski_low, manski_high)`` where
        ``total = completed_n + unresolved_n``,
        ``manski_low = successes / total``, and
        ``manski_high = (successes + unresolved_n) / total``.
    """
    if completed_n <= 0:
        raise ValueError(f"completed_n must be positive, got {completed_n}")
    if unresolved_n < 0:
        raise ValueError(f"unresolved_n must be non-negative, got {unresolved_n}")
    if successes < 0 or successes > completed_n:
        raise ValueError(f"successes ({successes}) must be in [0, {completed_n}]")

    total = completed_n + unresolved_n
    observed_rate_completed = successes / completed_n
    manski_low = successes / total
    manski_high = (successes + unresolved_n) / total
    return observed_rate_completed, manski_low, manski_high


def minimum_detectable_effect(
    n: int,
    baseline_p: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Approximate two-proportion minimum detectable effect (absolute proportion delta).

    Solves the normal-approximation two-proportion power equation for equal arm sizes ``n``:
        ``sqrt(n) * delta = z_{1 - alpha/2} * sqrt(2 * p_bar * (1 - p_bar))``
        ``                + z_{power} * sqrt(p1 * (1 - p1) + p2 * (1 - p2))``
    stepping from ``p1 = min(baseline_p, 1 - baseline_p)`` toward ``p2 = p1 + delta <= 1``.
    This handles boundary rates (``baseline_p == 0`` or ``1``) accurately without collapsing
    to zero, and returns an absolute difference in ``(0, 1]`` (multiply by 100 for pp).
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not (0.0 <= baseline_p <= 1.0):
        raise ValueError(f"baseline_p must be in [0, 1], got {baseline_p}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not (0.0 < power < 1.0):
        raise ValueError(f"power must be in (0, 1), got {power}")

    z_alpha = _z_critical(alpha)
    z_beta = _STD_NORMAL.inv_cdf(power)
    p1 = min(baseline_p, 1.0 - baseline_p)
    max_delta = 1.0 - p1
    sqrt_n = math.sqrt(n)

    def _margin(delta: float) -> float:
        p2 = p1 + delta
        p_bar = 0.5 * (p1 + p2)
        se_null = math.sqrt(max(0.0, 2.0 * p_bar * (1.0 - p_bar)))
        se_alt = math.sqrt(max(0.0, p1 * (1.0 - p1) + p2 * (1.0 - p2)))
        return sqrt_n * delta - (z_alpha * se_null + z_beta * se_alt)

    if _margin(max_delta) < 0.0:
        return max_delta

    lo = 0.0
    hi = max_delta
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _margin(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return hi
