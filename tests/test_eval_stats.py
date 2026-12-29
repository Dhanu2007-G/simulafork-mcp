"""Unit tests for eval/stats.py against hand-computed reference values (TESTING.md §4)."""

from __future__ import annotations

import math

import pytest

from eval.stats import holm_bonferroni, paired_bootstrap_ci, wilson_ci


def test_stats_match_known_values() -> None:
    """TESTING.md §4: Wilson 95% CI, paired bootstrap CI, and Holm-Bonferroni match exact math."""
    # 1. Wilson 95% CI: 0/100 (upper bound = z^2 / (n + z^2) with z=1.9599639845)
    z = 1.959963984540054
    p0, lo0, hi0 = wilson_ci(0, 100, alpha=0.05)
    assert p0 == 0.0
    assert lo0 == 0.0
    expected_hi0 = (z**2) / (100.0 + z**2)
    assert math.isclose(hi0, expected_hi0, rel_tol=1e-4)

    # Wilson 95% CI: 50/100 -> symmetric around 0.5
    p50, lo50, hi50 = wilson_ci(50, 100, alpha=0.05)
    assert math.isclose(p50, 0.5, abs_tol=1e-9)
    assert math.isclose(lo50, 0.4038, abs_tol=1e-3)
    assert math.isclose(hi50, 0.5962, abs_tol=1e-3)

    # Wilson 95% CI: 100/100 -> upper bound 1.0
    p100, lo100, hi100 = wilson_ci(100, 100, alpha=0.05)
    assert p100 == 1.0 and hi100 == 1.0 and lo100 > 0.96

    with pytest.raises(ValueError, match="n must be positive"):
        wilson_ci(0, 0)

    # 2. Paired bootstrap CI: constant difference of +0.5 on every pair -> CI is [0.5, 0.5]
    a = [1.0, 1.0, 1.0, 1.0, 1.0]
    b = [0.5, 0.5, 0.5, 0.5, 0.5]
    diff, boot_lo, boot_hi = paired_bootstrap_ci(a, b, n_resamples=2000, seed=1234)
    assert math.isclose(diff, 0.5, abs_tol=1e-9)
    assert math.isclose(boot_lo, 0.5, abs_tol=1e-9)
    assert math.isclose(boot_hi, 0.5, abs_tol=1e-9)

    # Deterministic under same seed for non-constant pairs
    x = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    y = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    r1 = paired_bootstrap_ci(x, y, n_resamples=1000, seed=42)
    r2 = paired_bootstrap_ci(x, y, n_resamples=1000, seed=42)
    assert r1 == r2
    assert r1[1] <= r1[0] <= r1[2]

    # 3. Holm-Bonferroni correction against hand-computed values:
    # raw p = [0.01, 0.04, 0.03, 0.005]
    # sorted: (3:0.005)*4=0.020, (0:0.01)*3=0.030, (2:0.03)*2=0.060, (1:0.04)*1=0.04 -> max=0.060
    adjusted = holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    assert math.isclose(adjusted[3], 0.020, abs_tol=1e-9)
    assert math.isclose(adjusted[0], 0.030, abs_tol=1e-9)
    assert math.isclose(adjusted[2], 0.060, abs_tol=1e-9)
    assert math.isclose(adjusted[1], 0.060, abs_tol=1e-9)
