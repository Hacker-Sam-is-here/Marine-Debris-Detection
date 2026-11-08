"""Statistical tests for comparing random vs. grouped cross-validation arms."""

from __future__ import annotations

import math
import random
from typing import Sequence


def _mean_and_var(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    if n < 2:
        raise ValueError("At least two observations are required.")
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, var


def paired_t_test(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
) -> tuple[float, float, float]:
    """Two-sided paired t-test on ``arm_a - arm_b``.

    Returns ``(mean_diff, t_stat, p_value)``.
    """
    from scipy import stats

    if len(arm_a) != len(arm_b):
        raise ValueError("Paired t-test requires equal-length sequences.")
    diffs = [a - b for a, b in zip(arm_a, arm_b)]
    mean_diff = sum(diffs) / len(diffs)
    res = stats.ttest_rel(arm_a, arm_b)
    return float(mean_diff), float(res.statistic), float(res.pvalue)


def welch_t_test(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
) -> tuple[float, float, float]:
    """Two-sided Welch's unequal-variance t-test on ``arm_a`` vs. ``arm_b``.

    Returns ``(mean_diff, t_stat, p_value)``.
    """
    from scipy import stats

    mean_a, _ = _mean_and_var(arm_a)
    mean_b, _ = _mean_and_var(arm_b)
    res = stats.ttest_ind(arm_a, arm_b, equal_var=False)
    return float(mean_a - mean_b), float(res.statistic), float(res.pvalue)


def bootstrap_mean_diff_ci(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Non-parametric percentile bootstrap CI for ``mean(arm_a) - mean(arm_b)``.

    Returns ``(mean_diff, ci_low, ci_high)``.
    """
    if not arm_a or not arm_b:
        raise ValueError("Both arms must be non-empty.")
    rng = random.Random(seed)
    na, nb = len(arm_a), len(arm_b)
    obs_diff = sum(arm_a) / na - sum(arm_b) / nb
    diffs: list[float] = []
    for _ in range(n_resamples):
        sa = sum(arm_a[rng.randrange(na)] for _ in range(na)) / na
        sb = sum(arm_b[rng.randrange(nb)] for _ in range(nb)) / nb
        diffs.append(sa - sb)
    diffs.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_resamples)))
    hi_idx = min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1)
    return float(obs_diff), float(diffs[lo_idx]), float(diffs[hi_idx])


def compare_cv_arms(
    random_scores: Sequence[float],
    grouped_scores: Sequence[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute summary stats, paired & Welch t-tests, and 95% bootstrap CI."""
    mean_r, var_r = _mean_and_var(random_scores)
    mean_g, var_g = _mean_and_var(grouped_scores)
    diff_paired, t_paired, p_paired = paired_t_test(random_scores, grouped_scores)
    _, t_welch, p_welch = welch_t_test(random_scores, grouped_scores)
    _, ci_lo, ci_hi = bootstrap_mean_diff_ci(
        random_scores, grouped_scores, n_resamples=n_resamples, seed=seed
    )
    return {
        "random_mean": mean_r,
        "random_std": math.sqrt(var_r),
        "grouped_mean": mean_g,
        "grouped_std": math.sqrt(var_g),
        "mean_diff": diff_paired,
        "paired_t": t_paired,
        "paired_p": p_paired,
        "welch_t": t_welch,
        "welch_p": p_welch,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
    }
