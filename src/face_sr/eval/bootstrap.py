"""Paired bootstrap confidence interval calculation for rigorous model comparison."""

from typing import Any, Dict, List, Sequence
import numpy as np


def compute_paired_bootstrap_ci(
    deltas: Sequence[float],
    seed: int = 42,
    n_bootstrap: int = 10000,
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """Compute non-parametric paired bootstrap confidence interval for mean delta.

    Args:
        deltas: Sequence of paired differences (e.g., model_metric - baseline_metric).
        seed: Random seed for reproducibility.
        n_bootstrap: Number of bootstrap resamples (default: 10,000).
        confidence_level: Confidence level (default: 0.95).

    Returns:
        Dictionary containing mean, standard error, CI bounds, and win rate.
    """
    arr = np.asarray(deltas, dtype=np.float64)
    n = len(arr)
    if n == 0:
        raise ValueError("Cannot compute bootstrap CI on empty sequence!")

    sample_mean = float(np.mean(arr))
    sample_std = float(np.std(arr, ddof=1)) if n > 1 else 0.0

    rng = np.random.default_rng(seed)
    # Generate bootstrap sample means
    indices = rng.integers(0, n, size=(n_bootstrap, n))
    bootstrap_means = np.mean(arr[indices], axis=1)

    alpha = 1.0 - confidence_level
    lower_pct = (alpha / 2.0) * 100.0
    upper_pct = (1.0 - alpha / 2.0) * 100.0

    ci_lower = float(np.percentile(bootstrap_means, lower_pct))
    ci_upper = float(np.percentile(bootstrap_means, upper_pct))
    boot_se = float(np.std(bootstrap_means, ddof=1))

    # Win rate: proportion of samples where delta > 0
    wins = int(np.sum(arr > 0.0))
    ties = int(np.sum(arr == 0.0))
    losses = int(np.sum(arr < 0.0))
    win_rate_pct = round((wins / n) * 100.0, 2)

    return {
        "n_samples": n,
        "sample_mean": round(sample_mean, 5),
        "sample_std": round(sample_std, 5),
        "bootstrap_se": round(boot_se, 5),
        "ci_level": confidence_level,
        "ci_lower": round(ci_lower, 5),
        "ci_upper": round(ci_upper, 5),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate_pct": win_rate_pct,
        "seed": seed,
        "n_bootstrap": n_bootstrap,
    }
