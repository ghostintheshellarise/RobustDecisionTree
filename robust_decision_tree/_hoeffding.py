"""Hoeffding-bound helpers for cautious splitting (VFDT-style)."""

from __future__ import annotations

import math


def hoeffding_epsilon(n: int, delta: float, range_r: float = 1.0) -> float:
    """Additive Hoeffding bound on the true mean of a [0, R]-bounded random variable.

    With probability at least 1 - delta, |mean_hat - mean| < epsilon where
    epsilon = sqrt( (R^2 * ln(1/delta)) / (2 n) ).
    """
    if n <= 0:
        return float("inf")
    if delta <= 0.0 or delta >= 1.0:
        raise ValueError("delta must be in (0, 1)")
    return math.sqrt((range_r ** 2) * math.log(1.0 / delta) / (2.0 * n))


def should_split_hoeffding(
    best_score: float,
    second_score: float,
    n: int,
    delta: float,
    range_r: float = 1.0,
    minimize: bool = True,
) -> bool:
    """Return True if the gap between best and second-best exceeds the Hoeffding epsilon.

    For minimax / impurity scores (lower is better), gap = second - best.
    """
    eps = hoeffding_epsilon(n, delta, range_r=range_r)
    if minimize:
        gap = second_score - best_score
    else:
        gap = best_score - second_score
    return gap > eps
