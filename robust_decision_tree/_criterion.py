"""Impurity / variance scores for MinimaxSplit and CART-style baselines."""

from __future__ import annotations

from typing import Optional

import numpy as np


def _weighted_class_probs(
    y: np.ndarray, classes: np.ndarray, sample_weight: Optional[np.ndarray]
) -> np.ndarray:
    if y.size == 0:
        return np.zeros(classes.size, dtype=float)
    if sample_weight is None:
        counts = np.bincount(y, minlength=int(classes.max()) + 1).astype(float)
    else:
        counts = np.bincount(
            y, weights=sample_weight, minlength=int(classes.max()) + 1
        ).astype(float)
    probs = counts[classes]
    total = probs.sum()
    if total <= 0:
        return np.zeros(classes.size, dtype=float)
    return probs / total


def gini_impurity(
    y: np.ndarray,
    classes: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> float:
    if y.size == 0:
        return 0.0
    probs = _weighted_class_probs(y, classes, sample_weight)
    return float(1.0 - np.sum(probs * probs))


def entropy_impurity(
    y: np.ndarray,
    classes: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> float:
    if y.size == 0:
        return 0.0
    probs = _weighted_class_probs(y, classes, sample_weight)
    probs = probs[probs > 0]
    if probs.size == 0:
        return 0.0
    return float(-np.sum(probs * np.log2(probs)))


def variance_impurity(
    y: np.ndarray, sample_weight: Optional[np.ndarray] = None
) -> float:
    if y.size <= 1:
        return 0.0
    if sample_weight is None:
        return float(np.var(y))
    w = sample_weight.astype(float)
    sw = w.sum()
    if sw <= 0:
        return 0.0
    mean = np.dot(w, y) / sw
    return float(np.dot(w, (y - mean) ** 2) / sw)


def weighted_average_impurity(
    left_imp: float,
    right_imp: float,
    n_left: float,
    n_right: float,
) -> float:
    n = n_left + n_right
    if n == 0:
        return 0.0
    return (n_left * left_imp + n_right * right_imp) / n


def minimax_impurity(left_imp: float, right_imp: float) -> float:
    """PDF MinimaxSplit: score = max impurity among children (worst-child control)."""
    return max(left_imp, right_imp)
