"""Support / confidence / lift for mutation-path review.

Trees stay complete; soft pruning is deferred. Reviewers read enrichment
next to each gene conjunction instead of relying on shorter paths.

Formulas (training cohort of size ``N``)
---------------------------------------
Baseline rate for class ``k``::

    π_k = #{y = k} / N

At a node (or leaf / path) with ``n`` samples::

    support      = n / N
    confidence_k = #{y = k in node} / n     (0 if n = 0)
    lift_k        = confidence_k / π_k       (NaN if π_k = 0)

**Path lift** (leaf): ``lift`` for the leaf's predicted class ``ŷ``, and
``lift_pos`` for the phenotype-positive class (default encoded ``1``).

**Branch / local lift**: after a gene split, for each child::

    local_lift_k = confidence_k(child) / confidence_k(parent)

which is how much that gene test further concentrates class ``k`` relative
to the parent node (``NaN`` if the parent confidence is 0).

Cancer mutation review
----------------------
``lift_pos > 1`` means the mutation conjunction is enriched for the positive
phenotype vs the cohort baseline. ``support`` is the fraction of patients on
that path; ``confidence_pos`` is the response rate among them. Prefer paths
with both adequate support and lift > 1 for follow-up, not merely short depth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class PathStep:
    feature: int
    op: str  # '<=' or '>'
    threshold: float


@dataclass
class PathLift:
    steps: Tuple[PathStep, ...]
    prediction: int
    n_samples: int
    support: float
    confidence: float
    lift: float
    confidence_pos: float
    lift_pos: float
    local_lifts_pos: Tuple[float, ...]

    def conjunction(self, feature_names: Optional[Sequence[str]] = None) -> str:
        parts = []
        for step in self.steps:
            if feature_names is not None and 0 <= step.feature < len(feature_names):
                name = str(feature_names[step.feature])
            else:
                name = f"f{step.feature}"
            parts.append(f"{name} {step.op} {step.threshold:g}")
        return " AND ".join(parts)

    def format(self, feature_names: Optional[Sequence[str]] = None) -> str:
        base = self.conjunction(feature_names) or "ROOT"
        return (
            f"{base} => class={self.prediction} "
            f"[n={self.n_samples}, support={self.support:.3f}, "
            f"conf={self.confidence:.3f}, lift={self.lift:.3f}, "
            f"conf_pos={self.confidence_pos:.3f}, lift_pos={self.lift_pos:.3f}]"
        )


@dataclass
class BranchLift:
    depth: int
    feature: int
    threshold: float
    n_samples: int
    support: float
    confidence_pos: float
    lift_pos: float
    left_n: int
    left_support: float
    left_confidence_pos: float
    left_lift_pos: float
    left_local_lift_pos: float
    right_n: int
    right_support: float
    right_confidence_pos: float
    right_lift_pos: float
    right_local_lift_pos: float


def _route_mask(
    X: np.ndarray,
    feature: int,
    threshold: Optional[float],
    categories_left: Optional[np.ndarray],
    missing_go_left: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    col = X[:, feature]
    missing = ~np.isfinite(col)
    if categories_left is not None:
        go_left = np.isin(col, categories_left)
    else:
        thr = 0.5 if threshold is None else float(threshold)
        go_left = col <= thr
    go_left = np.where(missing, missing_go_left, go_left)
    return go_left.astype(bool), (~go_left).astype(bool)


def _rates(
    y: np.ndarray, n_classes: int, baseline: np.ndarray, positive: int
) -> Dict[str, Any]:
    n = int(y.size)
    counts = np.bincount(y.astype(int), minlength=n_classes).astype(float)
    if n == 0:
        conf = np.zeros(n_classes, dtype=float)
    else:
        conf = counts / n
    lift = np.full(n_classes, np.nan, dtype=float)
    for k in range(n_classes):
        if baseline[k] > 0:
            lift[k] = conf[k] / baseline[k]
    return {
        "n_samples": float(n),
        "counts": counts,
        "confidence": conf,
        "lift": lift,
        "confidence_pos": float(conf[positive]) if positive < n_classes else float("nan"),
        "lift_pos": float(lift[positive]) if positive < n_classes else float("nan"),
    }


def annotate_tree_lift(
    tree: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_classes: int,
    positive_class: int = 1,
) -> Tuple[Dict[str, Any], List[PathLift], List[BranchLift]]:
    """Fill support / confidence / lift on ``tree`` nodes; return summaries."""
    X = np.asarray(X)
    y = np.asarray(y).astype(int)
    n_total = max(int(y.size), 1)
    baseline = np.bincount(y, minlength=n_classes).astype(float) / n_total
    pos = int(positive_class)
    if pos < 0 or pos >= n_classes:
        pos = int(np.argmax(baseline)) if n_classes else 0

    path_metrics: List[PathLift] = []
    branch_metrics: List[BranchLift] = []

    def walk(node: Any, idx: np.ndarray, steps: List[PathStep], local_lifts: List[float]) -> None:
        rates = _rates(y[idx], n_classes, baseline, pos)
        node.n_samples = int(rates["n_samples"])
        node.value = rates["counts"]
        node.support = float(rates["n_samples"]) / n_total
        node.confidence_pos = float(rates["confidence_pos"])
        node.lift_pos = float(rates["lift_pos"])
        if node.is_leaf:
            pred = int(node.prediction)
            conf = float(rates["confidence"][pred]) if pred < n_classes else float("nan")
            lift = float(rates["lift"][pred]) if pred < n_classes else float("nan")
            node.confidence = conf
            node.lift = lift
            path_metrics.append(
                PathLift(
                    steps=tuple(steps),
                    prediction=pred,
                    n_samples=node.n_samples,
                    support=node.support,
                    confidence=conf,
                    lift=lift,
                    confidence_pos=node.confidence_pos,
                    lift_pos=node.lift_pos,
                    local_lifts_pos=tuple(local_lifts),
                )
            )
            return

        assert node.feature is not None and node.left is not None and node.right is not None
        left_m, right_m = _route_mask(
            X[idx],
            node.feature,
            node.threshold,
            node.categories_left,
            node.missing_go_left,
        )
        left_idx = idx[left_m]
        right_idx = idx[right_m]
        parent_conf_pos = float(rates["confidence_pos"])
        left_rates = _rates(y[left_idx], n_classes, baseline, pos)
        right_rates = _rates(y[right_idx], n_classes, baseline, pos)

        def local(child_conf: float) -> float:
            if parent_conf_pos <= 0:
                return float("nan")
            return float(child_conf / parent_conf_pos)

        left_local = local(float(left_rates["confidence_pos"]))
        right_local = local(float(right_rates["confidence_pos"]))
        node.confidence = float(rates["confidence_pos"])
        node.lift = float(rates["lift_pos"])
        thr = float(node.threshold) if node.threshold is not None else 0.5
        branch_metrics.append(
            BranchLift(
                depth=int(node.depth),
                feature=int(node.feature),
                threshold=thr,
                n_samples=node.n_samples,
                support=node.support,
                confidence_pos=node.confidence_pos,
                lift_pos=node.lift_pos,
                left_n=int(left_rates["n_samples"]),
                left_support=float(left_rates["n_samples"]) / n_total,
                left_confidence_pos=float(left_rates["confidence_pos"]),
                left_lift_pos=float(left_rates["lift_pos"]),
                left_local_lift_pos=left_local,
                right_n=int(right_rates["n_samples"]),
                right_support=float(right_rates["n_samples"]) / n_total,
                right_confidence_pos=float(right_rates["confidence_pos"]),
                right_lift_pos=float(right_rates["lift_pos"]),
                right_local_lift_pos=right_local,
            )
        )
        walk(
            node.left,
            left_idx,
            steps + [PathStep(int(node.feature), "<=", thr)],
            local_lifts + [left_local],
        )
        walk(
            node.right,
            right_idx,
            steps + [PathStep(int(node.feature), ">", thr)],
            local_lifts + [right_local],
        )

    walk(tree, np.arange(y.size), [], [])
    summary = {
        "n_samples": int(y.size),
        "baseline": baseline,
        "positive_class": pos,
        "baseline_pos": float(baseline[pos]),
    }
    return summary, path_metrics, branch_metrics


def format_decision_paths(
    path_metrics: List[PathLift],
    feature_names: Optional[Sequence[str]] = None,
) -> List[str]:
    return [pm.format(feature_names) for pm in path_metrics]
