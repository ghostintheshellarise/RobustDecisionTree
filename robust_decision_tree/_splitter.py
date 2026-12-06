"""Best-split search: MinimaxSplit, cyclic features, categoricals, missing values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ._criterion import (
    entropy_impurity,
    gini_impurity,
    minimax_impurity,
    variance_impurity,
    weighted_average_impurity,
)
from ._hoeffding import should_split_hoeffding


@dataclass
class SplitCandidate:
    feature: int
    score: float
    n_left: float
    n_right: float
    threshold: Optional[float] = None
    categories_left: Optional[np.ndarray] = None
    missing_go_left: bool = True


@dataclass
class SplitResult:
    feature: int
    score: float
    n_left: float
    n_right: float
    accepted: bool
    reason: str
    threshold: Optional[float] = None
    categories_left: Optional[np.ndarray] = None
    missing_go_left: bool = True


def _feature_order(n_features: int, cursor: int, cyclic: bool) -> List[int]:
    if not cyclic:
        return list(range(n_features))
    start = cursor % n_features
    return list(range(start, n_features)) + list(range(0, start))


def _class_impurity_fn(name: str):
    if name in ("minimax_gini", "gini"):
        return gini_impurity
    if name in ("minimax_entropy", "entropy"):
        return entropy_impurity
    raise ValueError(f"Unknown classification criterion: {name}")


def _is_minimax(name: str) -> bool:
    return name.startswith("minimax_")


def _combine(
    left_imp: float,
    right_imp: float,
    n_left: float,
    n_right: float,
    minimax: bool,
) -> float:
    if minimax:
        return minimax_impurity(left_imp, right_imp)
    return weighted_average_impurity(left_imp, right_imp, n_left, n_right)


def _thresholds_from_values(col: np.ndarray) -> np.ndarray:
    uniq = np.unique(col[np.isfinite(col)])
    if uniq.size < 2:
        return np.empty(0, dtype=float)
    return (uniq[:-1] + uniq[1:]) / 2.0


def _mass(sample_weight: Optional[np.ndarray], idx: np.ndarray) -> float:
    if sample_weight is None:
        return float(idx.size)
    return float(sample_weight[idx].sum()) if idx.size else 0.0


def _score_y(
    y: np.ndarray,
    w: Optional[np.ndarray],
    *,
    task: str,
    classes: Optional[np.ndarray],
    criterion: str,
) -> float:
    if task == "classification":
        return _class_impurity_fn(criterion)(y, classes, w)
    return variance_impurity(y, w)


def _evaluate_masks(
    y: np.ndarray,
    sample_weight: Optional[np.ndarray],
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    *,
    task: str,
    classes: Optional[np.ndarray],
    criterion: str,
    min_samples_leaf: int,
    use_minimax: bool,
) -> Optional[Tuple[float, float, float]]:
    if left_idx.size < min_samples_leaf or right_idx.size < min_samples_leaf:
        return None
    w_l = sample_weight[left_idx] if sample_weight is not None else None
    w_r = sample_weight[right_idx] if sample_weight is not None else None
    mass_l = _mass(sample_weight, left_idx)
    mass_r = _mass(sample_weight, right_idx)
    score = _combine(
        _score_y(y[left_idx], w_l, task=task, classes=classes, criterion=criterion),
        _score_y(y[right_idx], w_r, task=task, classes=classes, criterion=criterion),
        mass_l,
        mass_r,
        use_minimax,
    )
    return float(score), mass_l, mass_r


def _best_missing_direction(
    y: np.ndarray,
    sample_weight: Optional[np.ndarray],
    finite_left: np.ndarray,
    finite_right: np.ndarray,
    missing_idx: np.ndarray,
    *,
    task: str,
    classes: Optional[np.ndarray],
    criterion: str,
    min_samples_leaf: int,
    use_minimax: bool,
) -> Optional[Tuple[float, float, float, bool]]:
    """Try sending missings left and right; return best (score, mass_l, mass_r, go_left)."""
    best = None
    for go_left in (True, False):
        if go_left:
            left_idx = (
                np.concatenate([finite_left, missing_idx])
                if missing_idx.size
                else finite_left
            )
            right_idx = finite_right
        else:
            left_idx = finite_left
            right_idx = (
                np.concatenate([finite_right, missing_idx])
                if missing_idx.size
                else finite_right
            )
        part = _evaluate_masks(
            y,
            sample_weight,
            left_idx,
            right_idx,
            task=task,
            classes=classes,
            criterion=criterion,
            min_samples_leaf=min_samples_leaf,
            use_minimax=use_minimax,
        )
        if part is None:
            continue
        score, mass_l, mass_r = part
        if best is None or score < best[0]:
            best = (score, mass_l, mass_r, go_left)
    return best


def _category_subsets(values: np.ndarray, max_exhaustive: int) -> List[np.ndarray]:
    """Candidate left-side category sets (codes)."""
    uniq = np.unique(values)
    k = uniq.size
    if k < 2:
        return []
    subsets: List[np.ndarray] = []
    if k <= max_exhaustive:
        # All non-empty proper subsets up to symmetry (first half of bitmasks)
        limit = 1 << k
        for mask in range(1, limit // 2):
            left = uniq[[i for i in range(k) if mask & (1 << i)]]
            subsets.append(left)
    else:
        # One-vs-rest for each category (tractable for high cardinality)
        for v in uniq:
            subsets.append(np.array([v]))
    return subsets


def iter_candidates(
    X: np.ndarray,
    y: np.ndarray,
    feature_indices: Sequence[int],
    feature_kinds: np.ndarray,
    *,
    task: str,
    classes: Optional[np.ndarray],
    criterion: str,
    min_samples_leaf: int,
    sample_weight: Optional[np.ndarray] = None,
    adversarial_epsilon: float = 0.0,
    max_categories_exhaustive: int = 8,
) -> Iterable[SplitCandidate]:
    use_minimax = _is_minimax(criterion) or (
        task == "regression" and criterion.startswith("minimax_")
    )

    for feat in feature_indices:
        col = X[:, feat]
        missing_mask = ~np.isfinite(col)
        missing_idx = np.flatnonzero(missing_mask)
        finite_idx = np.flatnonzero(~missing_mask)

        if finite_idx.size < 2 * min_samples_leaf:
            continue

        if feature_kinds[feat] == "categorical":
            for left_cats in _category_subsets(col[finite_idx], max_categories_exhaustive):
                in_left = np.isin(col[finite_idx], left_cats)
                f_left = finite_idx[in_left]
                f_right = finite_idx[~in_left]
                best = _best_missing_direction(
                    y,
                    sample_weight,
                    f_left,
                    f_right,
                    missing_idx,
                    task=task,
                    classes=classes,
                    criterion=criterion,
                    min_samples_leaf=min_samples_leaf,
                    use_minimax=use_minimax,
                )
                if best is None:
                    continue
                score, mass_l, mass_r, go_left = best
                yield SplitCandidate(
                    feature=feat,
                    score=score,
                    n_left=mass_l,
                    n_right=mass_r,
                    threshold=None,
                    categories_left=np.asarray(left_cats, dtype=float),
                    missing_go_left=go_left,
                )
        else:
            # Numeric (optionally with adversarial margin on finite points)
            for thr in _thresholds_from_values(col[finite_idx]):
                if adversarial_epsilon > 0.0 and task == "classification":
                    # Cheap optional margin (default off). Full GROOT deferred.
                    finite_col = col[finite_idx]
                    left_m = finite_col < (thr - adversarial_epsilon)
                    right_m = finite_col > (thr + adversarial_epsilon)
                    unc_m = ~(left_m | right_m)
                    base_left = finite_idx[left_m]
                    base_right = finite_idx[right_m]
                    unc = finite_idx[unc_m]
                    worst = None
                    for send_unc_left in (True, False):
                        if send_unc_left:
                            f_left = (
                                np.concatenate([base_left, unc]) if unc.size else base_left
                            )
                            f_right = base_right
                        else:
                            f_left = base_left
                            f_right = (
                                np.concatenate([base_right, unc]) if unc.size else base_right
                            )
                        best = _best_missing_direction(
                            y,
                            sample_weight,
                            f_left,
                            f_right,
                            missing_idx,
                            task=task,
                            classes=classes,
                            criterion=criterion,
                            min_samples_leaf=min_samples_leaf,
                            use_minimax=use_minimax,
                        )
                        if best is None:
                            continue
                        if worst is None or best[0] > worst[0]:
                            worst = best
                    if worst is None:
                        continue
                    score, mass_l, mass_r, go_left = worst
                    yield SplitCandidate(
                        feature=feat,
                        score=score,
                        n_left=mass_l,
                        n_right=mass_r,
                        threshold=float(thr),
                        categories_left=None,
                        missing_go_left=go_left,
                    )
                else:
                    f_left = finite_idx[col[finite_idx] <= thr]
                    f_right = finite_idx[col[finite_idx] > thr]
                    best = _best_missing_direction(
                        y,
                        sample_weight,
                        f_left,
                        f_right,
                        missing_idx,
                        task=task,
                        classes=classes,
                        criterion=criterion,
                        min_samples_leaf=min_samples_leaf,
                        use_minimax=use_minimax,
                    )
                    if best is None:
                        continue
                    score, mass_l, mass_r, go_left = best
                    yield SplitCandidate(
                        feature=feat,
                        score=score,
                        n_left=mass_l,
                        n_right=mass_r,
                        threshold=float(thr),
                        categories_left=None,
                        missing_go_left=go_left,
                    )


def find_best_split(
    X: np.ndarray,
    y: np.ndarray,
    *,
    task: str,
    classes: Optional[np.ndarray],
    criterion: str,
    min_samples_leaf: int,
    cyclic: bool,
    feature_cursor: int,
    cyclic_mode: str,
    use_hoeffding: bool,
    hoeffding_delta: float,
    hoeffding_range: float,
    adversarial_epsilon: float,
    sample_weight: Optional[np.ndarray] = None,
    feature_kinds: Optional[np.ndarray] = None,
    max_categories_exhaustive: int = 8,
) -> Optional[SplitResult]:
    n_features = X.shape[1]
    if feature_kinds is None:
        feature_kinds = np.array(["numeric"] * n_features, dtype=object)

    order = _feature_order(n_features, feature_cursor, cyclic)
    if cyclic and cyclic_mode == "strict":
        feature_passes: List[Sequence[int]] = [[order[0]], order]
    else:
        feature_passes = [order]

    best: Optional[SplitCandidate] = None
    best_per_feature: dict = {}

    for feats in feature_passes:
        local_best: Optional[SplitCandidate] = None
        for cand in iter_candidates(
            X,
            y,
            feats,
            feature_kinds,
            task=task,
            classes=classes,
            criterion=criterion,
            min_samples_leaf=min_samples_leaf,
            sample_weight=sample_weight,
            adversarial_epsilon=adversarial_epsilon,
            max_categories_exhaustive=max_categories_exhaustive,
        ):
            prev = best_per_feature.get(cand.feature)
            if prev is None or cand.score < prev:
                best_per_feature[cand.feature] = cand.score
            if local_best is None or cand.score < local_best.score:
                local_best = cand

        if local_best is not None:
            best = local_best
            if cyclic and cyclic_mode == "strict" and list(feats) == [order[0]]:
                break

    if best is None:
        return None

    accepted = True
    reason = "ok"
    if use_hoeffding:
        feature_scores = sorted(best_per_feature.values())
        n_eff = (
            float(sample_weight.sum())
            if sample_weight is not None
            else float(y.size)
        )
        if len(feature_scores) == 1:
            accepted = True
            reason = "hoeffding_single_feature"
        else:
            second = feature_scores[1]
            ok = should_split_hoeffding(
                best.score,
                second,
                n=max(int(n_eff), 1),
                delta=hoeffding_delta,
                range_r=hoeffding_range,
                minimize=True,
            )
            if not ok:
                accepted = False
                reason = "hoeffding_gap_too_small"

    return SplitResult(
        feature=best.feature,
        score=best.score,
        n_left=best.n_left,
        n_right=best.n_right,
        accepted=accepted,
        reason=reason,
        threshold=best.threshold,
        categories_left=best.categories_left,
        missing_go_left=best.missing_go_left,
    )


def route_indices(
    X: np.ndarray,
    feature: int,
    threshold: Optional[float],
    categories_left: Optional[np.ndarray],
    missing_go_left: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (left_idx, right_idx) for a learned split on matrix ``X``."""
    col = X[:, feature]
    missing = ~np.isfinite(col)
    left = np.zeros(X.shape[0], dtype=bool)
    if categories_left is not None:
        left[~missing] = np.isin(col[~missing], categories_left)
    else:
        assert threshold is not None
        left[~missing] = col[~missing] <= threshold
    left[missing] = missing_go_left
    idx = np.arange(X.shape[0])
    return idx[left], idx[~left]
