"""Optional GOSDT backend (PyPI package ``gosdt``).

GOSDT finds a globally optimal sparse classification tree on binary features.
We wrap ``ThresholdGuessBinarizer`` + ``GOSDTClassifier`` behind our estimator
API. Requires: ``pip install robust-decision-tree[gosdt]`` (or ``pip install gosdt``).
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np


class GOSDTNotAvailableError(ImportError):
    """Raised when the optional ``gosdt`` dependency is missing or unusable."""


def _apply_sklearn_compat_shim() -> None:
    """gosdt<=1.0.4 calls ``check_array(..., force_all_finite=)`` removed in sklearn 1.6+.

    Patch the name bound inside ``gosdt._classifier`` so predict/fit keep working.
    """
    try:
        import gosdt._classifier as gc
        import sklearn.utils.validation as val
    except ImportError:
        return

    orig = gc.check_array
    # Already patched?
    if getattr(orig, "_rdt_compat", False):
        return

    def check_array_compat(*args, **kwargs):
        if "force_all_finite" in kwargs and "ensure_all_finite" not in kwargs:
            kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
        elif "force_all_finite" in kwargs:
            kwargs.pop("force_all_finite")
        return val.check_array(*args, **kwargs)

    check_array_compat._rdt_compat = True  # type: ignore[attr-defined]
    gc.check_array = check_array_compat


def import_gosdt():
    try:
        from gosdt import GOSDTClassifier, ThresholdGuessBinarizer
    except ImportError as exc:  # pragma: no cover
        raise GOSDTNotAvailableError(
            "GOSDT backend requires the optional dependency 'gosdt'. "
            "Install with: pip install 'robust-decision-tree[gosdt]' "
            "or: pip install gosdt"
        ) from exc
    _apply_sklearn_compat_shim()
    return GOSDTClassifier, ThresholdGuessBinarizer


def fit_gosdt_classifier(
    X: np.ndarray,
    y: np.ndarray,
    *,
    feature_kinds: Optional[np.ndarray] = None,
    max_depth: Optional[int],
    regularization: float,
    time_limit: Optional[int],
    n_estimators: int,
    random_state: Optional[int],
    allow_small_reg: bool = False,
    verbose: bool = False,
) -> Tuple[Any, Any, Any]:
    """Binarize with threshold guessing, warm-start, fit GOSDT.

    Returns
    -------
    pipeline_state, gosdt_clf, classes

    ``pipeline_state`` is a dict with binarizer, medians, and optional one-hot maps.
    """
    from sklearn.ensemble import GradientBoostingClassifier

    GOSDTClassifier, ThresholdGuessBinarizer = import_gosdt()

    X = np.asarray(X, dtype=np.float64)
    medians = np.nanmedian(X, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    X_imp = _impute_nan_median(X, medians=medians)

    # Expand categoricals to one-hot so GOSDT sees binary indicators.
    X_exp, ohe_state = _expand_categoricals(X_imp, feature_kinds)

    rs = 0 if random_state is None else int(random_state)
    binarizer = ThresholdGuessBinarizer(
        n_estimators=n_estimators,
        max_depth=1,
        random_state=rs,
    )
    X_bin = binarizer.fit_transform(X_exp, y)

    gb = GradientBoostingClassifier(
        n_estimators=n_estimators, max_depth=1, random_state=rs
    )
    gb.fit(X_bin, y)
    y_ref = gb.predict(X_bin)

    depth_budget = None if max_depth is None else max(int(max_depth), 0)

    clf = GOSDTClassifier(
        regularization=regularization,
        allow_small_reg=allow_small_reg,
        depth_budget=depth_budget,
        time_limit=time_limit,
        verbose=verbose,
    )
    clf.fit(X_bin, y, y_ref=y_ref)
    state = {
        "binarizer": binarizer,
        "medians": medians,
        "ohe_state": ohe_state,
        "feature_kinds": feature_kinds,
    }
    return state, clf, np.unique(y)


def predict_gosdt(state: dict, clf, X: np.ndarray) -> np.ndarray:
    X_bin = _transform_gosdt_X(state, X)
    return clf.predict(X_bin)


def predict_proba_gosdt(state: dict, clf, X: np.ndarray) -> np.ndarray:
    X_bin = _transform_gosdt_X(state, X)
    return clf.predict_proba(X_bin)


def _transform_gosdt_X(state: dict, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    X_imp = _impute_nan_median(X, medians=state["medians"])
    X_exp, _ = _expand_categoricals(
        X_imp, state.get("feature_kinds"), ohe_state=state.get("ohe_state")
    )
    return state["binarizer"].transform(X_exp)


def _impute_nan_median(
    X: np.ndarray, medians: Optional[np.ndarray] = None
) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64).copy()
    if medians is None:
        medians = np.nanmedian(X, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
    for j in range(X.shape[1]):
        mask = np.isnan(X[:, j])
        if mask.any():
            X[mask, j] = medians[j]
    return X


def _expand_categoricals(
    X: np.ndarray,
    feature_kinds: Optional[np.ndarray],
    ohe_state: Optional[dict] = None,
) -> Tuple[np.ndarray, dict]:
    """One-hot encode categorical columns; leave numeric as-is."""
    if feature_kinds is None or not np.any(feature_kinds == "categorical"):
        return X, {"cats": {}}

    cols = []
    cats = {} if ohe_state is None else dict(ohe_state.get("cats", {}))
    for j in range(X.shape[1]):
        if feature_kinds[j] != "categorical":
            cols.append(X[:, [j]])
            continue
        if ohe_state is None:
            levels = np.unique(X[:, j][np.isfinite(X[:, j])]).astype(int)
            cats[j] = levels
        else:
            levels = cats[j]
        if levels.size == 0:
            cols.append(np.zeros((X.shape[0], 1), dtype=np.float64))
            continue
        eye = (X[:, [j]] == levels.reshape(1, -1)).astype(np.float64)
        cols.append(eye)
    return np.hstack(cols), {"cats": cats}
