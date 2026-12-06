"""Feature typing, categorical encoding, and missing-value utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import pandas as pd

    _HAS_PANDAS = True
except ImportError:  # pragma: no cover
    pd = None
    _HAS_PANDAS = False


CategoricalSpec = Union[None, str, Sequence[Union[int, str]]]


@dataclass
class FeatureState:
    """Fitted encoding state for mixed numeric / categorical matrices."""

    n_features_in_: int
    feature_kinds_: np.ndarray  # dtype=object, values 'numeric'|'categorical'
    category_maps_: List[Optional[Dict[Any, int]]]  # per-feature value -> code
    feature_names_in_: Optional[np.ndarray] = None
    # Original column index mapping after selection (identity for now)
    missing_indicator_: float = np.nan


def _is_dataframe(X) -> bool:
    return _HAS_PANDAS and isinstance(X, pd.DataFrame)


def _resolve_categorical_indices(
    n_features: int,
    categorical_features: CategoricalSpec,
    feature_names: Optional[Sequence[str]],
    X=None,
) -> List[int]:
    if categorical_features is None:
        # Auto-detect non-numeric columns from DataFrame
        if _is_dataframe(X):
            idxs = []
            for i, col in enumerate(X.columns):
                dt = X[col].dtype
                if (
                    getattr(dt, "name", None) == "category"
                    or pd.api.types.is_object_dtype(dt)
                    or pd.api.types.is_string_dtype(dt)
                    or pd.api.types.is_bool_dtype(dt)
                ):
                    # bool can be treated categorical; numeric bools rare as features
                    if pd.api.types.is_bool_dtype(dt) or not pd.api.types.is_numeric_dtype(dt):
                        idxs.append(i)
            return idxs
        return []

    if categorical_features == "all":
        return list(range(n_features))

    idxs: List[int] = []
    for item in categorical_features:
        if isinstance(item, (int, np.integer)):
            idxs.append(int(item))
        else:
            if feature_names is None:
                raise ValueError(
                    "categorical_features names require a DataFrame or feature_names"
                )
            name = str(item)
            if name not in feature_names:
                raise ValueError(f"Unknown categorical feature name: {name}")
            idxs.append(list(feature_names).index(name))
    for i in idxs:
        if i < 0 or i >= n_features:
            raise ValueError(f"categorical feature index out of range: {i}")
    return sorted(set(idxs))


def fit_transform_features(
    X,
    categorical_features: CategoricalSpec = None,
) -> Tuple[np.ndarray, FeatureState]:
    """Encode ``X`` to float64 with integer category codes and NaN missings."""
    feature_names = None
    if _is_dataframe(X):
        feature_names = np.asarray([str(c) for c in X.columns])
        n_features = X.shape[1]
        raw_cols = [X.iloc[:, j].to_numpy() for j in range(n_features)]
    else:
        X_arr = np.asarray(X, dtype=object)
        if X_arr.ndim != 2:
            raise ValueError("X must be 2d")
        n_features = X_arr.shape[1]
        raw_cols = [X_arr[:, j] for j in range(n_features)]

    cat_idxs = set(
        _resolve_categorical_indices(
            n_features, categorical_features, feature_names, X=X
        )
    )
    kinds = np.array(
        ["categorical" if j in cat_idxs else "numeric" for j in range(n_features)],
        dtype=object,
    )
    category_maps: List[Optional[Dict[Any, int]]] = [None] * n_features
    out = np.empty((len(raw_cols[0]) if n_features else 0, n_features), dtype=np.float64)
    if n_features == 0:
        out = np.empty((np.asarray(X).shape[0], 0), dtype=np.float64)

    for j in range(n_features):
        col = raw_cols[j]
        if kinds[j] == "categorical":
            codes, mapping = _fit_category_codes(col)
            category_maps[j] = mapping
            out[:, j] = codes
        else:
            out[:, j] = _to_numeric_with_nan(col)

    state = FeatureState(
        n_features_in_=n_features,
        feature_kinds_=kinds,
        category_maps_=category_maps,
        feature_names_in_=feature_names,
    )
    return out, state


def transform_features(X, state: FeatureState) -> np.ndarray:
    if _is_dataframe(X):
        if X.shape[1] != state.n_features_in_:
            raise ValueError("X has wrong number of features")
        raw_cols = [X.iloc[:, j].to_numpy() for j in range(state.n_features_in_)]
        n_samples = X.shape[0]
    else:
        X_arr = np.asarray(X, dtype=object)
        if X_arr.ndim != 2:
            raise ValueError("X must be 2d")
        if X_arr.shape[1] != state.n_features_in_:
            raise ValueError("X has wrong number of features")
        n_samples = X_arr.shape[0]
        raw_cols = [X_arr[:, j] for j in range(state.n_features_in_)]

    out = np.empty((n_samples, state.n_features_in_), dtype=np.float64)
    for j in range(state.n_features_in_):
        if state.feature_kinds_[j] == "categorical":
            out[:, j] = _transform_category_codes(raw_cols[j], state.category_maps_[j])
        else:
            out[:, j] = _to_numeric_with_nan(raw_cols[j])
    return out


def _is_missing(v) -> bool:
    if v is None:
        return True
    try:
        if isinstance(v, (float, np.floating)) and np.isnan(v):
            return True
    except Exception:
        pass
    if _HAS_PANDAS and pd.isna(v):
        return True
    if isinstance(v, str) and v.strip() == "":
        return True
    return False


def _to_numeric_with_nan(col: np.ndarray) -> np.ndarray:
    out = np.empty(col.shape[0], dtype=np.float64)
    for i, v in enumerate(col):
        if _is_missing(v):
            out[i] = np.nan
        else:
            try:
                out[i] = float(v)
            except (TypeError, ValueError):
                out[i] = np.nan
    return out


def _fit_category_codes(col: np.ndarray) -> Tuple[np.ndarray, Dict[Any, int]]:
    mapping: Dict[Any, int] = {}
    codes = np.empty(col.shape[0], dtype=np.float64)
    next_code = 0
    for i, v in enumerate(col):
        if _is_missing(v):
            codes[i] = np.nan
            continue
        # Normalize numpy scalars
        key = v.item() if isinstance(v, np.generic) else v
        if key not in mapping:
            mapping[key] = next_code
            next_code += 1
        codes[i] = float(mapping[key])
    return codes, mapping


def _transform_category_codes(
    col: np.ndarray, mapping: Optional[Dict[Any, int]]
) -> np.ndarray:
    assert mapping is not None
    codes = np.empty(col.shape[0], dtype=np.float64)
    for i, v in enumerate(col):
        if _is_missing(v):
            codes[i] = np.nan
            continue
        key = v.item() if isinstance(v, np.generic) else v
        if key not in mapping:
            # Unseen category → missing (routed by missing_go_left)
            codes[i] = np.nan
        else:
            codes[i] = float(mapping[key])
    return codes
