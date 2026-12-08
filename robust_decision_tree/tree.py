"""scikit-learn compatible Robust Decision Tree estimators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from ._criterion import entropy_impurity, gini_impurity, variance_impurity
from ._preprocess import CategoricalSpec, fit_transform_features, transform_features
from ._splitter import find_best_split, route_indices


@dataclass
class _Node:
    is_leaf: bool
    prediction: Any
    value: Any
    n_samples: int
    impurity: float
    feature: Optional[int] = None
    threshold: Optional[float] = None
    categories_left: Optional[np.ndarray] = None
    missing_go_left: bool = True
    left: Optional["_Node"] = None
    right: Optional["_Node"] = None
    depth: int = 0
    # Lift annotation (classifier; filled after fit — not used to prune)
    support: Optional[float] = None
    confidence: Optional[float] = None
    lift: Optional[float] = None
    confidence_pos: Optional[float] = None
    lift_pos: Optional[float] = None


def _majority_counts(
    y: np.ndarray, n_classes: int, sample_weight: Optional[np.ndarray]
) -> np.ndarray:
    if sample_weight is None:
        return np.bincount(y, minlength=n_classes).astype(float)
    return np.bincount(y, weights=sample_weight, minlength=n_classes).astype(float)


def _node_impurity_classification(
    y: np.ndarray,
    classes: np.ndarray,
    criterion: str,
    sample_weight: Optional[np.ndarray],
) -> float:
    if "entropy" in criterion:
        return entropy_impurity(y, classes, sample_weight)
    return gini_impurity(y, classes, sample_weight)


class _RobustTreeBase(BaseEstimator):
    """Shared grow / predict logic for the greedy backend."""

    def _more_tags(self):
        return {
            "binary_only": False,
            "requires_y": True,
            "poor_score": True,
            "allow_nan": True,
        }

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.categorical = True
        return tags

    def _validate_params_common(self) -> None:
        if self.max_depth is not None and self.max_depth < 1:
            raise ValueError("max_depth must be >= 1 or None")
        if self.min_samples_split < 2:
            raise ValueError("min_samples_split must be >= 2")
        if self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be >= 1")
        if not (0.0 < self.hoeffding_delta < 1.0):
            raise ValueError("hoeffding_delta must be in (0, 1)")
        if self.cyclic_mode not in ("strict", "soft"):
            raise ValueError("cyclic_mode must be 'strict' or 'soft'")
        if self.min_child_fraction < 0.0 or self.min_child_fraction >= 0.5:
            raise ValueError("min_child_fraction must be in [0, 0.5)")
        if self.backend not in ("greedy", "gosdt", "oct"):
            raise ValueError("backend must be 'greedy', 'gosdt', or 'oct'")
        if self.max_categories_exhaustive < 2:
            raise ValueError("max_categories_exhaustive must be >= 2")

    def _effective_min_leaf(self, n_node: int) -> int:
        frac_leaf = (
            int(np.ceil(self.min_child_fraction * n_node))
            if self.min_child_fraction > 0
            else 0
        )
        return max(self.min_samples_leaf, frac_leaf)

    def _should_stop(self, y: np.ndarray, depth: int) -> bool:
        if y.size < self.min_samples_split:
            return True
        if self.max_depth is not None and depth >= self.max_depth:
            return True
        if self.task_ == "classification":
            if np.unique(y).size <= 1:
                return True
        else:
            if float(np.var(y)) <= self.min_impurity_decrease:
                return True
        return False

    def _make_leaf(
        self, y: np.ndarray, depth: int, sample_weight: Optional[np.ndarray]
    ) -> _Node:
        if self.task_ == "classification":
            counts = _majority_counts(y, self.n_classes_, sample_weight)
            pred = int(np.argmax(counts))
            impurity = _node_impurity_classification(
                y, self._class_indices_, self.criterion, sample_weight
            )
            return _Node(
                is_leaf=True,
                prediction=pred,
                value=counts,
                n_samples=int(y.size),
                impurity=impurity,
                depth=depth,
            )
        if sample_weight is None:
            pred = float(np.mean(y))
        else:
            sw = float(sample_weight.sum())
            pred = float(np.dot(sample_weight, y) / sw) if sw > 0 else float(np.mean(y))
        return _Node(
            is_leaf=True,
            prediction=pred,
            value=pred,
            n_samples=int(y.size),
            impurity=variance_impurity(y, sample_weight),
            depth=depth,
        )

    def _grow(
        self, X: np.ndarray, y: np.ndarray, depth: int, sample_weight: Optional[np.ndarray]
    ) -> _Node:
        if self._should_stop(y, depth):
            return self._make_leaf(y, depth, sample_weight)

        min_leaf = self._effective_min_leaf(y.size)
        split = find_best_split(
            X,
            y,
            task=self.task_,
            classes=self._class_indices_ if self.task_ == "classification" else None,
            criterion=self.criterion,
            min_samples_leaf=min_leaf,
            cyclic=self.cyclic_features,
            feature_cursor=self._split_cursor_,
            cyclic_mode=self.cyclic_mode,
            use_hoeffding=self.use_hoeffding,
            hoeffding_delta=self.hoeffding_delta,
            hoeffding_range=self.hoeffding_range,
            adversarial_epsilon=(
                self.adversarial_epsilon if self.task_ == "classification" else 0.0
            ),
            sample_weight=sample_weight,
            feature_kinds=self.feature_state_.feature_kinds_,
            max_categories_exhaustive=self.max_categories_exhaustive,
        )

        if split is None or not split.accepted:
            return self._make_leaf(y, depth, sample_weight)

        if self.task_ == "classification":
            parent_imp = _node_impurity_classification(
                y, self._class_indices_, self.criterion, sample_weight
            )
        else:
            parent_imp = variance_impurity(y, sample_weight)

        if parent_imp - split.score < self.min_impurity_decrease:
            return self._make_leaf(y, depth, sample_weight)

        self._split_cursor_ += 1
        left_idx, right_idx = route_indices(
            X,
            split.feature,
            split.threshold,
            split.categories_left,
            split.missing_go_left,
        )
        w_left = sample_weight[left_idx] if sample_weight is not None else None
        w_right = sample_weight[right_idx] if sample_weight is not None else None
        left = self._grow(X[left_idx], y[left_idx], depth + 1, w_left)
        right = self._grow(X[right_idx], y[right_idx], depth + 1, w_right)

        if self.task_ == "classification":
            value = _majority_counts(y, self.n_classes_, sample_weight)
            pred = int(np.argmax(value))
        else:
            if sample_weight is None:
                value = float(np.mean(y))
            else:
                sw = float(sample_weight.sum())
                value = (
                    float(np.dot(sample_weight, y) / sw) if sw > 0 else float(np.mean(y))
                )
            pred = value

        return _Node(
            is_leaf=False,
            prediction=pred,
            value=value,
            n_samples=int(y.size),
            impurity=parent_imp,
            feature=split.feature,
            threshold=split.threshold,
            categories_left=split.categories_left,
            missing_go_left=split.missing_go_left,
            left=left,
            right=right,
            depth=depth,
        )

    def _apply_row(self, x: np.ndarray, node: _Node) -> _Node:
        while not node.is_leaf:
            assert node.feature is not None
            assert node.left is not None and node.right is not None
            val = x[node.feature]
            if not np.isfinite(val):
                go_left = node.missing_go_left
            elif node.categories_left is not None:
                go_left = bool(np.isin(val, node.categories_left))
            else:
                assert node.threshold is not None
                go_left = bool(val <= node.threshold)
            node = node.left if go_left else node.right
        return node

    def get_depth(self) -> int:
        check_is_fitted(self, ["backend_"])
        if self.backend_ == "gosdt":
            return int(self.max_depth) if self.max_depth is not None else -1
        check_is_fitted(self, "tree_")
        return self._depth(self.tree_)

    def get_n_leaves(self) -> int:
        check_is_fitted(self, ["backend_"])
        if self.backend_ == "gosdt":
            return -1
        check_is_fitted(self, "tree_")
        return self._n_leaves(self.tree_)

    def get_decision_paths(self, feature_names=None) -> list:
        """Return root→leaf conjunction strings with support / confidence / lift.

        Available for ``greedy`` and ``oct`` backends that materialize ``tree_``.
        Lift is enrichment vs the training baseline (see ``_lift`` docs); trees
        are not pruned for short paths.
        """
        check_is_fitted(self, ["backend_"])
        if self.backend_ == "gosdt":
            raise ValueError("get_decision_paths is not available for backend='gosdt'")
        check_is_fitted(self, "tree_")
        names = feature_names
        if names is None and hasattr(self, "feature_names_in_"):
            names = list(self.feature_names_in_)
        if getattr(self, "path_metrics_", None) is not None:
            from ._lift import format_decision_paths

            return format_decision_paths(self.path_metrics_, names)
        from ._oct import decision_paths_from_tree

        return decision_paths_from_tree(self.tree_, names)

    def get_branch_lifts(self, feature_names=None) -> list:
        """Per-split lift summary for mutation-path review (classifier only)."""
        check_is_fitted(self, ["backend_"])
        if self.backend_ == "gosdt":
            raise ValueError("get_branch_lifts is not available for backend='gosdt'")
        check_is_fitted(self, "branch_metrics_")
        names = feature_names
        if names is None and hasattr(self, "feature_names_in_"):
            names = list(self.feature_names_in_)
        rows = []
        for b in self.branch_metrics_:
            if names is not None and 0 <= b.feature < len(names):
                gene = str(names[b.feature])
            else:
                gene = f"f{b.feature}"
            rows.append(
                {
                    "feature": b.feature,
                    "gene": gene,
                    "threshold": b.threshold,
                    "depth": b.depth,
                    "n": b.n_samples,
                    "support": b.support,
                    "confidence_pos": b.confidence_pos,
                    "lift_pos": b.lift_pos,
                    "left": {
                        "n": b.left_n,
                        "support": b.left_support,
                        "confidence_pos": b.left_confidence_pos,
                        "lift_pos": b.left_lift_pos,
                        "local_lift_pos": b.left_local_lift_pos,
                    },
                    "right": {
                        "n": b.right_n,
                        "support": b.right_support,
                        "confidence_pos": b.right_confidence_pos,
                        "lift_pos": b.right_lift_pos,
                        "local_lift_pos": b.right_local_lift_pos,
                    },
                }
            )
        return rows

    def _annotate_lift(self, X_enc: np.ndarray, y_enc: np.ndarray) -> None:
        """Attach empirical support / confidence / lift after a tree is built."""
        from ._lift import annotate_tree_lift

        positive = 1 if self.n_classes_ > 1 else 0
        summary, paths, branches = annotate_tree_lift(
            self.tree_,
            X_enc,
            y_enc,
            n_classes=self.n_classes_,
            positive_class=positive,
        )
        self.lift_summary_ = summary
        self.baseline_rate_ = float(summary["baseline_pos"])
        self.path_metrics_ = paths
        self.branch_metrics_ = branches

    def _depth(self, node: _Node) -> int:
        if node.is_leaf:
            return node.depth
        assert node.left is not None and node.right is not None
        return max(self._depth(node.left), self._depth(node.right))

    def _n_leaves(self, node: _Node) -> int:
        if node.is_leaf:
            return 1
        assert node.left is not None and node.right is not None
        return self._n_leaves(node.left) + self._n_leaves(node.right)

    def _prepare_fit_X(self, X) -> np.ndarray:
        X_enc, state = fit_transform_features(X, self.categorical_features)
        self.feature_state_ = state
        self.n_features_in_ = state.n_features_in_
        if state.feature_names_in_ is not None:
            self.feature_names_in_ = state.feature_names_in_
        return X_enc

    def _prepare_predict_X(self, X) -> np.ndarray:
        check_is_fitted(self, "feature_state_")
        return transform_features(X, self.feature_state_)


class RobustDecisionTreeClassifier(ClassifierMixin, _RobustTreeBase):
    """Stabilized single decision tree classifier (PDF: MinimaxSplit + extras).

    Parameters
    ----------
    backend : {'greedy', 'gosdt', 'oct'}, default='greedy'
        ``greedy`` — PDF MinimaxSplit / cyclic / Hoeffding tree.
        ``gosdt`` — optional global optimal sparse tree via the ``gosdt`` package
        (classification only; install ``robust-decision-tree[gosdt]``).
        ``oct`` — global Optimal Classification Tree via LP relaxation then MILP
        (binary classification; uses SciPy HiGHS; install
        ``robust-decision-tree[oct]`` if SciPy is not already present).
    criterion : {'minimax_gini', 'minimax_entropy', 'gini', 'entropy'}, default='minimax_gini'
    categorical_features : None, 'all', or sequence of indices/names, default=None
        Columns treated as categorical (subset splits). ``None`` auto-detects
        pandas object/category dtypes; numeric arrays default to all-numeric.
    max_categories_exhaustive : int, default=8
        Exhaustive subset search when cardinality ≤ this; else one-vs-rest.
    max_depth, min_samples_split, min_samples_leaf, min_child_fraction,
    min_impurity_decrease, cyclic_features, cyclic_mode, use_hoeffding,
    hoeffding_delta, hoeffding_range :
        Standard / PDF greedy controls. For ``oct``, ``max_depth`` caps the
        complete tree (default depth 2 if None).
    adversarial_epsilon : float, default=0.0
        Cheap optional margin on numeric thresholds (off by default). Full
        GROOT-style neighborhood training is deferred (too heavy for large data).
    gosdt_regularization, gosdt_time_limit, gosdt_n_estimators, gosdt_allow_small_reg,
    gosdt_verbose :
        Passed through when ``backend='gosdt'``.
    oct_complexity, oct_time_limit, oct_n_thresholds, oct_already_binary,
    oct_binarize, oct_soft_steepness, oct_soft_cutoff, oct_lp_use_soft,
    oct_train, oct_learning_rate, oct_max_iter, oct_learn_steepness,
    oct_split_steepness, oct_hybrid_top_k, oct_accelerator, oct_device,
    oct_solver :
        Passed through when ``backend='oct'``. ``oct_train='milp'`` (default)
        is the certifying LP→MILP path. ``oct_train='gradient'`` differentiates
        a sigmoid/tanh encoding and soft tree by gradient descent; ``predict``
        still uses a hard 0.5 readout. ``oct_train='hybrid'`` runs gradient
        first, then LP→MILP on the learned cuts (optional top-k genes per branch).
        Soft training may use NumPy / PyTorch / MLX via ``oct_accelerator`` /
        ``oct_device``; MILP stays on SciPy HiGHS (``oct_solver``).
    random_state : int or None
    """

    def __init__(
        self,
        *,
        backend: str = "greedy",
        criterion: str = "minimax_gini",
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_child_fraction: float = 0.0,
        min_impurity_decrease: float = 0.0,
        cyclic_features: bool = True,
        cyclic_mode: str = "soft",
        use_hoeffding: bool = False,
        hoeffding_delta: float = 0.05,
        hoeffding_range: float = 1.0,
        adversarial_epsilon: float = 0.0,
        categorical_features: CategoricalSpec = None,
        max_categories_exhaustive: int = 8,
        gosdt_regularization: float = 0.05,
        gosdt_time_limit: Optional[int] = 60,
        gosdt_n_estimators: int = 40,
        gosdt_allow_small_reg: bool = False,
        gosdt_verbose: bool = False,
        oct_complexity: float = 0.01,
        oct_time_limit: Optional[float] = 60.0,
        oct_n_thresholds: int = 3,
        oct_already_binary: bool = False,
        oct_binarize: str = "hard",
        oct_soft_steepness: float = 10.0,
        oct_soft_cutoff: float = 0.5,
        oct_lp_use_soft: bool = False,
        oct_train: str = "milp",
        oct_learning_rate: float = 0.05,
        oct_max_iter: int = 200,
        oct_learn_steepness: bool = False,
        oct_split_steepness: Optional[float] = None,
        oct_hybrid_top_k: Optional[int] = None,
        oct_accelerator: str = "auto",
        oct_device: str = "auto",
        oct_solver: str = "auto",
        random_state: Optional[int] = None,
    ):
        self.backend = backend
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_child_fraction = min_child_fraction
        self.min_impurity_decrease = min_impurity_decrease
        self.cyclic_features = cyclic_features
        self.cyclic_mode = cyclic_mode
        self.use_hoeffding = use_hoeffding
        self.hoeffding_delta = hoeffding_delta
        self.hoeffding_range = hoeffding_range
        self.adversarial_epsilon = adversarial_epsilon
        self.categorical_features = categorical_features
        self.max_categories_exhaustive = max_categories_exhaustive
        self.gosdt_regularization = gosdt_regularization
        self.gosdt_time_limit = gosdt_time_limit
        self.gosdt_n_estimators = gosdt_n_estimators
        self.gosdt_allow_small_reg = gosdt_allow_small_reg
        self.gosdt_verbose = gosdt_verbose
        self.oct_complexity = oct_complexity
        self.oct_time_limit = oct_time_limit
        self.oct_n_thresholds = oct_n_thresholds
        self.oct_already_binary = oct_already_binary
        self.oct_binarize = oct_binarize
        self.oct_soft_steepness = oct_soft_steepness
        self.oct_soft_cutoff = oct_soft_cutoff
        self.oct_lp_use_soft = oct_lp_use_soft
        self.oct_train = oct_train
        self.oct_learning_rate = oct_learning_rate
        self.oct_max_iter = oct_max_iter
        self.oct_learn_steepness = oct_learn_steepness
        self.oct_split_steepness = oct_split_steepness
        self.oct_hybrid_top_k = oct_hybrid_top_k
        self.oct_accelerator = oct_accelerator
        self.oct_device = oct_device
        self.oct_solver = oct_solver
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        self._validate_params_common()
        if self.criterion not in (
            "minimax_gini",
            "minimax_entropy",
            "gini",
            "entropy",
        ):
            raise ValueError(f"Unsupported criterion: {self.criterion}")
        if self.adversarial_epsilon < 0:
            raise ValueError("adversarial_epsilon must be >= 0")
        if self.oct_complexity < 0:
            raise ValueError("oct_complexity must be >= 0")
        if self.oct_n_thresholds < 1:
            raise ValueError("oct_n_thresholds must be >= 1")
        if self.oct_soft_steepness < 0:
            raise ValueError("oct_soft_steepness must be >= 0")
        if not (0.0 < self.oct_soft_cutoff < 1.0):
            raise ValueError("oct_soft_cutoff must be in (0, 1)")
        if self.oct_train not in ("milp", "gradient", "hybrid"):
            raise ValueError("oct_train must be 'milp', 'gradient', or 'hybrid'")
        if self.oct_learning_rate <= 0:
            raise ValueError("oct_learning_rate must be > 0")
        if self.oct_max_iter < 1:
            raise ValueError("oct_max_iter must be >= 1")
        if self.oct_split_steepness is not None and self.oct_split_steepness <= 0:
            raise ValueError("oct_split_steepness must be > 0")

        y = np.asarray(y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        self.n_classes_ = int(self.classes_.size)
        self._class_indices_ = np.arange(self.n_classes_)
        self.task_ = "classification"
        self._split_cursor_ = 0
        self.backend_ = self.backend

        X_enc = self._prepare_fit_X(X)
        y_enc = y_enc.astype(np.int64)

        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=np.float64)
            if sample_weight.shape[0] != X_enc.shape[0]:
                raise ValueError("sample_weight length must match n_samples")

        if self.backend == "gosdt":
            if sample_weight is not None:
                raise ValueError(
                    "backend='gosdt' does not support sample_weight "
                    "(use backend='greedy' for AdaBoost / weighted fits)"
                )
            from ._gosdt import fit_gosdt_classifier

            gosdt_state, gosdt_clf, _ = fit_gosdt_classifier(
                X_enc,
                y_enc,
                feature_kinds=self.feature_state_.feature_kinds_,
                max_depth=self.max_depth,
                regularization=self.gosdt_regularization,
                time_limit=self.gosdt_time_limit,
                n_estimators=self.gosdt_n_estimators,
                random_state=self.random_state,
                allow_small_reg=self.gosdt_allow_small_reg,
                verbose=self.gosdt_verbose,
            )
            self.gosdt_state_ = gosdt_state
            self.gosdt_clf_ = gosdt_clf
            self.tree_ = None
            return self

        if self.backend == "oct":
            if sample_weight is not None:
                raise ValueError(
                    "backend='oct' does not support sample_weight "
                    "(use backend='greedy' for AdaBoost / weighted fits)"
                )
            if self.oct_train == "gradient":
                from ._soft_oct import fit_soft_oct

                soft = fit_soft_oct(
                    X_enc,
                    y_enc.astype(float),
                    max_depth=self.max_depth if self.max_depth is not None else 2,
                    binarize=self.oct_binarize,
                    soft_steepness=self.oct_soft_steepness,
                    split_steepness=self.oct_split_steepness,
                    complexity=self.oct_complexity,
                    learning_rate=self.oct_learning_rate,
                    max_iter=self.oct_max_iter,
                    learn_steepness=self.oct_learn_steepness,
                    random_state=self.random_state,
                    n_classes=self.n_classes_,
                    accelerator=self.oct_accelerator,
                    device=self.oct_device,
                )
                self.tree_ = soft.tree
                self.oct_train_ = "gradient"
                self.oct_loss_ = soft.loss
                self.oct_loss_curve_ = soft.loss_curve
                self.oct_accelerator_ = soft.accelerator
                self.oct_device_ = soft.device
                self.oct_solver_ = None
                self.oct_state_ = {
                    "centers": soft.centers,
                    "steepness": soft.steepness,
                    "feature_logits": soft.feature_logits,
                    "leaf_logits": soft.leaf_logits,
                    "binarize": soft.binarize,
                    "standardized": soft.standardized,
                    "accelerator": soft.accelerator,
                    "device": soft.device,
                }
                self.oct_binarize_mode_ = soft.binarize
                self.oct_lp_bound_ = None
                self.oct_mip_objective_ = None
                self.oct_gap_ = None
                self.oct_lp_bound_is_certificate_ = False
                self.oct_info_ = None
                self._annotate_lift(X_enc, y_enc)
                return self

            if self.oct_train == "hybrid":
                from ._oct import fit_hybrid_oct

                tree, info, state = fit_hybrid_oct(
                    X_enc,
                    y_enc.astype(float),
                    max_depth=self.max_depth if self.max_depth is not None else 2,
                    binarize=self.oct_binarize,
                    soft_steepness=self.oct_soft_steepness,
                    split_steepness=self.oct_split_steepness,
                    complexity=self.oct_complexity,
                    learning_rate=self.oct_learning_rate,
                    max_iter=self.oct_max_iter,
                    learn_steepness=self.oct_learn_steepness,
                    random_state=self.random_state,
                    time_limit=self.oct_time_limit,
                    hybrid_top_k=self.oct_hybrid_top_k,
                    n_classes=self.n_classes_,
                    accelerator=self.oct_accelerator,
                    device=self.oct_device,
                    solver=self.oct_solver,
                )
                self.tree_ = tree
                self.oct_info_ = info
                self.oct_state_ = state
                self.oct_train_ = "hybrid"
                self.oct_lp_bound_ = info.lp_bound
                self.oct_mip_objective_ = info.mip_objective
                self.oct_gap_ = info.gap
                self.oct_lp_bound_is_certificate_ = True
                self.oct_certificate_scope_ = info.certificate_scope
                self.oct_incumbent_objective_ = info.incumbent_objective
                self.oct_loss_curve_ = state["gradient_loss_curve"]
                self.oct_loss_ = state["gradient_loss"]
                self.oct_binarize_mode_ = info.binarize_mode
                self.oct_accelerator_ = state.get("accelerator")
                self.oct_device_ = state.get("device")
                self.oct_solver_ = info.mip_solver
                self._annotate_lift(X_enc, y_enc)
                return self

            from ._oct import fit_oct_classifier

            tree, info, state = fit_oct_classifier(
                X_enc,
                y_enc,
                feature_kinds=self.feature_state_.feature_kinds_,
                max_depth=self.max_depth if self.max_depth is not None else 2,
                complexity=self.oct_complexity,
                time_limit=self.oct_time_limit,
                n_thresholds=self.oct_n_thresholds,
                already_binary=self.oct_already_binary,
                binarize=self.oct_binarize,
                soft_steepness=self.oct_soft_steepness,
                soft_cutoff=self.oct_soft_cutoff,
                lp_use_soft=self.oct_lp_use_soft,
                n_classes=self.n_classes_,
                solver=self.oct_solver,
            )
            self.tree_ = tree
            self.oct_info_ = info
            self.oct_state_ = state
            self.oct_lp_bound_ = info.lp_bound
            self.oct_mip_objective_ = info.mip_objective
            self.oct_gap_ = info.gap
            self.oct_binarize_mode_ = info.binarize_mode
            self.oct_lp_bound_is_certificate_ = info.lp_bound_is_certificate
            self.oct_train_ = "milp"
            self.oct_accelerator_ = None
            self.oct_device_ = None
            self.oct_solver_ = info.mip_solver
            self._annotate_lift(X_enc, y_enc)
            return self

        self.tree_ = self._grow(X_enc, y_enc, depth=0, sample_weight=sample_weight)
        self._annotate_lift(X_enc, y_enc)
        return self

    def predict(self, X):
        check_is_fitted(self, ["backend_", "classes_"])
        X_enc = self._prepare_predict_X(X)
        if self.backend_ == "gosdt":
            from ._gosdt import predict_gosdt

            pred_enc = np.asarray(predict_gosdt(self.gosdt_state_, self.gosdt_clf_, X_enc))
            # Fitted on encoded labels 0..n_classes-1
            if pred_enc.dtype.kind in "iuf":
                pred_enc = pred_enc.astype(int)
                return self.classes_[pred_enc]
            return pred_enc

        preds = []
        for row in X_enc:
            leaf = self._apply_row(row, self.tree_)
            preds.append(self.classes_[leaf.prediction])
        return np.asarray(preds)

    def predict_proba(self, X):
        check_is_fitted(self, ["backend_", "classes_"])
        X_enc = self._prepare_predict_X(X)
        if self.backend_ == "gosdt":
            from ._gosdt import predict_proba_gosdt

            proba = np.asarray(
                predict_proba_gosdt(self.gosdt_state_, self.gosdt_clf_, X_enc),
                dtype=float,
            )
            if proba.shape[1] == self.n_classes_:
                return proba
            out = np.zeros((X_enc.shape[0], self.n_classes_), dtype=float)
            out[:, : proba.shape[1]] = proba
            return out

        proba = np.zeros((X_enc.shape[0], self.n_classes_), dtype=float)
        for i, row in enumerate(X_enc):
            leaf = self._apply_row(row, self.tree_)
            counts = np.asarray(leaf.value, dtype=float)
            total = counts.sum()
            if total <= 0:
                proba[i] = 1.0 / self.n_classes_
            else:
                proba[i] = counts / total
        return proba


class RobustDecisionTreeRegressor(RegressorMixin, _RobustTreeBase):
    """Stabilized single decision tree regressor (greedy backend only).

    ``backend`` must be ``'greedy'`` — GOSDT is classification-only.
    Supports categorical features and missing values like the classifier.
    """

    def __init__(
        self,
        *,
        backend: str = "greedy",
        criterion: str = "minimax_variance",
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_child_fraction: float = 0.0,
        min_impurity_decrease: float = 0.0,
        cyclic_features: bool = True,
        cyclic_mode: str = "soft",
        use_hoeffding: bool = False,
        hoeffding_delta: float = 0.05,
        hoeffding_range: float = 1.0,
        adversarial_epsilon: float = 0.0,
        categorical_features: CategoricalSpec = None,
        max_categories_exhaustive: int = 8,
        gosdt_regularization: float = 0.05,
        gosdt_time_limit: Optional[int] = 60,
        gosdt_n_estimators: int = 40,
        gosdt_allow_small_reg: bool = False,
        gosdt_verbose: bool = False,
        oct_complexity: float = 0.01,
        oct_time_limit: Optional[float] = 60.0,
        oct_n_thresholds: int = 3,
        oct_already_binary: bool = False,
        oct_binarize: str = "hard",
        oct_soft_steepness: float = 10.0,
        oct_soft_cutoff: float = 0.5,
        oct_lp_use_soft: bool = False,
        oct_train: str = "milp",
        oct_learning_rate: float = 0.05,
        oct_max_iter: int = 200,
        oct_learn_steepness: bool = False,
        oct_split_steepness: Optional[float] = None,
        oct_hybrid_top_k: Optional[int] = None,
        oct_accelerator: str = "auto",
        oct_device: str = "auto",
        oct_solver: str = "auto",
        random_state: Optional[int] = None,
    ):
        self.backend = backend
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_child_fraction = min_child_fraction
        self.min_impurity_decrease = min_impurity_decrease
        self.cyclic_features = cyclic_features
        self.cyclic_mode = cyclic_mode
        self.use_hoeffding = use_hoeffding
        self.hoeffding_delta = hoeffding_delta
        self.hoeffding_range = hoeffding_range
        self.adversarial_epsilon = adversarial_epsilon
        self.categorical_features = categorical_features
        self.max_categories_exhaustive = max_categories_exhaustive
        self.gosdt_regularization = gosdt_regularization
        self.gosdt_time_limit = gosdt_time_limit
        self.gosdt_n_estimators = gosdt_n_estimators
        self.gosdt_allow_small_reg = gosdt_allow_small_reg
        self.gosdt_verbose = gosdt_verbose
        self.oct_complexity = oct_complexity
        self.oct_time_limit = oct_time_limit
        self.oct_n_thresholds = oct_n_thresholds
        self.oct_already_binary = oct_already_binary
        self.oct_binarize = oct_binarize
        self.oct_soft_steepness = oct_soft_steepness
        self.oct_soft_cutoff = oct_soft_cutoff
        self.oct_lp_use_soft = oct_lp_use_soft
        self.oct_train = oct_train
        self.oct_learning_rate = oct_learning_rate
        self.oct_max_iter = oct_max_iter
        self.oct_learn_steepness = oct_learn_steepness
        self.oct_split_steepness = oct_split_steepness
        self.oct_hybrid_top_k = oct_hybrid_top_k
        self.oct_accelerator = oct_accelerator
        self.oct_device = oct_device
        self.oct_solver = oct_solver
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        self._validate_params_common()
        if self.backend != "greedy":
            raise ValueError(
                "RobustDecisionTreeRegressor only supports backend='greedy' "
                "(GOSDT/OCT are classification-only)"
            )
        if self.criterion not in ("minimax_variance", "squared_error"):
            raise ValueError(f"Unsupported criterion: {self.criterion}")

        y = np.asarray(y, dtype=np.float64)
        # Align lengths via check; allow NaN in X through our encoder
        if hasattr(X, "shape") and X.shape[0] != y.shape[0]:
            raise ValueError("X and y length mismatch")

        self.task_ = "regression"
        self._class_indices_ = None
        self.n_classes_ = 0
        self._split_cursor_ = 0
        self.backend_ = "greedy"

        X_enc = self._prepare_fit_X(X)

        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=np.float64)
            if sample_weight.shape[0] != X_enc.shape[0]:
                raise ValueError("sample_weight length must match n_samples")

        self.tree_ = self._grow(X_enc, y, depth=0, sample_weight=sample_weight)
        return self

    def predict(self, X):
        check_is_fitted(self, "tree_")
        X_enc = self._prepare_predict_X(X)
        preds = np.empty(X_enc.shape[0], dtype=float)
        for i, row in enumerate(X_enc):
            leaf = self._apply_row(row, self.tree_)
            preds[i] = float(leaf.prediction)
        return preds
