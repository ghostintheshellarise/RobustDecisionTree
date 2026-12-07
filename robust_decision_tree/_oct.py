"""Optimal Classification Tree backend via LP relaxation then MILP (scipy HiGHS).

Follows the practical OCT workflow described in ``Using LP to speed up solving MILP``:

1. Build a Mixed-Integer Linear Program whose binaries encode splits / routing /
   leaf labels (Bertsimas–Dunn style, axis-aligned, binary features).
2. Solve the **LP relaxation** (drop integrality) to obtain a dual bound over the
   continuous polytope that contains every integer-feasible tree.
3. If the LP solution is already integer, stop; otherwise solve the **MILP** for
   a globally optimal integer tree, using the LP bound as certification context.

Requires ``scipy`` (pulled in by scikit-learn). Optional commercial solvers are
not required for this first slice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


class OCTNotAvailableError(ImportError):
    """Raised when SciPy MILP/LP solvers are unavailable."""


def _import_scipy_opt():
    try:
        from scipy.optimize import Bounds, LinearConstraint, linprog, milp
    except ImportError as exc:  # pragma: no cover
        raise OCTNotAvailableError(
            "backend='oct' requires SciPy (scipy.optimize.linprog / milp). "
            "Install with: pip install 'robust-decision-tree[oct]' "
            "or: pip install scipy"
        ) from exc
    return Bounds, LinearConstraint, linprog, milp


@dataclass
class OCTSolveInfo:
    """Diagnostics from the LP → MILP solve."""

    lp_bound: float
    mip_objective: float
    gap: float
    lp_integer: bool
    lp_status: str
    mip_status: str
    n_branch_nodes: int
    n_leaves: int
    n_binarized_features: int
    complexity_penalty: float
    time_limit: Optional[float]


def _quantile_thresholds(col: np.ndarray, n_thresholds: int) -> np.ndarray:
    finite = col[np.isfinite(col)]
    if finite.size == 0:
        return np.array([], dtype=float)
    uniq = np.unique(finite)
    if uniq.size <= 1:
        return np.array([], dtype=float)
    # Midpoints between consecutive unique values, capped by n_thresholds
    mids = 0.5 * (uniq[:-1] + uniq[1:])
    if mids.size <= n_thresholds:
        return mids.astype(float)
    qs = np.linspace(0, 1, n_thresholds + 2)[1:-1]
    chosen = np.unique(np.quantile(finite, qs))
    # Map quantiles to nearest midpoints for valid ≤ splits
    out = []
    for q in chosen:
        out.append(mids[np.argmin(np.abs(mids - q))])
    return np.unique(np.asarray(out, dtype=float))


def binarize_features(
    X: np.ndarray,
    *,
    feature_kinds: Optional[np.ndarray],
    n_thresholds: int,
    already_binary: bool,
) -> Tuple[np.ndarray, List[Tuple[int, Optional[float], str]]]:
    """Expand numeric columns into threshold indicators; keep binary/categorical codes.

    Returns
    -------
    X_bin : (n_samples, n_bin_features) float array in {0,1} (NaN → 0)
    meta : list of (source_feature_index, threshold_or_None, kind)
        kind is 'threshold' | 'binary' | 'categorical_code'
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if feature_kinds is None:
        feature_kinds = np.array(["numeric"] * p)

    cols: List[np.ndarray] = []
    meta: List[Tuple[int, Optional[float], str]] = []

    for j in range(p):
        col = X[:, j]
        kind = str(feature_kinds[j])
        finite = col[np.isfinite(col)]
        if already_binary or (
            finite.size > 0 and np.all(np.isin(np.unique(finite), [0.0, 1.0]))
        ):
            b = np.zeros(n, dtype=float)
            mask = np.isfinite(col)
            b[mask] = (col[mask] > 0.5).astype(float)
            cols.append(b)
            meta.append((j, None, "binary"))
            continue
        if kind == "categorical":
            # Treat encoded category id > 0 as positive bit (one-vs-rest light)
            # Full multi-category OCT is deferred; codes still give a usable slice.
            b = np.zeros(n, dtype=float)
            mask = np.isfinite(col)
            b[mask] = (col[mask] != 0).astype(float)
            cols.append(b)
            meta.append((j, None, "categorical_code"))
            continue
        thr = _quantile_thresholds(col, n_thresholds)
        if thr.size == 0:
            # Degenerate column → constant 0 feature (solver will ignore via obj)
            cols.append(np.zeros(n, dtype=float))
            meta.append((j, None, "threshold"))
            continue
        for t in thr:
            b = np.zeros(n, dtype=float)
            mask = np.isfinite(col)
            b[mask] = (col[mask] <= float(t)).astype(float)
            cols.append(b)
            meta.append((j, float(t), "threshold"))

    if not cols:
        raise ValueError("OCT binarization produced zero features")
    return np.column_stack(cols), meta


def _ancestors(leaf: int, n_branch: int) -> List[Tuple[int, str]]:
    """Return (branch_node_index_0based, 'left'|'right') along the path to leaf."""
    # Nodes are 1-indexed in the complete binary tree; leaves start at n_branch+1
    path: List[Tuple[int, str]] = []
    node = leaf
    while node > 1:
        parent = node // 2
        side = "left" if node == 2 * parent else "right"
        if parent <= n_branch:
            path.append((parent - 1, side))
        node = parent
    path.reverse()
    return path


class _OCTModel:
    """Packed LP/MILP matrices for a depth-limited OCT on binary features."""

    def __init__(
        self,
        X_bin: np.ndarray,
        y: np.ndarray,
        *,
        max_depth: int,
        complexity: float,
    ):
        if max_depth < 1:
            raise ValueError("OCT max_depth must be >= 1")
        self.X = np.asarray(X_bin, dtype=float)
        self.y = np.asarray(y, dtype=float)
        if not np.all(np.isin(self.y, [0.0, 1.0])):
            raise ValueError("OCT first slice supports binary labels encoded as 0/1")
        self.n, self.p = self.X.shape
        self.D = int(max_depth)
        self.complexity = float(complexity)
        self.n_branch = (1 << self.D) - 1
        self.n_leaf = 1 << self.D

        # Variable layout:
        # a[j,t] : p * n_branch
        # c[ℓ]   : n_leaf
        # z[i,ℓ] : n * n_leaf
        # w[i,ℓ] : n * n_leaf   (= c[ℓ] * z[i,ℓ])
        # loss[i]: n
        self.off_a = 0
        self.off_c = self.off_a + self.p * self.n_branch
        self.off_z = self.off_c + self.n_leaf
        self.off_w = self.off_z + self.n * self.n_leaf
        self.off_loss = self.off_w + self.n * self.n_leaf
        self.n_vars = self.off_loss + self.n

        self._leaf_paths = [
            _ancestors(self.n_branch + 1 + ell, self.n_branch)
            for ell in range(self.n_leaf)
        ]
        self.A_eq, self.b_eq, self.A_ub, self.b_ub = self._build_constraints()
        self.c = self._build_objective()

    def _a_idx(self, j: int, t: int) -> int:
        return self.off_a + j * self.n_branch + t

    def _c_idx(self, ell: int) -> int:
        return self.off_c + ell

    def _z_idx(self, i: int, ell: int) -> int:
        return self.off_z + i * self.n_leaf + ell

    def _w_idx(self, i: int, ell: int) -> int:
        return self.off_w + i * self.n_leaf + ell

    def _loss_idx(self, i: int) -> int:
        return self.off_loss + i

    def _build_objective(self) -> np.ndarray:
        c = np.zeros(self.n_vars, dtype=float)
        # Normalized misclassification
        c[self.off_loss : self.off_loss + self.n] = 1.0 / max(self.n, 1)
        # Complexity penalty on number of splits (each branch uses exactly one feature)
        if self.complexity != 0.0:
            for t in range(self.n_branch):
                for j in range(self.p):
                    c[self._a_idx(j, t)] += self.complexity
        return c

    def _build_constraints(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        eq_rows: List[np.ndarray] = []
        eq_rhs: List[float] = []
        ub_rows: List[np.ndarray] = []
        ub_rhs: List[float] = []

        def new_row() -> np.ndarray:
            return np.zeros(self.n_vars, dtype=float)

        # Exactly one feature per branch node
        for t in range(self.n_branch):
            row = new_row()
            for j in range(self.p):
                row[self._a_idx(j, t)] = 1.0
            eq_rows.append(row)
            eq_rhs.append(1.0)

        # Each sample assigned to exactly one leaf
        for i in range(self.n):
            row = new_row()
            for ell in range(self.n_leaf):
                row[self._z_idx(i, ell)] = 1.0
            eq_rows.append(row)
            eq_rhs.append(1.0)

        # Routing (binary features): left ⇒ chosen feature == 0; right ⇒ == 1
        for i in range(self.n):
            xi = self.X[i]
            for ell in range(self.n_leaf):
                for t, side in self._leaf_paths[ell]:
                    # s_i,t = ∑_j X_ij a_jt
                    # left:  s <= 1 - z   →  s + z <= 1
                    # right: s >= z       →  -s + z <= 0
                    row = new_row()
                    for j in range(self.p):
                        row[self._a_idx(j, t)] = float(xi[j])
                    if side == "left":
                        row[self._z_idx(i, ell)] = 1.0
                        ub_rows.append(row)
                        ub_rhs.append(1.0)
                    else:
                        row *= -1.0
                        row[self._z_idx(i, ell)] += 1.0
                        ub_rows.append(row)
                        ub_rhs.append(0.0)

        # Linearize w = c * z
        for i in range(self.n):
            for ell in range(self.n_leaf):
                # w <= z
                row = new_row()
                row[self._w_idx(i, ell)] = 1.0
                row[self._z_idx(i, ell)] = -1.0
                ub_rows.append(row)
                ub_rhs.append(0.0)
                # w <= c
                row = new_row()
                row[self._w_idx(i, ell)] = 1.0
                row[self._c_idx(ell)] = -1.0
                ub_rows.append(row)
                ub_rhs.append(0.0)
                # w >= z + c - 1  →  -w + z + c <= 1
                row = new_row()
                row[self._w_idx(i, ell)] = -1.0
                row[self._z_idx(i, ell)] = 1.0
                row[self._c_idx(ell)] = 1.0
                ub_rows.append(row)
                ub_rhs.append(1.0)

        # Loss linearization: loss >= y - pred, loss >= pred - y
        for i in range(self.n):
            yi = float(self.y[i])
            # pred = ∑_ℓ w_iℓ
            # loss - ∑ w >= -? wait: loss >= y - pred → loss + pred >= y → loss + ∑w >= y
            # as UB form: -loss - ∑w <= -y
            row = new_row()
            row[self._loss_idx(i)] = -1.0
            for ell in range(self.n_leaf):
                row[self._w_idx(i, ell)] = -1.0
            ub_rows.append(row)
            ub_rhs.append(-yi)
            # loss >= pred - y → loss - pred >= -y → -loss + pred <= y
            row = new_row()
            row[self._loss_idx(i)] = -1.0
            for ell in range(self.n_leaf):
                row[self._w_idx(i, ell)] = 1.0
            ub_rows.append(row)
            ub_rhs.append(yi)

        A_eq = np.vstack(eq_rows) if eq_rows else np.zeros((0, self.n_vars))
        b_eq = np.asarray(eq_rhs, dtype=float)
        A_ub = np.vstack(ub_rows) if ub_rows else np.zeros((0, self.n_vars))
        b_ub = np.asarray(ub_rhs, dtype=float)
        return A_eq, b_eq, A_ub, b_ub

    def bounds_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        lb = np.zeros(self.n_vars, dtype=float)
        ub = np.ones(self.n_vars, dtype=float)
        return lb, ub

    def integrality(self) -> np.ndarray:
        integ = np.zeros(self.n_vars, dtype=int)
        # a, c, z integer; w and loss can be continuous (forced integer by products)
        integ[self.off_a : self.off_z + self.n * self.n_leaf] = 1
        return integ


def _extract_tree_from_solution(
    model: _OCTModel,
    x: np.ndarray,
    *,
    bin_meta: List[Tuple[int, Optional[float], str]],
    n_classes: int,
) -> Any:
    """Build the package ``_Node`` tree from an integer OCT solution."""
    from .tree import _Node

    a = x[model.off_a : model.off_c].reshape(model.p, model.n_branch)
    c = x[model.off_c : model.off_z]
    # Majority leaf labels from c (binary → class index)
    leaf_pred = (c >= 0.5).astype(int)

    def feature_at(t: int) -> Tuple[int, float, str]:
        j_bin = int(np.argmax(a[:, t]))
        src, thr, kind = bin_meta[j_bin]
        if kind == "threshold":
            return src, float(thr) if thr is not None else 0.0, kind
        # binary / categorical_code: split on encoded value <= 0.5 goes left
        return src, 0.5, kind

    def make_leaf(ell: int, depth: int) -> _Node:
        pred = int(leaf_pred[ell])
        value = np.zeros(n_classes, dtype=float)
        value[pred] = 1.0
        return _Node(
            is_leaf=True,
            prediction=pred,
            value=value,
            n_samples=0,
            impurity=0.0,
            depth=depth,
        )

    def build_branch(t_one_based: int, depth: int) -> _Node:
        # If this index is a leaf index
        if t_one_based > model.n_branch:
            ell = t_one_based - model.n_branch - 1
            return make_leaf(ell, depth)
        t = t_one_based - 1
        feat, thr, kind = feature_at(t)
        # OCT routing on a binary indicator b: left means b==0, right means b==1.
        # Our sklearn-style walker uses left := (x <= threshold).
        # - For raw binary x: b=x, threshold 0.5 → left is x==0. OK.
        # - For threshold indicator b=I(x<=τ): left means b==0 ⇒ x>τ, which is the
        #   *right* child of an (x<=τ) split — swap children when materializing.
        oct_left = build_branch(2 * t_one_based, depth + 1)
        oct_right = build_branch(2 * t_one_based + 1, depth + 1)
        if kind == "threshold":
            left, right = oct_right, oct_left
        else:
            left, right = oct_left, oct_right
        return _Node(
            is_leaf=False,
            prediction=0,
            value=np.zeros(n_classes, dtype=float),
            n_samples=0,
            impurity=0.0,
            feature=feat,
            threshold=float(thr),
            categories_left=None,
            missing_go_left=True,
            left=left,
            right=right,
            depth=depth,
        )

    return build_branch(1, 0)


def fit_oct_classifier(
    X: np.ndarray,
    y: np.ndarray,
    *,
    feature_kinds: Optional[np.ndarray] = None,
    max_depth: Optional[int] = 2,
    complexity: float = 0.01,
    time_limit: Optional[float] = 60.0,
    n_thresholds: int = 3,
    already_binary: bool = False,
    n_classes: int = 2,
) -> Tuple[Any, OCTSolveInfo, Dict[str, Any]]:
    """Fit a globally optimal shallow classification tree via LP then MILP.

    Returns
    -------
    tree : _Node
    info : OCTSolveInfo
    state : dict with binarization meta for interpretability
    """
    Bounds, LinearConstraint, linprog, milp = _import_scipy_opt()

    if max_depth is None:
        max_depth = 2
    if n_classes != 2:
        raise ValueError(
            "backend='oct' first slice supports binary classification only "
            f"(got n_classes={n_classes})"
        )

    y = np.asarray(y)
    # Expect 0..n_classes-1 encoding from the estimator
    if set(np.unique(y).tolist()) - {0, 1}:
        raise ValueError("OCT backend expects binary labels encoded as 0/1")

    X_bin, bin_meta = binarize_features(
        X,
        feature_kinds=feature_kinds,
        n_thresholds=n_thresholds,
        already_binary=already_binary,
    )
    model = _OCTModel(X_bin, y.astype(float), max_depth=max_depth, complexity=complexity)
    lb, ub = model.bounds_arrays()
    bounds_list = list(zip(lb.tolist(), ub.tolist()))

    # --- Phase 1: LP relaxation ---
    lp = linprog(
        model.c,
        A_ub=model.A_ub if model.A_ub.size else None,
        b_ub=model.b_ub if model.A_ub.size else None,
        A_eq=model.A_eq if model.A_eq.size else None,
        b_eq=model.b_eq if model.A_eq.size else None,
        bounds=bounds_list,
        method="highs",
    )
    if not lp.success:
        raise RuntimeError(f"OCT LP relaxation failed: {lp.message}")

    lp_bound = float(lp.fun)
    lp_x = np.asarray(lp.x, dtype=float)
    # Check integrality on a, c, z blocks
    int_slice = lp_x[model.off_a : model.off_z + model.n * model.n_leaf]
    lp_integer = bool(np.all(np.abs(int_slice - np.rint(int_slice)) <= 1e-5))

    mip_x = lp_x
    mip_obj = lp_bound
    mip_status = "lp_integer"
    if not lp_integer:
        # --- Phase 2: MILP ---
        # Convert eq to two-sided LinearConstraint together with ub
        # SciPy milp: one LinearConstraint with finite lb/ub per row.
        A_rows = []
        bl = []
        bu = []
        if model.A_eq.size:
            A_rows.append(model.A_eq)
            bl.append(model.b_eq)
            bu.append(model.b_eq)
        if model.A_ub.size:
            A_rows.append(model.A_ub)
            bl.append(np.full(model.A_ub.shape[0], -np.inf))
            bu.append(model.b_ub)
        A = np.vstack(A_rows)
        b_l = np.concatenate(bl)
        b_u = np.concatenate(bu)
        constraints = LinearConstraint(A, b_l, b_u)
        options: Dict[str, Any] = {}
        if time_limit is not None:
            options["time_limit"] = float(time_limit)
        mip = milp(
            model.c,
            constraints=constraints,
            bounds=Bounds(lb, ub),
            integrality=model.integrality(),
            options=options or None,
        )
        if mip.x is None:
            raise RuntimeError(f"OCT MILP failed: {mip.message}")
        mip_x = np.asarray(mip.x, dtype=float)
        mip_obj = float(mip.fun) if mip.fun is not None else float(model.c @ mip_x)
        mip_status = "optimal" if mip.status == 0 else str(mip.message)

    gap = 0.0
    if abs(mip_obj) > 1e-12:
        gap = max(0.0, (mip_obj - lp_bound) / abs(mip_obj))
    else:
        gap = max(0.0, mip_obj - lp_bound)

    tree = _extract_tree_from_solution(
        model, np.rint(mip_x), bin_meta=bin_meta, n_classes=n_classes
    )
    info = OCTSolveInfo(
        lp_bound=lp_bound,
        mip_objective=mip_obj,
        gap=float(gap),
        lp_integer=lp_integer,
        lp_status="optimal" if lp.success else str(lp.message),
        mip_status=mip_status,
        n_branch_nodes=model.n_branch,
        n_leaves=model.n_leaf,
        n_binarized_features=model.p,
        complexity_penalty=complexity,
        time_limit=time_limit,
    )
    state = {
        "bin_meta": bin_meta,
        "max_depth": max_depth,
        "X_bin_train_shape": X_bin.shape,
        "feature_kinds": feature_kinds,
    }
    return tree, info, state


def decision_paths_from_tree(
    tree: Any,
    feature_names: Optional[Sequence[str]] = None,
) -> List[str]:
    """Export root→leaf conjunctions (mutation-path style strings)."""

    paths: List[str] = []

    def fname(j: int) -> str:
        if feature_names is not None and 0 <= j < len(feature_names):
            return str(feature_names[j])
        return f"f{j}"

    def walk(node: Any, conj: List[str]) -> None:
        if node.is_leaf:
            paths.append(
                " AND ".join(conj) + (f" => class={node.prediction}" if conj else f"ROOT => class={node.prediction}")
            )
            return
        assert node.feature is not None and node.left is not None and node.right is not None
        thr = node.threshold if node.threshold is not None else 0.5
        walk(node.left, conj + [f"{fname(node.feature)} <= {thr:g}"])
        walk(node.right, conj + [f"{fname(node.feature)} > {thr:g}"])

    walk(tree, [])
    return paths
