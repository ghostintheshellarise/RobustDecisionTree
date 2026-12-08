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
    binarize_mode: str = "hard"
    soft_steepness: Optional[float] = None
    lp_used_soft: bool = False
    lp_bound_is_certificate: bool = True
    incumbent_objective: Optional[float] = None
    certificate_scope: str = "formulation"
    mip_solver: str = "highs"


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


def soft_activation(z: np.ndarray, kind: str) -> np.ndarray:
    """Map unbounded ``z`` into (0, 1) with a C∞ squash.

    Parameters
    ----------
    z : array
        Pre-activation, typically ``steepness * (x - center)`` or
        ``steepness * (threshold - x)``.
    kind : {'sigmoid', 'tanh'}
        ``sigmoid`` → ``1/(1+e^{-z})``;
        ``tanh`` → ``0.5*(tanh(z)+1)`` (same range, slightly different tails).
    """
    z = np.asarray(z, dtype=float)
    if kind == "sigmoid":
        zc = np.clip(z, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-zc))
    if kind == "tanh":
        return 0.5 * (np.tanh(z) + 1.0)
    raise ValueError("soft activation kind must be 'sigmoid' or 'tanh'")


def hard_readout(soft: np.ndarray, cutoff: float = 0.5) -> np.ndarray:
    """Discrete gene-presence / bit readout: ``1{soft >= cutoff}``."""
    out = np.zeros_like(soft, dtype=float)
    mask = np.isfinite(soft)
    out[mask] = (soft[mask] >= float(cutoff)).astype(float)
    return out


def resolve_binarize_mode(binarize: str, already_binary: bool) -> str:
    """Normalize API aliases into a canonical mode string."""
    mode = str(binarize).lower().strip()
    aliases = {
        "hard": "hard",
        "threshold": "hard",
        "hard_threshold": "hard",
        "sigmoid": "sigmoid",
        "tanh": "tanh",
        "already_binary": "already_binary",
        "binary": "already_binary",
    }
    if mode not in aliases:
        raise ValueError(
            "oct_binarize must be one of 'hard', 'sigmoid', 'tanh', "
            f"'already_binary' (got {binarize!r})"
        )
    mode = aliases[mode]
    if already_binary:
        return "already_binary"
    return mode


def encode_oct_features(
    X: np.ndarray,
    *,
    feature_kinds: Optional[np.ndarray],
    n_thresholds: int,
    binarize: str = "hard",
    already_binary: bool = False,
    soft_steepness: float = 10.0,
    soft_cutoff: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, Optional[float], str]], Dict[str, Any]]:
    """Soft/hard feature encoding stage feeding the OCT LP/MILP.

    Returns
    -------
    X_soft : float array in [0, 1] (continuously differentiable surrogate scores)
    X_hard : float array in {0, 1} (``X_soft >= soft_cutoff`` discrete readout)
    meta : list of (source_feature_index, threshold_or_center, kind)
    info : encoding diagnostics

    Soft vs hard
    ------------
    - **Soft** (``sigmoid`` / ``tanh``): C∞ map of continuous or fractional scores
      toward binary gene presence. Used as a differentiable surrogate; optionally
      fed to the LP relaxation when ``lp_use_soft=True``.
    - **Hard**: ``1{soft >= soft_cutoff}`` (default 0.5). Feeds the MIP integer
      tree and mutation-path reporting so paths read as crisp gene presence.
    - **already_binary** / auto-detected 0/1 panels: skip the squash; soft=hard.
    - **hard** mode: classic quantile ``I(x <= τ)`` indicators (soft equals hard).
    """
    mode = resolve_binarize_mode(binarize, already_binary)
    if soft_steepness < 0:
        raise ValueError("oct_soft_steepness must be >= 0")
    if not (0.0 < soft_cutoff < 1.0):
        raise ValueError("oct_soft_cutoff must be in (0, 1)")

    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if feature_kinds is None:
        feature_kinds = np.array(["numeric"] * p)

    soft_cols: List[np.ndarray] = []
    meta: List[Tuple[int, Optional[float], str]] = []
    beta = float(soft_steepness)

    for j in range(p):
        col = X[:, j]
        kind = str(feature_kinds[j])
        finite = col[np.isfinite(col)]
        is_binary_col = finite.size > 0 and np.all(
            np.isin(np.unique(finite), [0.0, 1.0])
        )

        if mode == "already_binary" or is_binary_col:
            # Crisp 0/1 mutation panels: soft == hard; no squash needed.
            s = np.zeros(n, dtype=float)
            mask = np.isfinite(col)
            s[mask] = (col[mask] >= 0.5).astype(float)
            soft_cols.append(s)
            meta.append((j, 0.5, "binary"))
            continue

        if kind == "categorical":
            s = np.zeros(n, dtype=float)
            mask = np.isfinite(col)
            s[mask] = (col[mask] != 0).astype(float)
            soft_cols.append(s)
            meta.append((j, None, "categorical_code"))
            continue

        if mode in ("sigmoid", "tanh"):
            # One soft "presence" channel per feature, centered at the median
            # (continuous mutation / expression / VAF scores → near-binary).
            # Optionally also emit soft ≤τ indicators when n_thresholds > 1.
            center = float(np.median(finite)) if finite.size else 0.0
            s = np.zeros(n, dtype=float)
            mask = np.isfinite(col)
            s[mask] = soft_activation(beta * (col[mask] - center), mode)
            soft_cols.append(s)
            meta.append((j, center, "soft_presence"))
            if n_thresholds > 1:
                thr = _quantile_thresholds(col, n_thresholds)
                for t in thr:
                    st = np.zeros(n, dtype=float)
                    # Approximates I(x <= τ): high when x is below τ
                    st[mask] = soft_activation(beta * (float(t) - col[mask]), mode)
                    soft_cols.append(st)
                    meta.append((j, float(t), "soft_threshold"))
            continue

        # mode == "hard": classic hard quantile indicators
        thr = _quantile_thresholds(col, n_thresholds)
        if thr.size == 0:
            soft_cols.append(np.zeros(n, dtype=float))
            meta.append((j, None, "threshold"))
            continue
        for t in thr:
            b = np.zeros(n, dtype=float)
            mask = np.isfinite(col)
            b[mask] = (col[mask] <= float(t)).astype(float)
            soft_cols.append(b)
            meta.append((j, float(t), "threshold"))

    if not soft_cols:
        raise ValueError("OCT binarization produced zero features")

    X_soft = np.column_stack(soft_cols)
    X_hard = hard_readout(X_soft, cutoff=soft_cutoff)
    # Hard modes / already-binary: soft already in {0,1}
    if mode in ("hard", "already_binary"):
        X_hard = X_soft.copy()
        X_hard[~np.isfinite(X_hard)] = 0.0

    info = {
        "mode": mode,
        "soft_steepness": beta if mode in ("sigmoid", "tanh") else None,
        "soft_cutoff": soft_cutoff,
        "n_soft_features": X_soft.shape[1],
    }
    return X_soft, X_hard, meta, info


def binarize_features(
    X: np.ndarray,
    *,
    feature_kinds: Optional[np.ndarray],
    n_thresholds: int,
    already_binary: bool,
) -> Tuple[np.ndarray, List[Tuple[int, Optional[float], str]]]:
    """Backward-compatible hard binarization (returns hard bits only)."""
    _soft, X_hard, meta, _info = encode_oct_features(
        X,
        feature_kinds=feature_kinds,
        n_thresholds=n_thresholds,
        binarize="already_binary" if already_binary else "hard",
        already_binary=already_binary,
    )
    return X_hard, meta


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
        feature_allow: Optional[np.ndarray] = None,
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
        self.feature_allow = (
            None if feature_allow is None else np.asarray(feature_allow, dtype=bool)
        )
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
        if self.feature_allow is not None:
            for t in range(self.n_branch):
                for j in range(self.p):
                    if not self.feature_allow[t, j]:
                        ub[self._a_idx(j, t)] = 0.0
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
        if kind in ("threshold", "soft_threshold", "soft_presence"):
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
        # - binary / soft_presence σ(β(x-c)): hard 1 ⇒ x >= c; left (bit0) ⇒ x < c
        #   ≈ walker left with threshold c (ties at c go left; rare).
        # - threshold / soft_threshold ≈ I(x<=τ): left (bit0) ⇒ x>τ → swap for ≤ tree.
        oct_left = build_branch(2 * t_one_based, depth + 1)
        oct_right = build_branch(2 * t_one_based + 1, depth + 1)
        if kind in ("threshold", "soft_threshold"):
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


def _solve_lp(model: _OCTModel, linprog):
    lb, ub = model.bounds_arrays()
    bounds_list = list(zip(lb.tolist(), ub.tolist()))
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
    return lp, np.asarray(lp.x, dtype=float), float(lp.fun)


def _solve_mip(
    model: _OCTModel,
    milp,
    Bounds,
    LinearConstraint,
    time_limit,
    incumbent_objective: Optional[float] = None,
):
    lb, ub = model.bounds_arrays()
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
    # Incumbent cut: keep only trees at least as good as the gradient candidate.
    # SciPy HiGHS has no primal warm-start vector; this is the restricted region.
    if incumbent_objective is not None and np.isfinite(incumbent_objective):
        A_rows.append(model.c.reshape(1, -1))
        bl.append(np.array([-np.inf]))
        bu.append(np.array([float(incumbent_objective) + 1e-7]))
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
    return mip_x, mip_obj, mip_status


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
    binarize: str = "hard",
    soft_steepness: float = 10.0,
    soft_cutoff: float = 0.5,
    lp_use_soft: bool = False,
    n_classes: int = 2,
    solver: str = "auto",
) -> Tuple[Any, OCTSolveInfo, Dict[str, Any]]:
    """Fit a globally optimal shallow classification tree via LP then MILP.

    Soft binarization (``binarize='sigmoid'|'tanh'``) produces a C∞ surrogate in
    (0, 1); the MIP and mutation paths always use the hard readout
    ``1{soft >= soft_cutoff}``. When ``lp_use_soft=False`` (default), the LP also
    uses hard bits so ``oct_lp_bound_`` certifies the MIP. When ``True``, the LP
    sees soft fractional encodings as a differentiable surrogate — informative,
    but **not** a rigorous dual bound for the hard-feature MIP.

    ``solver`` selects the LP/MILP stack (default SciPy HiGHS). Soft/gradient
    acceleration is separate (``oct_accelerator``).

    Returns
    -------
    tree : _Node
    info : OCTSolveInfo
    state : dict with binarization meta for interpretability
    """
    from ._oct_accel import resolve_mip_solver

    solver_choice = resolve_mip_solver(solver)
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

    X_soft, X_hard, bin_meta, enc_info = encode_oct_features(
        X,
        feature_kinds=feature_kinds,
        n_thresholds=n_thresholds,
        binarize=binarize,
        already_binary=already_binary,
        soft_steepness=soft_steepness,
        soft_cutoff=soft_cutoff,
    )

    use_soft_lp = bool(lp_use_soft) and enc_info["mode"] in ("sigmoid", "tanh")
    X_lp = X_soft if use_soft_lp else X_hard

    # MIP always on hard readout (integer gene-presence bits / crisp thresholds)
    model_mip = _OCTModel(
        X_hard, y.astype(float), max_depth=max_depth, complexity=complexity
    )

    # --- Phase 1: LP relaxation ---
    if use_soft_lp:
        model_lp = _OCTModel(
            X_lp, y.astype(float), max_depth=max_depth, complexity=complexity
        )
    else:
        model_lp = model_mip

    lp, lp_x, lp_bound = _solve_lp(model_lp, linprog)
    int_slice = lp_x[model_lp.off_a : model_lp.off_z + model_lp.n * model_lp.n_leaf]
    lp_integer = bool(np.all(np.abs(int_slice - np.rint(int_slice)) <= 1e-5))
    # Soft-LP integer solution is not automatically feasible for the hard MIP
    lp_integer_for_mip = lp_integer and (not use_soft_lp)

    mip_x = lp_x if lp_integer_for_mip else None
    mip_obj = lp_bound if lp_integer_for_mip else None
    mip_status = "lp_integer" if lp_integer_for_mip else ""
    if not lp_integer_for_mip:
        mip_x, mip_obj, mip_status = _solve_mip(
            model_mip, milp, Bounds, LinearConstraint, time_limit
        )

    assert mip_x is not None and mip_obj is not None

    gap = 0.0
    if abs(mip_obj) > 1e-12:
        gap = max(0.0, (mip_obj - lp_bound) / abs(mip_obj))
    else:
        gap = max(0.0, mip_obj - lp_bound)

    tree = _extract_tree_from_solution(
        model_mip, np.rint(mip_x), bin_meta=bin_meta, n_classes=n_classes
    )
    info = OCTSolveInfo(
        lp_bound=lp_bound,
        mip_objective=mip_obj,
        gap=float(gap),
        lp_integer=lp_integer_for_mip,
        lp_status="optimal" if lp.success else str(lp.message),
        mip_status=mip_status,
        n_branch_nodes=model_mip.n_branch,
        n_leaves=model_mip.n_leaf,
        n_binarized_features=model_mip.p,
        complexity_penalty=complexity,
        time_limit=time_limit,
        binarize_mode=enc_info["mode"],
        soft_steepness=enc_info["soft_steepness"],
        lp_used_soft=use_soft_lp,
        lp_bound_is_certificate=not use_soft_lp,
        mip_solver=solver_choice.name,
    )
    state = {
        "bin_meta": bin_meta,
        "max_depth": max_depth,
        "X_soft_train_shape": X_soft.shape,
        "X_hard_train_shape": X_hard.shape,
        "feature_kinds": feature_kinds,
        "mip_solver": solver_choice.name,
        "encode_info": enc_info,
        "X_soft_train": X_soft,
        "X_hard_train": X_hard,
    }
    return tree, info, state


def _incumbent_objective(
    X: np.ndarray,
    y: np.ndarray,
    centers: np.ndarray,
    choices: np.ndarray,
    leaf_logits: np.ndarray,
    complexity: float,
    n_branch: int,
) -> float:
    """Linear OCT objective of the hardened gradient tree on its own cuts."""
    wrong = 0.0
    n = X.shape[0]
    for i in range(n):
        node = 1
        while node <= n_branch:
            t = node - 1
            j = int(choices[t])
            val = X[i, j]
            go_left = (not np.isfinite(val)) or float(val) <= float(centers[j])
            node = 2 * node if go_left else 2 * node + 1
        ell = node - n_branch - 1
        pred = 1.0 if float(leaf_logits[ell]) >= 0.0 else 0.0
        wrong += float(pred != float(y[i]))
    return wrong / max(n, 1) + float(complexity) * n_branch


def fit_hybrid_oct(
    X: np.ndarray,
    y: np.ndarray,
    *,
    max_depth: int = 2,
    binarize: str = "sigmoid",
    soft_steepness: float = 4.0,
    split_steepness: Optional[float] = None,
    complexity: float = 0.01,
    learning_rate: float = 0.05,
    max_iter: int = 200,
    learn_steepness: bool = False,
    random_state: Optional[int] = None,
    time_limit: Optional[float] = 60.0,
    hybrid_top_k: Optional[int] = None,
    n_classes: int = 2,
    accelerator: str = "auto",
    device: str = "auto",
    solver: str = "auto",
) -> Tuple[Any, OCTSolveInfo, Dict[str, Any]]:
    """Gradient candidate, then LP→MILP on the region that candidate defines.

    The gradient step learns a center per gene (the soft 0.5 point). Those cuts
    become the only binary features in the MILP, so the LP bound certifies the
    best tree **on that restricted encoding**. ``hybrid_top_k`` further limits
    which genes each branch may test. An incumbent cut keeps the MILP from
    returning a worse objective than the gradient tree (SciPy HiGHS has no
    primal warm-start vector). Soft gradient may use NumPy / Torch / MLX;
    the MILP phase stays on SciPy HiGHS (CPU).
    """
    from ._oct_accel import resolve_mip_solver
    from ._soft_oct import _softmax, fit_soft_oct

    if hybrid_top_k is not None and hybrid_top_k < 1:
        raise ValueError("oct_hybrid_top_k must be >= 1 or None")
    solver_choice = resolve_mip_solver(solver)

    soft = fit_soft_oct(
        X,
        np.asarray(y, dtype=float),
        max_depth=max_depth,
        binarize=binarize,
        soft_steepness=soft_steepness,
        split_steepness=split_steepness,
        complexity=complexity,
        learning_rate=learning_rate,
        max_iter=max_iter,
        learn_steepness=learn_steepness,
        random_state=random_state,
        n_classes=n_classes,
        accelerator=accelerator,
        device=device,
    )
    X = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n, p = X.shape
    centers = np.asarray(soft.centers, dtype=float)
    # Bit 1 ⇔ x > center ⇔ right child of the hardened tree (x <= center goes left).
    X_hard = np.zeros((n, p), dtype=float)
    for j in range(p):
        col = X[:, j]
        mask = np.isfinite(col)
        X_hard[mask, j] = (col[mask] > centers[j]).astype(float)
    bin_meta = [(j, float(centers[j]), "soft_presence") for j in range(p)]

    alpha = _softmax(soft.feature_logits)
    n_branch = alpha.shape[0]
    choices = np.argmax(alpha, axis=1).astype(int)
    allow = np.ones((n_branch, p), dtype=bool)
    scope = "learned_thresholds"
    if hybrid_top_k is not None:
        k = min(int(hybrid_top_k), p)
        allow[:] = False
        for t in range(n_branch):
            top = np.argpartition(-alpha[t], k - 1)[:k]
            allow[t, top] = True
            allow[t, int(choices[t])] = True
        scope = "learned_thresholds_top_k"

    incumbent = _incumbent_objective(
        X, y_arr, centers, choices, soft.leaf_logits, complexity, n_branch
    )

    Bounds, LinearConstraint, linprog, milp = _import_scipy_opt()
    model = _OCTModel(
        X_hard,
        y_arr,
        max_depth=max_depth,
        complexity=complexity,
        feature_allow=allow,
    )
    lp, _lp_x, lp_bound = _solve_lp(model, linprog)
    mip_x, mip_obj, mip_status = _solve_mip(
        model,
        milp,
        Bounds,
        LinearConstraint,
        time_limit,
        incumbent_objective=incumbent,
    )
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
        lp_integer=False,
        lp_status="optimal" if lp.success else str(lp.message),
        mip_status=mip_status,
        n_branch_nodes=model.n_branch,
        n_leaves=model.n_leaf,
        n_binarized_features=model.p,
        complexity_penalty=complexity,
        time_limit=time_limit,
        binarize_mode=binarize,
        soft_steepness=float(np.mean(soft.steepness)),
        lp_used_soft=False,
        lp_bound_is_certificate=True,
        incumbent_objective=float(incumbent),
        certificate_scope=scope,
        mip_solver=solver_choice.name,
    )
    state = {
        "bin_meta": bin_meta,
        "centers": centers,
        "feature_allow": allow,
        "gradient_loss_curve": soft.loss_curve,
        "gradient_loss": soft.loss,
        "incumbent_objective": float(incumbent),
        "certificate_scope": scope,
        "X_hard_train": X_hard,
        "feature_logits": soft.feature_logits,
        "leaf_logits": soft.leaf_logits,
        "accelerator": soft.accelerator,
        "device": soft.device,
        "mip_solver": solver_choice.name,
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
