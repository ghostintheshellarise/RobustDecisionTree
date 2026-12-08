"""End-to-end differentiable soft OCT (gradient descent).

Trains a depth-limited tree whose
- feature encoding is a sigmoid or tanh of ``steepness * (x - center)``,
- branch gates are the same squash of a softmax-weighted soft score,
- leaves are Bernoulli probabilities,

by minimizing binary cross-entropy plus a feature-selection entropy penalty.
All of those maps are continuously differentiable, so centers, feature logits,
and leaf logits are updated by gradient descent (Adam).

After training, a **hard 0.5 readout** materializes an ordinary ``_Node`` tree:
each split keeps the dominant gene and its learned center (the 0.5 point of
that gene's soft encode). ``predict`` / ``get_decision_paths`` walk that discrete
tree. This is not a certifying LP/MILP solve — see ``oct_train``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class SoftOCTFit:
    tree: Any
    loss: float
    loss_curve: np.ndarray
    centers: np.ndarray
    steepness: np.ndarray
    feature_logits: np.ndarray
    leaf_logits: np.ndarray
    binarize: str
    standardized: bool
    accelerator: str = "numpy"
    device: str = "cpu"


def _squash(z: np.ndarray, kind: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``h(z)`` in (0, 1) and ``dh/dz``."""
    if kind == "sigmoid":
        zc = np.clip(z, -60.0, 60.0)
        h = 1.0 / (1.0 + np.exp(-zc))
        dh = h * (1.0 - h)
        return h, dh
    if kind == "tanh":
        t = np.tanh(np.clip(z, -60.0, 60.0))
        h = 0.5 * (t + 1.0)
        dh = 0.5 * (1.0 - t * t)
        return h, dh
    raise ValueError("binarize kind must be 'sigmoid' or 'tanh'")


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(np.clip(z, -60.0, 60.0))
    return e / e.sum(axis=1, keepdims=True)


def _path_probs(
    p_right: np.ndarray, n_branch: int, n_leaf: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reach probabilities. ``p_right`` is (n, n_branch)."""
    n = p_right.shape[0]
    p_left = 1.0 - p_right
    reach = np.zeros((n, n_branch), dtype=float)
    reach[:, 0] = 1.0
    pi = np.zeros((n, n_leaf), dtype=float)
    for t in range(n_branch):
        node = t + 1
        left = 2 * node
        right = 2 * node + 1
        mass_l = reach[:, t] * p_left[:, t]
        mass_r = reach[:, t] * p_right[:, t]
        if left <= n_branch:
            reach[:, left - 1] = mass_l
        else:
            pi[:, left - n_branch - 1] = mass_l
        if right <= n_branch:
            reach[:, right - 1] = mass_r
        else:
            pi[:, right - n_branch - 1] = mass_r
    return pi, reach, p_left


def soft_oct_loss_and_grad(
    X: np.ndarray,
    y: np.ndarray,
    *,
    centers: np.ndarray,
    feature_logits: np.ndarray,
    leaf_logits: np.ndarray,
    steepness: np.ndarray,
    binarize: str,
    split_steepness: float,
    complexity: float,
) -> Tuple[float, Dict[str, np.ndarray]]:
    """BCE + entropy penalty and gradients w.r.t. trainable arrays.

    ``X`` is (n, p), ``y`` in {0, 1}. ``steepness`` is (p,) and is treated as
    constant here (its knob is ``oct_soft_steepness`` unless the caller also
    differentiates it — see ``grad_log_steepness``).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    n_branch = feature_logits.shape[0]
    n_leaf = leaf_logits.shape[0]
    beta = np.asarray(steepness, dtype=float)

    z = beta * (X - centers)
    h, dh_dz = _squash(z, binarize)
    alpha = _softmax(feature_logits)
    # score > 0 ⇔ weighted soft features exceed 0.5 (the hard readout point)
    score = h @ alpha.T - 0.5
    gate, dgate = _squash(split_steepness * score, binarize)
    pi, reach, p_left = _path_probs(gate, n_branch, n_leaf)
    leaf_p, dleaf = _squash(leaf_logits, "sigmoid")
    pred = pi @ leaf_p
    pred_c = np.clip(pred, 1e-7, 1.0 - 1e-7)
    bce = -np.mean(y * np.log(pred_c) + (1.0 - y) * np.log(1.0 - pred_c))

    alpha_c = np.clip(alpha, 1e-8, 1.0)
    entropy = -np.mean(np.sum(alpha_c * np.log(alpha_c), axis=1))
    loss = float(bce + complexity * entropy)

    g_pred = (-y / pred_c + (1.0 - y) / (1.0 - pred_c)) / n
    g_pi = g_pred[:, None] * leaf_p[None, :]
    g_leaf_p = pi.T @ g_pred
    g_leaf_logits = g_leaf_p * dleaf

    g_reach = np.zeros_like(reach)
    g_gate = np.zeros_like(gate)
    for t in reversed(range(n_branch)):
        node = t + 1
        left = 2 * node
        right = 2 * node + 1

        def _g_mass(child: int) -> np.ndarray:
            if child <= n_branch:
                return g_reach[:, child - 1]
            return g_pi[:, child - n_branch - 1]

        g_mass_l = _g_mass(left)
        g_mass_r = _g_mass(right)
        g_reach[:, t] += g_mass_l * p_left[:, t] + g_mass_r * gate[:, t]
        # p_left = 1 - gate
        g_gate[:, t] += g_mass_r * reach[:, t] - g_mass_l * reach[:, t]

    g_score = g_gate * dgate * split_steepness
    g_alpha = g_score.T @ h
    g_h = g_score @ alpha
    if complexity != 0.0:
        # d(mean entropy)/d alpha = (-log alpha - 1) / n_branch
        g_alpha = g_alpha + (complexity / n_branch) * (-np.log(alpha_c) - 1.0)
    # softmax jacobian
    dot = np.sum(g_alpha * alpha, axis=1, keepdims=True)
    g_feature_logits = alpha * (g_alpha - dot)

    g_z = g_h * dh_dz
    g_centers = -np.sum(g_z * beta, axis=0)
    g_steepness = np.sum(g_z * (X - centers), axis=0)

    grads = {
        "centers": g_centers,
        "feature_logits": g_feature_logits,
        "leaf_logits": g_leaf_logits,
        "steepness": g_steepness,
    }
    return loss, grads


def _materialize_tree(
    *,
    centers_orig: np.ndarray,
    feature_logits: np.ndarray,
    leaf_logits: np.ndarray,
    n_classes: int,
) -> Any:
    """Hard 0.5 tree: dominant gene, threshold = learned center, leaf at logit 0."""
    from .tree import _Node

    alpha = _softmax(feature_logits)
    n_branch = feature_logits.shape[0]
    leaf_p, _ = _squash(leaf_logits, "sigmoid")

    def make_leaf(ell: int, depth: int) -> Any:
        pred = int(leaf_p[ell] >= 0.5)
        value = np.array([1.0 - leaf_p[ell], leaf_p[ell]], dtype=float)
        if value.size != n_classes:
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

    def build(node_1based: int, depth: int) -> Any:
        if node_1based > n_branch:
            return make_leaf(node_1based - n_branch - 1, depth)
        t = node_1based - 1
        feat = int(np.argmax(alpha[t]))
        thr = float(centers_orig[feat])
        # Walker: left iff x <= thr. Soft 0.5 of σ(β(x-c)) is x = c, and the
        # gate fires to the right when the soft feature exceeds 0.5 (x > c).
        left = build(2 * node_1based, depth + 1)
        right = build(2 * node_1based + 1, depth + 1)
        return _Node(
            is_leaf=False,
            prediction=0,
            value=np.zeros(n_classes, dtype=float),
            n_samples=0,
            impurity=0.0,
            feature=feat,
            threshold=thr,
            categories_left=None,
            missing_go_left=True,
            left=left,
            right=right,
            depth=depth,
        )

    return build(1, 0)


def fit_soft_oct(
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
    n_classes: int = 2,
    accelerator: str = "auto",
    device: str = "auto",
) -> SoftOCTFit:
    """Gradient-train a soft tree and return the hardened ``_Node`` tree.

    ``accelerator`` / ``device`` select NumPy, PyTorch, or MLX (see
    ``_oct_accel.resolve_accelerator``). MILP certification is separate.
    """
    from ._oct_accel import resolve_accelerator

    if binarize not in ("sigmoid", "tanh"):
        raise ValueError(
            "oct_train='gradient' requires oct_binarize 'sigmoid' or 'tanh' "
            f"(got {binarize!r}); hard indicators are not differentiable"
        )
    if max_depth < 1:
        raise ValueError("max_depth must be >= 1")
    if learning_rate <= 0:
        raise ValueError("oct_learning_rate must be > 0")
    if max_iter < 1:
        raise ValueError("oct_max_iter must be >= 1")
    if n_classes != 2:
        raise ValueError("gradient OCT supports binary classification only")

    choice = resolve_accelerator(accelerator, device)
    if choice.name == "torch":
        from ._soft_oct_torch import fit_soft_oct_torch

        soft = fit_soft_oct_torch(
            X,
            y,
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
            device=choice.device,
        )
        soft.accelerator = choice.name
        soft.device = choice.device
        return soft
    if choice.name == "mlx":
        from ._soft_oct_mlx import fit_soft_oct_mlx

        soft = fit_soft_oct_mlx(
            X,
            y,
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
        )
        soft.accelerator = choice.name
        soft.device = choice.device
        return soft

    soft = _fit_soft_oct_numpy(
        X,
        y,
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
    )
    soft.accelerator = "numpy"
    soft.device = "cpu"
    return soft


def _fit_soft_oct_numpy(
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
    n_classes: int = 2,
) -> SoftOCTFit:
    """NumPy Adam soft OCT (portable default / fallback)."""
    X_raw = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if set(np.unique(y).tolist()) - {0.0, 1.0}:
        raise ValueError("gradient OCT expects labels encoded as 0/1")
    n, p = X_raw.shape
    # Standardize so steepness is in SD units; export centers in original units.
    mu = np.nanmean(X_raw, axis=0)
    sigma = np.nanstd(X_raw, axis=0)
    sigma = np.where(sigma < 1e-8, 1.0, sigma)
    Xn = (X_raw - mu) / sigma
    Xn = np.where(np.isfinite(Xn), Xn, 0.0)

    rng = np.random.RandomState(0 if random_state is None else int(random_state))
    n_branch = (1 << int(max_depth)) - 1
    n_leaf = 1 << int(max_depth)
    centers = np.zeros(p, dtype=float)
    feature_logits = rng.normal(scale=0.01, size=(n_branch, p))
    leaf_logits = np.zeros(n_leaf, dtype=float)
    beta = np.full(p, float(soft_steepness), dtype=float)
    gamma = float(soft_steepness if split_steepness is None else split_steepness)
    if gamma <= 0:
        raise ValueError("oct_split_steepness must be > 0")

    def pack_grads(grads: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        out = {
            "centers": grads["centers"],
            "feature_logits": grads["feature_logits"],
            "leaf_logits": grads["leaf_logits"],
        }
        if learn_steepness:
            out["steepness"] = grads["steepness"]
        return out

    moments: Dict[str, np.ndarray] = {}
    velocities: Dict[str, np.ndarray] = {}
    curve = np.empty(max_iter, dtype=float)
    b1, b2, eps = 0.9, 0.999, 1e-8

    for step in range(1, max_iter + 1):
        loss, grads = soft_oct_loss_and_grad(
            Xn,
            y,
            centers=centers,
            feature_logits=feature_logits,
            leaf_logits=leaf_logits,
            steepness=beta,
            binarize=binarize,
            split_steepness=gamma,
            complexity=complexity,
        )
        curve[step - 1] = loss
        named = {
            "centers": centers,
            "feature_logits": feature_logits,
            "leaf_logits": leaf_logits,
        }
        if learn_steepness:
            named["steepness"] = beta
        gmap = pack_grads(grads)
        # Global clip
        sq = sum(float(np.sum(g * g)) for g in gmap.values())
        scale = 1.0
        if sq > 25.0:
            scale = 5.0 / np.sqrt(sq)
        for key, param in named.items():
            g = gmap[key] * scale
            if key not in moments:
                moments[key] = np.zeros_like(param)
                velocities[key] = np.zeros_like(param)
            moments[key] = b1 * moments[key] + (1.0 - b1) * g
            velocities[key] = b2 * velocities[key] + (1.0 - b2) * (g * g)
            mhat = moments[key] / (1.0 - b1**step)
            vhat = velocities[key] / (1.0 - b2**step)
            param -= learning_rate * mhat / (np.sqrt(vhat) + eps)
        if learn_steepness:
            np.clip(beta, 1e-3, 80.0, out=beta)

    centers_orig = centers * sigma + mu
    tree = _materialize_tree(
        centers_orig=centers_orig,
        feature_logits=feature_logits,
        leaf_logits=leaf_logits,
        n_classes=n_classes,
    )
    return SoftOCTFit(
        tree=tree,
        loss=float(curve[-1]),
        loss_curve=curve,
        centers=centers_orig,
        steepness=np.array(beta, copy=True),
        feature_logits=np.array(feature_logits, copy=True),
        leaf_logits=np.array(leaf_logits, copy=True),
        binarize=binarize,
        standardized=True,
        accelerator="numpy",
        device="cpu",
    )
