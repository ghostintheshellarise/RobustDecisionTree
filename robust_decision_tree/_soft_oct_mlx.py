"""Apple MLX (Metal) autodiff soft OCT."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def fit_soft_oct_mlx(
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
) -> Any:
    import mlx.core as mx
    import mlx.optimizers as optim

    from ._soft_oct import SoftOCTFit, _materialize_tree

    if binarize not in ("sigmoid", "tanh"):
        raise ValueError(
            "oct_train='gradient' requires oct_binarize 'sigmoid' or 'tanh' "
            f"(got {binarize!r})"
        )
    if n_classes != 2:
        raise ValueError("gradient OCT supports binary classification only")
    if learning_rate <= 0:
        raise ValueError("oct_learning_rate must be > 0")
    if max_iter < 1:
        raise ValueError("oct_max_iter must be >= 1")

    X_raw = np.asarray(X, dtype=np.float64)
    y_np = np.asarray(y, dtype=np.float64)
    if set(np.unique(y_np).tolist()) - {0.0, 1.0}:
        raise ValueError("gradient OCT expects labels encoded as 0/1")
    n, p = X_raw.shape
    mu = np.nanmean(X_raw, axis=0)
    sigma = np.nanstd(X_raw, axis=0)
    sigma = np.where(sigma < 1e-8, 1.0, sigma)
    Xn = (X_raw - mu) / sigma
    Xn = np.where(np.isfinite(Xn), Xn, 0.0)

    rng = np.random.RandomState(0 if random_state is None else int(random_state))
    n_branch = (1 << int(max_depth)) - 1
    n_leaf = 1 << int(max_depth)
    gamma = float(soft_steepness if split_steepness is None else split_steepness)
    if gamma <= 0:
        raise ValueError("oct_split_steepness must be > 0")

    X_t = mx.array(Xn.astype(np.float32))
    y_t = mx.array(y_np.astype(np.float32))
    params: Dict[str, mx.array] = {
        "centers": mx.zeros((p,), dtype=mx.float32),
        "feature_logits": mx.array(
            rng.normal(scale=0.01, size=(n_branch, p)).astype(np.float32)
        ),
        "leaf_logits": mx.zeros((n_leaf,), dtype=mx.float32),
    }
    if learn_steepness:
        params["steepness"] = mx.full((p,), float(soft_steepness), dtype=mx.float32)
    beta_fixed = mx.full((p,), float(soft_steepness), dtype=mx.float32)

    def squash(z: mx.array, kind: str) -> mx.array:
        if kind == "sigmoid":
            return mx.sigmoid(z)
        return 0.5 * (mx.tanh(z) + 1.0)

    def path_probs(p_right: mx.array) -> mx.array:
        p_left = 1.0 - p_right
        reach = [None] * n_branch
        pi_cols = [None] * n_leaf
        reach[0] = mx.ones((n,), dtype=mx.float32)
        for t in range(n_branch):
            node = t + 1
            left = 2 * node
            right = 2 * node + 1
            mass_l = reach[t] * p_left[:, t]
            mass_r = reach[t] * p_right[:, t]
            if left <= n_branch:
                reach[left - 1] = mass_l
            else:
                pi_cols[left - n_branch - 1] = mass_l
            if right <= n_branch:
                reach[right - 1] = mass_r
            else:
                pi_cols[right - n_branch - 1] = mass_r
        return mx.stack(pi_cols, axis=1)

    def loss_fn(prm: Dict[str, mx.array]) -> mx.array:
        beta = prm["steepness"] if learn_steepness else beta_fixed
        if learn_steepness:
            beta = mx.clip(beta, 1e-3, 80.0)
        z = beta * (X_t - prm["centers"])
        h = squash(z, binarize)
        alpha = mx.softmax(prm["feature_logits"], axis=1)
        score = h @ alpha.T - 0.5
        gate = squash(gamma * score, binarize)
        pi = path_probs(gate)
        leaf_p = mx.sigmoid(prm["leaf_logits"])
        pred = (pi * leaf_p).sum(axis=1)
        pred_c = mx.clip(pred, 1e-7, 1.0 - 1e-7)
        bce = -(
            y_t * mx.log(pred_c) + (1.0 - y_t) * mx.log(1.0 - pred_c)
        ).mean()
        alpha_c = mx.clip(alpha, 1e-8, 1.0)
        entropy = -(alpha_c * mx.log(alpha_c)).sum(axis=1).mean()
        return bce + float(complexity) * entropy

    loss_and_grad = mx.value_and_grad(loss_fn)
    optimizer = optim.Adam(learning_rate=learning_rate)
    curve = np.empty(max_iter, dtype=float)

    for step in range(max_iter):
        loss, grads = loss_and_grad(params)
        # Manual grad clip by global L2
        sq = 0.0
        for g in grads.values():
            sq += float(mx.sum(g * g).item())
        scale = 1.0
        if sq > 25.0:
            scale = 5.0 / (sq**0.5)
        if scale != 1.0:
            grads = {k: g * scale for k, g in grads.items()}
        optimizer.update(params, grads)
        mx.eval(params)
        curve[step] = float(loss.item())

    centers_np = np.array(params["centers"], dtype=float)
    feat_np = np.array(params["feature_logits"], dtype=float)
    leaf_np = np.array(params["leaf_logits"], dtype=float)
    if learn_steepness:
        beta_np = np.clip(np.array(params["steepness"], dtype=float), 1e-3, 80.0)
    else:
        beta_np = np.full(p, float(soft_steepness), dtype=float)
    centers_orig = centers_np * sigma + mu
    tree = _materialize_tree(
        centers_orig=centers_orig,
        feature_logits=feat_np,
        leaf_logits=leaf_np,
        n_classes=n_classes,
    )
    return SoftOCTFit(
        tree=tree,
        loss=float(curve[-1]),
        loss_curve=curve,
        centers=centers_orig,
        steepness=beta_np,
        feature_logits=feat_np,
        leaf_logits=leaf_np,
        binarize=binarize,
        standardized=True,
    )
