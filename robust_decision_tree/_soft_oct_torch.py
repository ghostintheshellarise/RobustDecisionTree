"""PyTorch autodiff soft OCT (CUDA / MPS / CPU)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


def fit_soft_oct_torch(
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
    device: str = "cpu",
) -> Any:
    import torch
    from torch import nn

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

    torch_device = torch.device(device)
    rng = np.random.RandomState(0 if random_state is None else int(random_state))
    n_branch = (1 << int(max_depth)) - 1
    n_leaf = 1 << int(max_depth)
    gamma = float(soft_steepness if split_steepness is None else split_steepness)
    if gamma <= 0:
        raise ValueError("oct_split_steepness must be > 0")

    X_t = torch.as_tensor(Xn, dtype=torch.float32, device=torch_device)
    y_t = torch.as_tensor(y_np, dtype=torch.float32, device=torch_device)
    centers = nn.Parameter(torch.zeros(p, dtype=torch.float32, device=torch_device))
    feature_logits = nn.Parameter(
        torch.as_tensor(
            rng.normal(scale=0.01, size=(n_branch, p)),
            dtype=torch.float32,
            device=torch_device,
        )
    )
    leaf_logits = nn.Parameter(
        torch.zeros(n_leaf, dtype=torch.float32, device=torch_device)
    )
    if learn_steepness:
        beta = nn.Parameter(
            torch.full(
                (p,), float(soft_steepness), dtype=torch.float32, device=torch_device
            )
        )
        params = [centers, feature_logits, leaf_logits, beta]
    else:
        beta = torch.full(
            (p,), float(soft_steepness), dtype=torch.float32, device=torch_device
        )
        params = [centers, feature_logits, leaf_logits]

    opt = torch.optim.Adam(params, lr=learning_rate)
    curve = np.empty(max_iter, dtype=float)

    def squash(z: torch.Tensor, kind: str) -> torch.Tensor:
        if kind == "sigmoid":
            return torch.sigmoid(z)
        # tanh → (0, 1)
        return 0.5 * (torch.tanh(z) + 1.0)

    def path_probs(p_right: torch.Tensor) -> torch.Tensor:
        p_left = 1.0 - p_right
        reach = [None] * n_branch
        pi = [None] * n_leaf
        reach[0] = torch.ones(n, dtype=torch.float32, device=torch_device)
        for t in range(n_branch):
            node = t + 1
            left = 2 * node
            right = 2 * node + 1
            mass_l = reach[t] * p_left[:, t]
            mass_r = reach[t] * p_right[:, t]
            if left <= n_branch:
                reach[left - 1] = mass_l
            else:
                pi[left - n_branch - 1] = mass_l
            if right <= n_branch:
                reach[right - 1] = mass_r
            else:
                pi[right - n_branch - 1] = mass_r
        return torch.stack(pi, dim=1)

    for step in range(max_iter):
        opt.zero_grad(set_to_none=True)
        beta_use = torch.clamp(beta, 1e-3, 80.0) if learn_steepness else beta
        z = beta_use * (X_t - centers)
        h = squash(z, binarize)
        alpha = torch.softmax(feature_logits, dim=1)
        score = h @ alpha.T - 0.5
        gate = squash(gamma * score, binarize)
        pi = path_probs(gate)
        leaf_p = torch.sigmoid(leaf_logits)
        pred = (pi * leaf_p).sum(dim=1)
        pred_c = pred.clamp(1e-7, 1.0 - 1e-7)
        bce = -(
            y_t * torch.log(pred_c) + (1.0 - y_t) * torch.log(1.0 - pred_c)
        ).mean()
        alpha_c = alpha.clamp(1e-8, 1.0)
        entropy = -(alpha_c * torch.log(alpha_c)).sum(dim=1).mean()
        loss = bce + float(complexity) * entropy
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        curve[step] = float(loss.detach().cpu().item())

    centers_np = centers.detach().cpu().numpy().astype(float)
    feat_np = feature_logits.detach().cpu().numpy().astype(float)
    leaf_np = leaf_logits.detach().cpu().numpy().astype(float)
    if learn_steepness:
        beta_np = torch.clamp(beta, 1e-3, 80.0).detach().cpu().numpy().astype(float)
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
