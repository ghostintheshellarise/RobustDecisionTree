# Robust Decision Tree

Sklearn-compatible **stabilized single decision tree** implementing the PDF’s
alternatives to fragile greedy CART:

- **MinimaxSplit** — minimize the *maximum* child impurity/variance
- **Cyclic coordinate schedules** — balanced feature usage during growth
- **Hoeffding cautious splitting** — optional (`use_hoeffding=True`)
- **OCT LP→MILP backend** — **recommended for cancer gene mutation-path analysis** (`backend="oct"`): LP bound, MILP tree, soft encode, lift, path export
- **GOSDT backend** — kept for **other** global sparse classification (`backend="gosdt"`); not the mutation-path product path
- **Categorical features & missing values** — subset splits + learned missing direction
- Cheap optional `adversarial_epsilon` margin (default `0`); full GROOT deferred

### Which backend?

| Use case | Backend |
| --- | --- |
| Cancer gene mutation paths, LP certificate, soft→hard genes, lift review | **`oct`** (preferred) |
| General global sparse trees elsewhere (DP / GOSDT package) | `gosdt` |
| Fast stabilized CART-like growth / ensembles | `greedy` (default) |

Both `oct` and `gosdt` stay in the API; mutation-path workflows should call `backend="oct"`.

## Install

From this package directory:

```bash
# core (greedy backend) — editable, notebook-friendly
pip install -e .

# with GOSDT optional dependency
pip install -e ".[gosdt]"

# with OCT LP→MILP (SciPy HiGHS; often already present via sklearn)
pip install -e ".[oct]"

# optional soft-training accelerators (gradient / hybrid soft phase)
pip install -e ".[torch]"   # CUDA / MPS / CPU via PyTorch
pip install -e ".[mlx]"     # Apple Silicon Metal via MLX
pip install -e ".[accel]"   # both torch + mlx extras

# from a built wheel
python -m build
pip install dist/robust_decision_tree-*.whl
```

After install, this import works in any kernel that uses the same Python
environment (terminal, VS Code/Cursor, Jupyter):

```python
from robust_decision_tree import RobustDecisionTreeClassifier
```

Extras:

| Extra | Adds |
| --- | --- |
| `gosdt` | `gosdt>=1.0`, `pandas` |
| `oct` | `scipy>=1.9` (LP/MILP via HiGHS) |
| `torch` | `torch>=2` for CUDA / MPS / CPU soft training |
| `mlx` | `mlx` on Apple Silicon (Metal) for soft training |
| `accel` | `torch` + `mlx` |
| `dev` | `pytest`, `build`, `twine`, `pandas` |

### OCT solvers vs accelerators

| Stage | Default | Optional |
| --- | --- | --- |
| LP / MILP (`oct_train='milp'` or hybrid MILP phase) | SciPy **HiGHS** (CPU) via `oct_solver='auto'/'highs'` | Commercial MIP plugs deferred |
| Soft gradient (`oct_train='gradient'` or hybrid soft phase) | **NumPy** Adam | **PyTorch** (`oct_accelerator='torch'`) or **MLX** (`'mlx'`) |

Auto-select for soft training (`oct_accelerator='auto'`): MLX → Torch+CUDA → Torch+MPS → NumPy.
Override with `oct_accelerator` / `oct_device`. After fit: `oct_accelerator_`, `oct_device_`, `oct_solver_`.

### Project URLs

| Key | URL |
| --- | --- |
| Homepage / Source | https://github.com/ghostintheshellarise/RobustDecisionTree |
| Documentation | https://github.com/ghostintheshellarise/RobustDecisionTree#readme |
| Issues | https://github.com/ghostintheshellarise/RobustDecisionTree/issues |

Clone:

```bash
git clone https://github.com/ghostintheshellarise/RobustDecisionTree.git
cd RobustDecisionTree
pip install -e .
```

Local Project design notes (not in the GitHub package root):
[`../design-robust-decision-tree.md`](../design-robust-decision-tree.md).

### Jupyter notebook usage

Use the **same environment** as the notebook kernel (select that kernel in Jupyter).

```python
# Cell 1 — install once (adjust the path to this package directory)
%pip install -e "/cursor/stores/self/docs/robust-decision-tree"
# optional GOSDT:
# %pip install -e "/cursor/stores/self/docs/robust-decision-tree[gosdt]"
```

```python
# Cell 2 — import + tiny fit
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import BaggingClassifier
from robust_decision_tree import RobustDecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
clf = RobustDecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0)
clf.fit(X, y)
print(clf.predict(X[:3]), clf.predict_proba(X[:3]).shape)

bag = BaggingClassifier(
    estimator=RobustDecisionTreeClassifier(max_depth=2, random_state=0),
    n_estimators=5,
    random_state=0,
)
bag.fit(X, y)
print("bag score", round(bag.score(X, y), 4))
```

If `%pip` is unavailable, run `pip install -e .` in a terminal with that env
activated, then restart the notebook kernel.

### Publish to PyPI (maintainers)

```bash
pip install -e ".[dev]"
python -m build
twine check dist/*
twine upload dist/*          # or: twine upload --repository testpypi dist/*
```

Set `TWINE_USERNAME=__token__` and `TWINE_PASSWORD` to a PyPI API token.

**Blocker note:** `gosdt==1.0.4` still calls sklearn’s removed `force_all_finite=`.
This package applies a compatibility shim at import time so GOSDT works on
sklearn ≥ 1.6. If a future `gosdt` release fixes that, the shim stays harmless.

## Quick start

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import BaggingClassifier
from robust_decision_tree import RobustDecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
clf = RobustDecisionTreeClassifier(max_depth=5, min_samples_leaf=5)
clf.fit(X, y)

# Mutation paths (recommended): OCT LP→MILP (requires [oct]/scipy)
# Soft sigmoid encode continuous scores; MIP/paths use hard 0.5 readout + lift
oct_clf = RobustDecisionTreeClassifier(
    backend="oct",
    max_depth=2,
    oct_binarize="sigmoid",
    oct_soft_steepness=10.0,
    oct_soft_cutoff=0.5,
    oct_n_thresholds=1,
    oct_complexity=0.01,
    oct_time_limit=30,
)
oct_clf.fit(X[:80], y[:80])
print("OCT LP bound", oct_clf.oct_lp_bound_, "MIP", oct_clf.oct_mip_objective_)
print(oct_clf.get_decision_paths()[:2])

# Elsewhere: optional GOSDT global sparse trees (requires [gosdt])
gosdt_clf = RobustDecisionTreeClassifier(
    backend="gosdt", max_depth=4, gosdt_regularization=0.05, gosdt_time_limit=60
)
gosdt_clf.fit(X, y)

bag = BaggingClassifier(
    estimator=RobustDecisionTreeClassifier(max_depth=4),
    n_estimators=10,
    random_state=0,
)
bag.fit(X, y)
```

Categoricals / missings:

```python
import numpy as np
clf = RobustDecisionTreeClassifier(categorical_features=[0], max_depth=3)
clf.fit([["a", 1.0], ["b", np.nan], ["a", 0.5]], [0, 1, 0])
```

## Public API

| Class | Backends | Methods |
| --- | --- | --- |
| `RobustDecisionTreeClassifier` | `greedy`, `gosdt`, `oct` | `fit`, `predict`, `predict_proba`; `get_decision_paths` / `get_branch_lifts` on greedy/`oct` |
| `RobustDecisionTreeRegressor` | `greedy` only | `fit`, `predict` |

**Product guidance:** use **`backend="oct"`** for mutation-path analysis; keep
**`backend="gosdt"`** for other global sparse classification. Both extras remain.

Both greedy estimators accept `sample_weight` (Bagging / AdaBoost). GOSDT and
OCT do **not** support `sample_weight`. OCT is binary classification only in
v0.3; after fit it exposes `oct_lp_bound_`, `oct_mip_objective_`, `oct_gap_`,
and soft-binarize flags (`oct_binarize`, `oct_soft_steepness`, `oct_soft_cutoff`).
`oct_train="milp"` (default) is the certifying LP→MILP path (HiGHS).
`oct_train="gradient"` differentiates the soft encoding and tree with Adam
on NumPy / Torch / MLX (`oct_accelerator`, `oct_device`);
`predict` still hard-thresholds at 0.5 and does not carry an LP certificate.
`oct_train="hybrid"` uses that gradient candidate as a restricted region
(learned 0.5 cuts, optional `oct_hybrid_top_k`) and then runs LP→MILP to
certify or improve it (`oct_lp_bound_`). Soft phase may use Metal/CUDA;
**MILP stays on CPU HiGHS**.
Path review uses **lift** (support / confidence vs baseline) on complete trees;
soft pruning is deferred — see `get_decision_paths` / `get_branch_lifts`.

## Tests / example

```bash
pip install -e ".[dev,gosdt,oct]"
pytest -q
python examples/basic_usage.py
```

## Design

- Stabilized single-tree mechanisms: MinimaxSplit, cyclic features, Hoeffding, OCT, GOSDT.
- **Mutation paths → OCT** (`backend="oct"`): LP dual bound, MILP tree, soft encode, lift
  (SciPy HiGHS). See Project note `lp-mip-global-objective.md`.
- **Elsewhere → GOSDT** (`backend="gosdt"`) when you want the DP sparse-tree package path.

## License

This project is licensed under the **MIT Non-Commercial License (MITNC)**.
See [LICENSE](LICENSE).

You may use, copy, modify, merge, publish, distribute, and sublicense the
software for **non-commercial** purposes, provided you keep the copyright
notice and this license notice in all copies or substantial portions.

**Commercial use is forbidden.** Selling the software, incorporating it into
a paid product or service, or otherwise exploiting it for commercial advantage
requires a separate written license from the copyright holder.

MITNC here means this repository's custom MIT-style non-commercial license.
The SPDX License List has no MITNC identifier for MIT Non-Commercial terms.
