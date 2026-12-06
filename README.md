# Robust Decision Tree

Sklearn-compatible **stabilized single decision tree** implementing the PDF’s
alternatives to fragile greedy CART:

- **MinimaxSplit** — minimize the *maximum* child impurity/variance
- **Cyclic coordinate schedules** — balanced feature usage during growth
- **Hoeffding cautious splitting** — optional (`use_hoeffding=True`)
- **GOSDT backend** — optional global optimal sparse trees (`backend="gosdt"`)
- **Categorical features & missing values** — subset splits + learned missing direction
- Cheap optional `adversarial_epsilon` margin (default `0`); full GROOT deferred

## Install

From this package directory (`docs/robust-decision-tree/`):

```bash
# core (greedy backend) — editable, notebook-friendly
pip install -e .

# with GOSDT optional dependency
pip install -e ".[gosdt]"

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
| `dev` | `pytest`, `build`, `twine`, `pandas` |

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

# Optional GOSDT (requires robust-decision-tree[gosdt])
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
| `RobustDecisionTreeClassifier` | `greedy`, `gosdt` | `fit`, `predict`, `predict_proba` |
| `RobustDecisionTreeRegressor` | `greedy` only | `fit`, `predict` |

Both greedy estimators accept `sample_weight` (Bagging / AdaBoost). GOSDT does
**not** support `sample_weight`.

## Tests / example

```bash
pip install -e ".[dev,gosdt]"
pytest -q
python examples/basic_usage.py
```

## Design

See [`../design-robust-decision-tree.md`](../design-robust-decision-tree.md).
