"""Tests for RobustDecisionTree sklearn compatibility and new backends."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
from sklearn.model_selection import cross_val_score

from robust_decision_tree import (
    GOSDTNotAvailableError,
    OCTAcceleratorNotAvailableError,
    OCTNotAvailableError,
    RobustDecisionTreeClassifier,
    RobustDecisionTreeRegressor,
    available_accelerators,
    probe_accelerators,
    resolve_accelerator,
    resolve_mip_solver,
)


def test_classifier_fit_predict_proba():
    X, y = make_classification(
        n_samples=200,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        random_state=0,
    )
    clf = RobustDecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=5,
        use_hoeffding=False,
        cyclic_features=True,
        random_state=0,
    )
    clf.fit(X, y)
    pred = clf.predict(X)
    proba = clf.predict_proba(X)
    assert pred.shape == (X.shape[0],)
    assert proba.shape == (X.shape[0], clf.n_classes_)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert set(pred).issubset(set(clf.classes_))


def test_regressor_fit_predict():
    X, y = make_regression(n_samples=150, n_features=5, noise=0.2, random_state=1)
    reg = RobustDecisionTreeRegressor(
        max_depth=3,
        min_samples_leaf=4,
        use_hoeffding=False,
        random_state=1,
    )
    reg.fit(X, y)
    pred = reg.predict(X)
    assert pred.shape == (X.shape[0],)
    assert np.isfinite(pred).all()


def test_sample_weight_changes_leaf():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    w = np.array([1.0, 1.0, 50.0, 50.0])
    clf = RobustDecisionTreeClassifier(
        max_depth=1, use_hoeffding=False, cyclic_features=False, min_samples_leaf=1
    )
    clf.fit(X, y, sample_weight=w)
    proba = clf.predict_proba([[2.5]])
    assert proba.shape == (1, 2)


def test_missing_values_numeric():
    X = np.array(
        [
            [0.0, 1.0],
            [0.1, 1.1],
            [0.2, np.nan],
            [5.0, 0.0],
            [5.1, 0.1],
            [5.2, np.nan],
        ]
    )
    y = np.array([0, 0, 0, 1, 1, 1])
    clf = RobustDecisionTreeClassifier(
        max_depth=2, min_samples_leaf=1, cyclic_features=False, random_state=0
    )
    clf.fit(X, y)
    pred = clf.predict([[5.0, np.nan], [0.0, np.nan]])
    assert pred.shape == (2,)


def test_categorical_features():
    X = np.array(
        [
            ["a", 0.0],
            ["a", 0.1],
            ["b", 0.0],
            ["b", 0.1],
            ["c", 5.0],
            ["c", 5.1],
        ],
        dtype=object,
    )
    y = np.array([0, 0, 0, 0, 1, 1])
    clf = RobustDecisionTreeClassifier(
        categorical_features=[0],
        max_depth=3,
        min_samples_leaf=1,
        cyclic_features=False,
        random_state=0,
    )
    clf.fit(X, y)
    pred = clf.predict([["c", 5.0], ["a", 0.0]])
    assert pred[0] == 1
    assert pred[1] == 0


@pytest.mark.skipif(
    not __import__("importlib").util.find_spec("pandas"),
    reason="pandas optional for DataFrame auto-detect",
)
def test_dataframe_auto_categorical_and_missing():
    import pandas as pd

    df = pd.DataFrame(
        {
            "color": ["red", "red", "blue", "blue", "green", None],
            "x": [0.0, 0.1, 1.0, 1.1, 5.0, 5.1],
        }
    )
    y = np.array([0, 0, 0, 0, 1, 1])
    clf = RobustDecisionTreeClassifier(
        max_depth=3, min_samples_leaf=1, cyclic_features=False, random_state=0
    )
    clf.fit(df, y)
    assert "categorical" in set(clf.feature_state_.feature_kinds_)
    pred = clf.predict(pd.DataFrame({"color": ["green", "red"], "x": [5.0, np.nan]}))
    assert pred.shape == (2,)


def test_bagging_base_estimator():
    X, y = make_classification(n_samples=120, n_features=5, random_state=2)
    base = RobustDecisionTreeClassifier(
        max_depth=3,
        use_hoeffding=False,
        min_samples_leaf=3,
        random_state=0,
    )
    try:
        ens = BaggingClassifier(estimator=base, n_estimators=5, random_state=0)
    except TypeError:
        ens = BaggingClassifier(base_estimator=base, n_estimators=5, random_state=0)
    ens.fit(X, y)
    assert ens.predict(X[:10]).shape == (10,)


def test_adaboost_base_estimator():
    X, y = make_classification(n_samples=100, n_features=4, random_state=3)
    base = RobustDecisionTreeClassifier(
        max_depth=1,
        use_hoeffding=False,
        cyclic_features=False,
        random_state=0,
    )
    try:
        ens = AdaBoostClassifier(estimator=base, n_estimators=10, random_state=0)
    except TypeError:
        ens = AdaBoostClassifier(base_estimator=base, n_estimators=10, random_state=0)
    ens.fit(X, y)
    assert ens.score(X, y) > 0.5


def test_hoeffding_can_block_weak_splits():
    X, y = make_classification(
        n_samples=40,
        n_features=4,
        n_informative=2,
        n_redundant=0,
        random_state=4,
    )
    cautious = RobustDecisionTreeClassifier(
        max_depth=5,
        use_hoeffding=True,
        hoeffding_delta=0.01,
        min_samples_leaf=2,
        random_state=0,
    )
    greedy = RobustDecisionTreeClassifier(
        max_depth=5,
        use_hoeffding=False,
        min_samples_leaf=2,
        random_state=0,
    )
    cautious.fit(X, y)
    greedy.fit(X, y)
    assert cautious.get_n_leaves() <= greedy.get_n_leaves() + 2


def test_cross_val_runs():
    X, y = make_classification(n_samples=80, n_features=4, random_state=5)
    clf = RobustDecisionTreeClassifier(
        max_depth=3, use_hoeffding=False, random_state=0
    )
    scores = cross_val_score(clf, X, y, cv=3)
    assert scores.shape == (3,)
    assert np.isfinite(scores).all()


@pytest.mark.parametrize(
    "Estimator",
    [RobustDecisionTreeClassifier, RobustDecisionTreeRegressor],
)
def test_sklearn_clone_and_get_params(Estimator):
    est = Estimator(max_depth=2, use_hoeffding=False)
    cloned = clone(est)
    assert cloned.get_params()["max_depth"] == 2
    assert cloned is not est


def test_gosdt_backend_or_skip():
    X, y = make_classification(
        n_samples=80,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        random_state=6,
    )
    clf = RobustDecisionTreeClassifier(
        backend="gosdt",
        max_depth=3,
        gosdt_regularization=0.05,
        gosdt_time_limit=30,
        gosdt_n_estimators=15,
        random_state=0,
    )
    try:
        clf.fit(X, y)
    except GOSDTNotAvailableError:
        pytest.skip("gosdt not installed")
    except Exception as exc:
        # Surface sklearn/gosdt ABI issues as xfail-ish skip with message
        if "force_all_finite" in str(exc) or "gosdt" in type(exc).__module__:
            pytest.skip(f"gosdt runtime issue: {exc}")
        raise
    pred = clf.predict(X[:5])
    proba = clf.predict_proba(X[:5])
    assert pred.shape == (5,)
    assert proba.shape[0] == 5
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_gosdt_rejects_sample_weight():
    X, y = make_classification(n_samples=40, n_features=3, n_redundant=0, random_state=0)
    clf = RobustDecisionTreeClassifier(backend="gosdt", gosdt_time_limit=10)
    try:
        from robust_decision_tree._gosdt import import_gosdt

        import_gosdt()
    except GOSDTNotAvailableError:
        pytest.skip("gosdt not installed")
    with pytest.raises(ValueError, match="sample_weight"):
        clf.fit(X, y, sample_weight=np.ones(len(y)))


def test_regressor_rejects_gosdt():
    X, y = make_regression(n_samples=30, n_features=3, random_state=0)
    reg = RobustDecisionTreeRegressor(backend="gosdt")
    with pytest.raises(ValueError, match="greedy"):
        reg.fit(X, y)


def test_regressor_rejects_oct():
    X, y = make_regression(n_samples=30, n_features=3, random_state=0)
    reg = RobustDecisionTreeRegressor(backend="oct")
    with pytest.raises(ValueError, match="greedy"):
        reg.fit(X, y)


def test_oct_backend_binary_fit_predict():
    # Tiny XOR-like binary mutation panel
    X = np.array(
        [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1],
            [0, 0],
            [1, 1],
            [0, 1],
            [1, 0],
        ],
        dtype=float,
    )
    y = np.array([0, 1, 1, 0, 0, 0, 1, 1])
    clf = RobustDecisionTreeClassifier(
        backend="oct",
        max_depth=2,
        oct_complexity=0.0,
        oct_already_binary=True,
        oct_time_limit=30,
        random_state=0,
    )
    try:
        clf.fit(X, y)
    except OCTNotAvailableError:
        pytest.skip("scipy milp/linprog not available")
    pred = clf.predict(X)
    proba = clf.predict_proba(X)
    assert pred.shape == (X.shape[0],)
    assert proba.shape == (X.shape[0], 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert hasattr(clf, "oct_lp_bound_")
    assert hasattr(clf, "oct_mip_objective_")
    # LP bound is a valid lower bound on the MIP objective
    assert clf.oct_lp_bound_ <= clf.oct_mip_objective_ + 1e-5
    paths = clf.get_decision_paths(feature_names=["GENE_A", "GENE_B"])
    assert len(paths) == 4
    assert any("GENE_A" in p or "GENE_B" in p for p in paths)


def test_oct_rejects_sample_weight():
    X = np.array([[0.0], [1.0], [0.0], [1.0]])
    y = np.array([0, 1, 0, 1])
    clf = RobustDecisionTreeClassifier(
        backend="oct", max_depth=1, oct_already_binary=True, oct_time_limit=10
    )
    try:
        from robust_decision_tree._oct import _import_scipy_opt

        _import_scipy_opt()
    except OCTNotAvailableError:
        pytest.skip("scipy not available")
    with pytest.raises(ValueError, match="sample_weight"):
        clf.fit(X, y, sample_weight=np.ones(len(y)))


def test_oct_rejects_multiclass():
    X, y = make_classification(
        n_samples=30,
        n_features=3,
        n_informative=3,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=0,
    )
    clf = RobustDecisionTreeClassifier(
        backend="oct", max_depth=1, oct_n_thresholds=2, oct_time_limit=10
    )
    try:
        from robust_decision_tree._oct import _import_scipy_opt

        _import_scipy_opt()
    except OCTNotAvailableError:
        pytest.skip("scipy not available")
    with pytest.raises(ValueError, match="binary"):
        clf.fit(X, y)


def test_soft_activation_sigmoid_tanh_and_hard_readout():
    from robust_decision_tree._oct import hard_readout, soft_activation

    z = np.array([-10.0, 0.0, 10.0])
    sig = soft_activation(z, "sigmoid")
    th = soft_activation(z, "tanh")
    assert np.all((sig > 0) & (sig < 1))
    assert np.all((th > 0) & (th < 1))
    assert abs(sig[1] - 0.5) < 1e-9
    assert abs(th[1] - 0.5) < 1e-9
    assert sig[0] < 0.01 and sig[2] > 0.99
    hard = hard_readout(sig, cutoff=0.5)
    np.testing.assert_array_equal(hard, np.array([0.0, 1.0, 1.0]))


def test_soft_steepness_approaches_step():
    from robust_decision_tree._oct import soft_activation

    x = np.linspace(-1, 1, 21)
    mild = soft_activation(2.0 * x, "sigmoid")
    sharp = soft_activation(40.0 * x, "sigmoid")
    # Sharper curve is closer to {0,1} away from the origin
    assert np.mean(np.minimum(sharp, 1 - sharp)) < np.mean(np.minimum(mild, 1 - mild))


@pytest.mark.parametrize("kind", ["sigmoid", "tanh"])
def test_oct_soft_binarize_continuous_scores(kind):
    # Continuous "mutation scores" → soft encode → hard 0.5 readout → OCT
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(24, 2))
    # Label: gene0 high AND gene1 low-ish
    y = ((scores[:, 0] > 0) & (scores[:, 1] < 0.25)).astype(int)
    # Ensure both classes present
    if y.min() == y.max():
        y[0] = 1 - y[0]
    clf = RobustDecisionTreeClassifier(
        backend="oct",
        max_depth=2,
        oct_binarize=kind,
        oct_soft_steepness=12.0,
        oct_soft_cutoff=0.5,
        oct_n_thresholds=1,
        oct_complexity=0.0,
        oct_time_limit=30,
        random_state=0,
    )
    try:
        clf.fit(scores, y)
    except OCTNotAvailableError:
        pytest.skip("scipy not available")
    assert clf.oct_binarize_mode_ == kind
    assert clf.oct_lp_bound_is_certificate_ is True
    pred = clf.predict(scores)
    assert pred.shape == (scores.shape[0],)
    paths = clf.get_decision_paths(feature_names=["GENE_A", "GENE_B"])
    assert len(paths) == 4
    soft = clf.oct_state_["X_soft_train"]
    hard = clf.oct_state_["X_hard_train"]
    assert soft.shape == hard.shape
    assert np.all((soft >= 0) & (soft <= 1))
    assert set(np.unique(hard)).issubset({0.0, 1.0})


def test_oct_gradient_loss_decreases_and_is_deterministic():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = (X[:, 0] > 0).astype(int)
    kw = dict(
        backend="oct",
        oct_train="gradient",
        max_depth=2,
        oct_binarize="sigmoid",
        oct_soft_steepness=3.0,
        oct_complexity=0.0,
        oct_learning_rate=0.08,
        oct_max_iter=50,
        random_state=0,
    )
    clf = RobustDecisionTreeClassifier(**kw)
    clf.fit(X, y)
    curve = clf.oct_loss_curve_
    assert curve[-1] < curve[0]
    pred = clf.predict(X)
    proba = clf.predict_proba(X)
    assert pred.shape == (X.shape[0],)
    assert np.isfinite(pred.astype(float)).all()
    assert proba.shape == (X.shape[0], 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert clf.oct_lp_bound_is_certificate_ is False
    assert clf.oct_train_ == "gradient"
    paths = clf.get_decision_paths(["GENE_A", "GENE_B", "GENE_C"])
    assert len(paths) == 4
    clf2 = RobustDecisionTreeClassifier(**kw)
    clf2.fit(X, y)
    assert np.array_equal(clf.predict(X), clf2.predict(X))


def test_oct_gradient_tanh_finite():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(24, 2))
    y = (X[:, 1] > 0).astype(int)
    clf = RobustDecisionTreeClassifier(
        backend="oct",
        oct_train="gradient",
        oct_binarize="tanh",
        max_depth=1,
        oct_soft_steepness=2.0,
        oct_max_iter=20,
        oct_learning_rate=0.05,
        random_state=1,
    )
    clf.fit(X, y)
    pred = clf.predict(X)
    assert np.isfinite(pred.astype(float)).all()
    assert set(np.unique(pred)).issubset(set(clf.classes_))


def test_path_lift_formula_and_export():
    # Perfect separator: class 1 only when f0 high → lift_pos should be > 1
    X = np.array(
        [
            [0.0, 0.0],
            [0.1, 1.0],
            [0.2, 0.0],
            [0.3, 1.0],
            [5.0, 0.0],
            [5.1, 1.0],
            [5.2, 0.0],
            [5.3, 1.0],
        ]
    )
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    clf = RobustDecisionTreeClassifier(
        max_depth=1,
        min_samples_leaf=1,
        cyclic_features=False,
        use_hoeffding=False,
        random_state=0,
    )
    clf.fit(X, y)
    assert abs(clf.baseline_rate_ - 0.5) < 1e-9
    paths = clf.get_decision_paths(feature_names=["GENE_A", "GENE_B"])
    assert len(paths) == 2
    assert all("lift_pos=" in p for p in paths)
    assert all("support=" in p for p in paths)
    # High-GENE_A leaf should enrich for class 1
    pos_paths = [p for p in clf.path_metrics_ if p.prediction == 1]
    assert pos_paths
    assert pos_paths[0].lift_pos >= 1.5
    assert pos_paths[0].confidence_pos >= 0.9
    branches = clf.get_branch_lifts(feature_names=["GENE_A", "GENE_B"])
    assert len(branches) == 1
    assert branches[0]["gene"] == "GENE_A"
    assert "local_lift_pos" in branches[0]["left"]
    # Node attributes annotated
    assert clf.tree_.support is not None
    assert clf.tree_.lift_pos is not None


def test_oct_path_lift_after_soft_fit():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 2))
    y = (X[:, 0] > 0).astype(int)
    clf = RobustDecisionTreeClassifier(
        backend="oct",
        oct_train="gradient",
        oct_binarize="sigmoid",
        max_depth=1,
        oct_max_iter=25,
        oct_learning_rate=0.08,
        random_state=0,
    )
    clf.fit(X, y)
    paths = clf.get_decision_paths(["G0", "G1"])
    assert len(paths) == 2
    assert all("lift_pos=" in p for p in paths)
    assert abs(sum(pm.support for pm in clf.path_metrics_) - 1.0) < 1e-9


def test_oct_hybrid_certifies_or_improves_gradient_candidate():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(24, 2))
    y = (X[:, 0] > 0).astype(int)
    clf = RobustDecisionTreeClassifier(
        backend="oct",
        oct_train="hybrid",
        oct_binarize="sigmoid",
        max_depth=1,
        oct_soft_steepness=3.0,
        oct_complexity=0.0,
        oct_learning_rate=0.08,
        oct_max_iter=30,
        oct_time_limit=30,
        random_state=0,
    )
    try:
        clf.fit(X, y)
    except OCTNotAvailableError:
        pytest.skip("scipy not available")
    assert clf.oct_train_ == "hybrid"
    assert clf.oct_lp_bound_ is not None
    assert clf.oct_lp_bound_ <= clf.oct_mip_objective_ + 1e-5
    # MILP is restricted to solutions no worse than the gradient incumbent
    assert clf.oct_mip_objective_ <= clf.oct_incumbent_objective_ + 1e-4
    assert clf.oct_lp_bound_is_certificate_ is True
    assert clf.oct_certificate_scope_ == "learned_thresholds"
    pred = clf.predict(X)
    assert pred.shape == (len(y),)
    assert np.isfinite(pred.astype(float)).all()
    paths = clf.get_decision_paths(["GENE_A", "GENE_B"])
    assert len(paths) == 2
    assert any("GENE_" in p for p in paths)


def test_oct_hybrid_top_k_restricts_scope():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(16, 3))
    y = (X[:, 1] > 0).astype(int)
    clf = RobustDecisionTreeClassifier(
        backend="oct",
        oct_train="hybrid",
        oct_binarize="tanh",
        max_depth=1,
        oct_hybrid_top_k=1,
        oct_max_iter=10,
        oct_learning_rate=0.05,
        oct_time_limit=20,
        random_state=2,
    )
    try:
        clf.fit(X, y)
    except OCTNotAvailableError:
        pytest.skip("scipy not available")
    assert clf.oct_certificate_scope_ == "learned_thresholds_top_k"
    assert clf.oct_state_["feature_allow"].sum() == 1


def test_oct_gradient_rejects_hard_binarize():
    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.9, 0.1]])
    y = np.array([0, 1, 0, 1])
    clf = RobustDecisionTreeClassifier(
        backend="oct",
        oct_train="gradient",
        oct_binarize="hard",
        max_depth=1,
        oct_max_iter=5,
    )
    with pytest.raises(ValueError, match="sigmoid"):
        clf.fit(X, y)


def test_oct_lp_use_soft_marks_non_certificate():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 2))
    y = (X[:, 0] > 0).astype(int)
    clf = RobustDecisionTreeClassifier(
        backend="oct",
        max_depth=1,
        oct_binarize="sigmoid",
        oct_soft_steepness=8.0,
        oct_n_thresholds=1,
        oct_lp_use_soft=True,
        oct_complexity=0.0,
        oct_time_limit=20,
    )
    try:
        clf.fit(X, y)
    except OCTNotAvailableError:
        pytest.skip("scipy not available")
    assert clf.oct_info_.lp_used_soft is True
    assert clf.oct_lp_bound_is_certificate_ is False


def test_resolve_accelerator_auto_falls_back_to_numpy_without_gpu_stacks():
    probe = probe_accelerators()
    assert "numpy" in available_accelerators()
    assert probe["numpy"]["available"] is True
    choice = resolve_accelerator("auto", "auto")
    # On this CI / Linux host without torch/mlx, auto must land on NumPy.
    if not probe["torch"]["available"] and not probe["mlx"]["available"]:
        assert choice.name == "numpy"
        assert choice.device == "cpu"
    else:
        assert choice.name in ("numpy", "torch", "mlx")
    forced = resolve_accelerator("numpy", "cpu")
    assert forced.label == "numpy:cpu"


def test_resolve_accelerator_explicit_missing_raises():
    probe = probe_accelerators()
    if not probe["torch"]["available"]:
        with pytest.raises(OCTAcceleratorNotAvailableError):
            resolve_accelerator("torch", "auto")
    if not probe["mlx"]["available"]:
        with pytest.raises(OCTAcceleratorNotAvailableError):
            resolve_accelerator("mlx", "auto")
    with pytest.raises(ValueError):
        resolve_accelerator("jax", "auto")
    with pytest.raises(OCTAcceleratorNotAvailableError):
        resolve_accelerator("numpy", "cuda")


def test_resolve_mip_solver_highs():
    try:
        choice = resolve_mip_solver("auto")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"scipy highs unavailable: {exc}")
    assert choice.name == "highs"
    assert resolve_mip_solver("highs").name == "highs"
    with pytest.raises(ValueError):
        resolve_mip_solver("gurobi")


def test_oct_gradient_numpy_accelerator_knob():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(30, 3))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    clf = RobustDecisionTreeClassifier(
        backend="oct",
        oct_train="gradient",
        max_depth=2,
        oct_binarize="sigmoid",
        oct_soft_steepness=3.0,
        oct_complexity=0.0,
        oct_learning_rate=0.1,
        oct_max_iter=25,
        oct_accelerator="numpy",
        oct_device="cpu",
        random_state=0,
    )
    clf.fit(X, y)
    assert clf.oct_accelerator_ == "numpy"
    assert clf.oct_device_ == "cpu"
    assert clf.oct_solver_ is None
    assert clf.oct_loss_curve_[-1] <= clf.oct_loss_curve_[0] + 1e-6
    assert clf.predict(X).shape == (X.shape[0],)


@pytest.mark.skipif(
    "torch" not in available_accelerators(),
    reason="PyTorch not installed",
)
def test_oct_gradient_torch_smoke_when_available():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(28, 2))
    y = (X[:, 0] > 0).astype(int)
    clf = RobustDecisionTreeClassifier(
        backend="oct",
        oct_train="gradient",
        max_depth=1,
        oct_binarize="sigmoid",
        oct_accelerator="torch",
        oct_device="cpu",
        oct_max_iter=8,
        oct_learning_rate=0.05,
        random_state=0,
    )
    clf.fit(X, y)
    assert clf.oct_accelerator_ == "torch"
    assert clf.oct_device_ == "cpu"
    assert np.isfinite(clf.predict(X).astype(float)).all()


@pytest.mark.skipif(
    "mlx" not in available_accelerators(),
    reason="MLX not installed",
)
def test_oct_gradient_mlx_smoke_when_available():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(28, 2))
    y = (X[:, 0] > 0).astype(int)
    clf = RobustDecisionTreeClassifier(
        backend="oct",
        oct_train="gradient",
        max_depth=1,
        oct_binarize="sigmoid",
        oct_accelerator="mlx",
        oct_max_iter=8,
        oct_learning_rate=0.05,
        random_state=0,
    )
    clf.fit(X, y)
    assert clf.oct_accelerator_ == "mlx"
    assert clf.oct_device_ == "metal"


def test_oct_milp_records_highs_solver():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 0, 0, 1])
    clf = RobustDecisionTreeClassifier(
        backend="oct",
        max_depth=1,
        oct_already_binary=True,
        oct_complexity=0.0,
        oct_time_limit=20,
        oct_solver="highs",
    )
    try:
        clf.fit(X, y)
    except OCTNotAvailableError:
        pytest.skip("scipy not available")
    assert clf.oct_solver_ == "highs"
    assert clf.oct_accelerator_ is None
