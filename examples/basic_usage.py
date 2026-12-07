"""Runnable example: greedy fit/predict, categoricals/missings, GOSDT/OCT, ensembles."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer, make_regression
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score

from robust_decision_tree import (
    GOSDTNotAvailableError,
    OCTNotAvailableError,
    RobustDecisionTreeClassifier,
    RobustDecisionTreeRegressor,
)


def main() -> None:
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0, stratify=y
    )

    clf = RobustDecisionTreeClassifier(
        criterion="minimax_gini",
        max_depth=5,
        min_samples_leaf=5,
        cyclic_features=True,
        min_child_fraction=0.05,
        random_state=0,
    )
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    print("Greedy accuracy:", round(accuracy_score(y_test, pred), 4))
    print("Depth / leaves:", clf.get_depth(), clf.get_n_leaves())

    # Missing values
    X_miss = X_test.copy()
    X_miss[0, 0] = np.nan
    print("Predict with NaN row0:", clf.predict(X_miss[:1]))

    # Categorical toy
    Xcat = np.array([["a", 0.0], ["a", 0.2], ["b", 0.0], ["b", 0.2], ["c", 1.0], ["c", 1.2]], dtype=object)
    ycat = np.array([0, 0, 0, 0, 1, 1])
    cat_clf = RobustDecisionTreeClassifier(
        categorical_features=[0], max_depth=2, min_samples_leaf=1, cyclic_features=False
    )
    cat_clf.fit(Xcat, ycat)
    print("Categorical predict:", cat_clf.predict([["c", 1.0], ["a", np.nan]]))

    # GOSDT optional
    try:
        gclf = RobustDecisionTreeClassifier(
            backend="gosdt",
            max_depth=3,
            gosdt_regularization=0.05,
            gosdt_time_limit=30,
            gosdt_n_estimators=20,
            random_state=0,
        )
        gclf.fit(X_train[:150], y_train[:150])
        print(
            "GOSDT accuracy (subset):",
            round(gclf.score(X_test, y_test), 4),
        )
    except GOSDTNotAvailableError as exc:
        print("GOSDT skipped:", exc)
    except Exception as exc:  # pragma: no cover
        print("GOSDT runtime issue:", exc)

    # OCT optional: LP bound then MILP tree (small subset for speed)
    try:
        oclf = RobustDecisionTreeClassifier(
            backend="oct",
            max_depth=2,
            oct_complexity=0.01,
            oct_n_thresholds=2,
            oct_time_limit=30,
            random_state=0,
        )
        oclf.fit(X_train[:60], y_train[:60])
        print(
            "OCT accuracy (subset):",
            round(oclf.score(X_test, y_test), 4),
            "LP",
            round(oclf.oct_lp_bound_, 4),
            "MIP",
            round(oclf.oct_mip_objective_, 4),
        )
        print("OCT paths:", oclf.get_decision_paths()[:2])
    except OCTNotAvailableError as exc:
        print("OCT skipped:", exc)
    except Exception as exc:  # pragma: no cover
        print("OCT runtime issue:", exc)

    bag = BaggingClassifier(
        estimator=RobustDecisionTreeClassifier(max_depth=4, min_samples_leaf=5),
        n_estimators=15,
        random_state=0,
    )
    bag.fit(X_train, y_train)
    print("Bagging accuracy:", round(bag.score(X_test, y_test), 4))

    ada = AdaBoostClassifier(
        estimator=RobustDecisionTreeClassifier(
            max_depth=1, cyclic_features=False, random_state=0
        ),
        n_estimators=30,
        random_state=0,
    )
    ada.fit(X_train, y_train)
    print("AdaBoost accuracy:", round(ada.score(X_test, y_test), 4))

    Xr, yr = make_regression(n_samples=300, n_features=8, noise=8.0, random_state=0)
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.3, random_state=0)
    reg = RobustDecisionTreeRegressor(
        max_depth=4, min_samples_leaf=5, use_hoeffding=False, random_state=0
    )
    reg.fit(Xr_tr, yr_tr)
    print("Regressor R^2:", round(r2_score(yr_te, reg.predict(Xr_te)), 4))


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    main()
