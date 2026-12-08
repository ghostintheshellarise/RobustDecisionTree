#!/usr/bin/env python3
"""Fair bake-off: RobustDecisionTreeClassifier vs RandomForestClassifier.

Produces JSON metrics to stdout (or --out PATH). Designed for mutation-path
style planted conjunctions plus classic sklearn tabular sets.

Usage:
  python3 benchmarks/rdt_vs_rf_bakeoff.py --out /tmp/rdt-vs-rf.json
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine, make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from robust_decision_tree import (
    GOSDTNotAvailableError,
    OCTNotAvailableError,
    RobustDecisionTreeClassifier,
    probe_accelerators,
)

GENES_8 = ["TP53", "KRAS", "EGFR", "PIK3CA", "BRAF", "PTEN", "APC", "MYC"]
GENES_16 = GENES_8 + [
    "NRAS",
    "ALK",
    "MET",
    "RET",
    "ROS1",
    "ERBB2",
    "CDKN2A",
    "RB1",
]
PLANTED = ("TP53", "KRAS")


@dataclass
class RunResult:
    dataset: str
    model: str
    seed: int
    n_train: int
    n_test: int
    n_features: int
    n_classes: int
    status: str
    fit_seconds: Optional[float] = None
    accuracy: Optional[float] = None
    roc_auc: Optional[float] = None
    average_precision: Optional[float] = None
    depth: Optional[int] = None
    n_leaves: Optional[int] = None
    best_pos_lift: Optional[float] = None
    best_pos_support: Optional[float] = None
    best_pos_path: Optional[str] = None
    planted_recovery: Optional[bool] = None
    planted_in_top_importances: Optional[bool] = None
    rf_shallow_tree_recovery: Optional[bool] = None
    notes: str = ""
    extras: Dict[str, Any] = field(default_factory=dict)


def make_planted_panel(
    n: int,
    p: int,
    *,
    noise: float = 0.08,
    seed: int = 0,
    base_rate_target: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Binary mutation panel with planted TP53∧KRAS ⇒ class 1 (label noise)."""
    rng = np.random.default_rng(seed)
    genes = (GENES_16 if p > 8 else GENES_8)[:p]
    # Marginal mutation rates; planted pair kept moderate so conjunction is sparse.
    rates = np.clip(rng.uniform(0.15, 0.45, size=p), 0.05, 0.7)
    X = (rng.random((n, p)) < rates).astype(float)
    i_tp53 = genes.index(PLANTED[0])
    i_kras = genes.index(PLANTED[1])
    y = ((X[:, i_tp53] > 0.5) & (X[:, i_kras] > 0.5)).astype(int)
    # Optional down-sample of false positives of the conjunction via flips is
    # already covered by label noise; keep phenotype rate near target by
    # flipping some negatives if base rate is too high (rare).
    flip = rng.random(n) < noise
    y = np.where(flip, 1 - y, y)
    # Light rate nudge (not used as a hard constraint).
    _ = base_rate_target
    return X, y, genes


def load_dataset(
    name: str, seed: int
) -> Tuple[np.ndarray, np.ndarray, Optional[List[str]], Dict[str, Any]]:
    meta: Dict[str, Any] = {"binary": True}
    if name == "breast_cancer":
        data = load_breast_cancer()
        return data.data, data.target, list(data.feature_names), meta
    if name == "wine":
        data = load_wine()
        meta["binary"] = False
        return data.data, data.target, list(data.feature_names), meta
    if name == "make_classification":
        X, y = make_classification(
            n_samples=800,
            n_features=20,
            n_informative=8,
            n_redundant=4,
            n_repeated=0,
            n_classes=2,
            class_sep=1.0,
            flip_y=0.03,
            random_state=seed,
        )
        return X, y, [f"f{i}" for i in range(X.shape[1])], meta
    if name.startswith("planted_"):
        # planted_n80_p8 / planted_n200_p8 / planted_n200_p16 / planted_n400_p8
        parts = name.split("_")
        n = int(parts[1][1:])
        p = int(parts[2][1:])
        X, y, genes = make_planted_panel(n, p, seed=seed)
        meta["planted_genes"] = list(PLANTED)
        meta["planted_rule"] = "TP53==1 AND KRAS==1 => class 1"
        meta["noise"] = 0.08
        return X, y, genes, meta
    if name == "make_classification_large":
        X, y = make_classification(
            n_samples=2000,
            n_features=40,
            n_informative=12,
            n_redundant=8,
            n_classes=2,
            class_sep=0.9,
            flip_y=0.04,
            random_state=seed,
        )
        return X, y, [f"f{i}" for i in range(X.shape[1])], meta
    raise ValueError(f"unknown dataset {name}")


def _proba_positive(model: Any, X: np.ndarray, n_classes: int) -> Optional[np.ndarray]:
    if not hasattr(model, "predict_proba"):
        return None
    proba = model.predict_proba(X)
    if n_classes == 2 and proba.shape[1] == 2:
        return proba[:, 1]
    return None


def score_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray],
    n_classes: int,
) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": None,
        "average_precision": None,
    }
    if n_classes == 2 and y_score is not None:
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            out["roc_auc"] = None
        try:
            out["average_precision"] = float(average_precision_score(y_true, y_score))
        except ValueError:
            out["average_precision"] = None
    elif n_classes > 2 and hasattr(y_true, "size"):
        # Multiclass OVR AUC when we have predict_proba from RF / greedy.
        pass
    return out


def planted_path_recovered(
    model: RobustDecisionTreeClassifier,
    feature_names: Sequence[str],
    planted: Sequence[str],
    *,
    min_support: float = 0.05,
) -> Tuple[bool, Optional[str], Optional[float], Optional[float]]:
    try:
        paths = model.get_decision_paths(feature_names=list(feature_names))
        metrics = getattr(model, "path_metrics_", None)
    except Exception:
        return False, None, None, None
    best_path = None
    best_lift = None
    best_support = None
    recovered = False
    if metrics is not None:
        candidates = [
            m
            for m in metrics
            if m.prediction == 1 and m.support >= min_support
        ]
        if not candidates:
            candidates = [m for m in metrics if m.prediction == 1]
        if candidates:
            best = max(candidates, key=lambda m: (m.lift_pos, m.support))
            text = best.format(feature_names)
            names_in = {
                (
                    feature_names[s.feature]
                    if 0 <= s.feature < len(feature_names)
                    else f"f{s.feature}"
                )
                for s in best.steps
            }
            recovered = all(g in names_in for g in planted)
            return recovered, text, float(best.lift_pos), float(best.support)
    # Fallback: string search on formatted paths
    for p in paths:
        if "class=1" not in p:
            continue
        if all(g in p for g in planted):
            recovered = True
            best_path = p
            break
        if best_path is None:
            best_path = p
    return recovered, best_path, best_lift, best_support


def rf_planted_signals(
    rf: RandomForestClassifier,
    feature_names: Sequence[str],
    planted: Sequence[str],
) -> Tuple[bool, bool]:
    """Whether RF ranks planted genes highly / embeds conjunction in a shallow tree."""
    name_to_idx = {n: i for i, n in enumerate(feature_names)}
    idxs = [name_to_idx[g] for g in planted if g in name_to_idx]
    if len(idxs) != len(planted):
        return False, False
    imp = np.asarray(rf.feature_importances_, dtype=float)
    order = np.argsort(-imp)
    top_k = set(order[: max(2, len(planted))].tolist())
    in_top = all(i in top_k for i in idxs)

    # Scan each tree for a root→leaf path of length ≤2 using both planted features
    # with a positive-majority leaf (phenotype enrichment, not any leaf).
    shallow_hit = False
    for est in rf.estimators_:
        tree = est.tree_
        stack = [(0, [])]  # node, feature list on path
        while stack:
            node, feats = stack.pop()
            if tree.feature[node] < 0:  # leaf
                if len(feats) <= 2 and all(i in feats for i in idxs):
                    values = tree.value[node][0]
                    if values.size >= 2 and values[1] >= values[0]:
                        shallow_hit = True
                        break
                continue
            f = int(tree.feature[node])
            new_feats = feats + [f]
            if len(new_feats) > 3:
                continue
            left = tree.children_left[node]
            right = tree.children_right[node]
            if left >= 0:
                stack.append((left, new_feats))
            if right >= 0:
                stack.append((right, new_feats))
        if shallow_hit:
            break
    return in_top, shallow_hit


def fit_with_timeout(
    fit_fn: Callable[[], Any], timeout_s: Optional[float]
) -> Tuple[Any, Optional[float], str]:
    t0 = time.perf_counter()
    if timeout_s is None or timeout_s <= 0:
        model = fit_fn()
        return model, time.perf_counter() - t0, "ok"
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(fit_fn)
        try:
            model = fut.result(timeout=timeout_s)
            return model, time.perf_counter() - t0, "ok"
        except FuturesTimeout:
            return None, time.perf_counter() - t0, "timeout"
        except Exception as exc:  # noqa: BLE001
            return None, time.perf_counter() - t0, f"error:{type(exc).__name__}:{exc}"


def model_specs(binary: bool, planted: bool) -> List[Dict[str, Any]]:
    """Return model constructors as dict specs (built per seed)."""
    specs: List[Dict[str, Any]] = [
        {
            "name": "rf_default",
            "family": "rf",
            "builder": lambda seed: RandomForestClassifier(
                n_estimators=100,
                max_depth=None,
                random_state=seed,
                n_jobs=1,
            ),
        },
        {
            "name": "rf_shallow",
            "family": "rf",
            "builder": lambda seed: RandomForestClassifier(
                n_estimators=25,
                max_depth=3,
                min_samples_leaf=5,
                random_state=seed,
                n_jobs=1,
            ),
        },
        {
            "name": "rdt_greedy_minimax",
            "family": "rdt",
            "builder": lambda seed: RobustDecisionTreeClassifier(
                backend="greedy",
                criterion="minimax_gini",
                max_depth=4 if not planted else 2,
                min_samples_leaf=5 if not planted else 1,
                cyclic_features=True,
                random_state=seed,
            ),
        },
        {
            "name": "rdt_greedy_gini",
            "family": "rdt",
            "builder": lambda seed: RobustDecisionTreeClassifier(
                backend="greedy",
                criterion="gini",
                max_depth=4 if not planted else 2,
                min_samples_leaf=5 if not planted else 1,
                cyclic_features=False,
                random_state=seed,
            ),
        },
        {
            "name": "rdt_gosdt",
            "family": "rdt",
            "timeout": 90.0,
            "builder": lambda seed: RobustDecisionTreeClassifier(
                backend="gosdt",
                max_depth=3 if not planted else 2,
                gosdt_regularization=0.05,
                gosdt_time_limit=60,
                gosdt_n_estimators=30,
                random_state=seed,
            ),
        },
    ]
    if binary:
        # Keep OCT shallow; shorter budgets on larger planted panels via timeout.
        oct_common = dict(
            backend="oct",
            max_depth=2,
            oct_complexity=0.01,
            oct_n_thresholds=1 if planted else 2,
            oct_time_limit=45.0,
            random_state=0,  # overwritten
        )
        specs.extend(
            [
                {
                    "name": "rdt_oct_milp",
                    "family": "rdt",
                    "timeout": 75.0,
                    "builder": lambda seed, _c=oct_common: RobustDecisionTreeClassifier(
                        **{**_c, "oct_train": "milp", "oct_binarize": "hard", "random_state": seed}
                    ),
                },
                {
                    "name": "rdt_oct_hybrid",
                    "family": "rdt",
                    "timeout": 120.0,
                    "builder": lambda seed, _c=oct_common: RobustDecisionTreeClassifier(
                        **{
                            **_c,
                            "oct_train": "hybrid",
                            "oct_binarize": "sigmoid",
                            "oct_soft_steepness": 10.0,
                            "oct_max_iter": 120,
                            "oct_accelerator": "numpy",
                            "random_state": seed,
                        }
                    ),
                },
                {
                    "name": "rdt_oct_gradient",
                    "family": "rdt",
                    "timeout": 90.0,
                    "builder": lambda seed, _c=oct_common: RobustDecisionTreeClassifier(
                        **{
                            **_c,
                            "oct_train": "gradient",
                            "oct_binarize": "sigmoid",
                            "oct_soft_steepness": 10.0,
                            "oct_complexity": 0.05,
                            "oct_max_iter": 150,
                            "oct_accelerator": "numpy",
                            "random_state": seed,
                        }
                    ),
                },
            ]
        )
    return specs


def run_one(
    dataset: str,
    seed: int,
    spec: Dict[str, Any],
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: Optional[List[str]],
    meta: Dict[str, Any],
) -> RunResult:
    n_classes = int(np.unique(y_train).size)
    names = feature_names or [f"f{i}" for i in range(X_train.shape[1])]
    result = RunResult(
        dataset=dataset,
        model=spec["name"],
        seed=seed,
        n_train=int(X_train.shape[0]),
        n_test=int(X_test.shape[0]),
        n_features=int(X_train.shape[1]),
        n_classes=n_classes,
        status="pending",
    )
    # Skip OCT on large continuous feature sets that are known-slow unless planted.
    if spec["name"].startswith("rdt_oct") and dataset in {
        "breast_cancer",
        "make_classification",
        "make_classification_large",
    }:
        # Still attempt with smaller train slice for speed / fairness note.
        max_n = 120 if dataset != "make_classification_large" else 80
        if X_train.shape[0] > max_n:
            X_fit, y_fit = X_train[:max_n], y_train[:max_n]
            result.notes = f"OCT trained on first {max_n} train rows (time budget)"
        else:
            X_fit, y_fit = X_train, y_train
    else:
        X_fit, y_fit = X_train, y_train

    model = spec["builder"](seed)

    def _fit():
        return model.fit(X_fit, y_fit)

    timeout = spec.get("timeout")
    # Larger planted panels get a bit more MILP time but still capped.
    if dataset.startswith("planted_n400") and spec["name"].startswith("rdt_oct"):
        timeout = max(timeout or 0, 90.0)

    fitted, elapsed, status = fit_with_timeout(_fit, timeout)
    result.fit_seconds = elapsed
    if status != "ok":
        result.status = status
        if "GOSDTNotAvailable" in status or isinstance(
            getattr(fitted, "__class__", None), type
        ):
            pass
        if status.startswith("error:"):
            if "GOSDTNotAvailableError" in status:
                result.status = "skipped"
                result.notes = "GOSDT not available"
            elif "OCTNotAvailableError" in status:
                result.status = "skipped"
                result.notes = "OCT/SciPy not available"
            else:
                result.notes = status
        return result

    assert fitted is not None
    try:
        y_pred = fitted.predict(X_test)
        y_score = _proba_positive(fitted, X_test, n_classes)
        scores = score_predictions(y_test, y_pred, y_score, n_classes)
        result.accuracy = scores["accuracy"]
        result.roc_auc = scores["roc_auc"]
        result.average_precision = scores["average_precision"]
        result.status = "ok"

        if hasattr(fitted, "get_depth"):
            try:
                result.depth = int(fitted.get_depth())
                result.n_leaves = int(fitted.get_n_leaves())
            except Exception:
                pass
        if hasattr(fitted, "oct_train_"):
            result.extras["oct_train"] = getattr(fitted, "oct_train_", None)
            result.extras["oct_accelerator"] = getattr(
                fitted, "oct_accelerator_", None
            )
            for key in ("oct_lp_bound_", "oct_mip_objective_", "oct_gap_"):
                val = getattr(fitted, key, None)
                if val is not None:
                    result.extras[key[:-1]] = float(val)

        planted = meta.get("planted_genes")
        if planted and isinstance(fitted, RobustDecisionTreeClassifier):
            rec, path, lift, support = planted_path_recovered(
                fitted, names, planted
            )
            result.planted_recovery = rec
            result.best_pos_path = path
            result.best_pos_lift = lift
            result.best_pos_support = support
        elif planted and isinstance(fitted, RandomForestClassifier):
            in_top, shallow = rf_planted_signals(fitted, names, planted)
            result.planted_in_top_importances = in_top
            result.rf_shallow_tree_recovery = shallow
            # RF does not expose a single reviewed path; mark recovery false
            # unless a shallow constituent tree embeds the conjunction.
            result.planted_recovery = bool(shallow)
        elif isinstance(fitted, RobustDecisionTreeClassifier) and fitted.backend_ != "gosdt":
            try:
                rec, path, lift, support = planted_path_recovered(
                    fitted, names, []
                )
                # Without planted genes, still record best positive path lift.
                metrics = getattr(fitted, "path_metrics_", None)
                if metrics:
                    pos = [m for m in metrics if m.prediction == 1] or list(metrics)
                    best = max(pos, key=lambda m: m.lift_pos if np.isfinite(m.lift_pos) else -1)
                    result.best_pos_lift = float(best.lift_pos)
                    result.best_pos_support = float(best.support)
                    result.best_pos_path = best.format(names)
            except Exception:
                pass
    except Exception as exc:  # noqa: BLE001
        result.status = f"predict_error:{type(exc).__name__}"
        result.notes = str(exc)[:300]
    return result


def run_bakeoff(
    datasets: Sequence[str],
    seeds: Sequence[int],
    test_size: float = 0.3,
) -> Dict[str, Any]:
    env = {
        "accelerators": probe_accelerators(),
        "sklearn_rf": "RandomForestClassifier",
        "rdt_version": getattr(
            __import__("robust_decision_tree"), "__version__", "unknown"
        ),
    }
    runs: List[Dict[str, Any]] = []
    for ds in datasets:
        for seed in seeds:
            X, y, names, meta = load_dataset(ds, seed)
            strat = y if len(np.unique(y)) > 1 else None
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=seed,
                stratify=strat,
            )
            planted = bool(meta.get("planted_genes"))
            specs = model_specs(binary=bool(meta.get("binary", True)), planted=planted)
            # Wine: skip OCT (already filtered by binary=False)
            for spec in specs:
                print(f"[run] {ds} seed={seed} model={spec['name']} ...", flush=True)
                try:
                    rr = run_one(
                        ds,
                        seed,
                        spec,
                        X_train,
                        X_test,
                        y_train,
                        y_test,
                        names,
                        meta,
                    )
                except GOSDTNotAvailableError as exc:
                    rr = RunResult(
                        dataset=ds,
                        model=spec["name"],
                        seed=seed,
                        n_train=int(X_train.shape[0]),
                        n_test=int(X_test.shape[0]),
                        n_features=int(X_train.shape[1]),
                        n_classes=int(np.unique(y_train).size),
                        status="skipped",
                        notes=str(exc),
                    )
                except OCTNotAvailableError as exc:
                    rr = RunResult(
                        dataset=ds,
                        model=spec["name"],
                        seed=seed,
                        n_train=int(X_train.shape[0]),
                        n_test=int(X_test.shape[0]),
                        n_features=int(X_train.shape[1]),
                        n_classes=int(np.unique(y_train).size),
                        status="skipped",
                        notes=str(exc),
                    )
                except Exception as exc:  # noqa: BLE001
                    rr = RunResult(
                        dataset=ds,
                        model=spec["name"],
                        seed=seed,
                        n_train=int(X_train.shape[0]),
                        n_test=int(X_test.shape[0]),
                        n_features=int(X_train.shape[1]),
                        n_classes=int(np.unique(y_train).size),
                        status="error",
                        notes=f"{type(exc).__name__}: {exc}",
                    )
                    traceback.print_exc()
                print(
                    f"  -> {rr.status} acc={rr.accuracy} t={rr.fit_seconds} "
                    f"planted={rr.planted_recovery}",
                    flush=True,
                )
                runs.append(asdict(rr))
    return {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "env": env,
        "seeds": list(seeds),
        "test_size": test_size,
        "datasets": list(datasets),
        "runs": runs,
    }


def summarize(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregate mean metrics per dataset/model over successful seeds."""
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in payload["runs"]:
        key = (r["dataset"], r["model"])
        buckets.setdefault(key, []).append(r)
    summary = []
    for (ds, model), rows in sorted(buckets.items()):
        ok = [r for r in rows if r["status"] == "ok"]
        entry: Dict[str, Any] = {
            "dataset": ds,
            "model": model,
            "n_ok": len(ok),
            "n_total": len(rows),
            "statuses": sorted({r["status"] for r in rows}),
        }
        if ok:
            for k in (
                "accuracy",
                "roc_auc",
                "average_precision",
                "fit_seconds",
                "best_pos_lift",
                "depth",
                "n_leaves",
            ):
                vals = [r[k] for r in ok if r.get(k) is not None]
                entry[k] = float(np.mean(vals)) if vals else None
            rec = [r["planted_recovery"] for r in ok if r.get("planted_recovery") is not None]
            if rec:
                entry["planted_recovery_rate"] = float(np.mean(rec))
            top = [
                r["planted_in_top_importances"]
                for r in ok
                if r.get("planted_in_top_importances") is not None
            ]
            if top:
                entry["planted_in_top_importances_rate"] = float(np.mean(top))
            shallow = [
                r["rf_shallow_tree_recovery"]
                for r in ok
                if r.get("rf_shallow_tree_recovery") is not None
            ]
            if shallow:
                entry["rf_shallow_tree_recovery_rate"] = float(np.mean(shallow))
        summary.append(entry)
    return {"by_dataset_model": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Write full JSON results to this path",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2",
        help="Comma-separated RNG seeds for splits / models",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fewer datasets / seeds for a smoke run",
    )
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    if args.quick:
        datasets = [
            "breast_cancer",
            "planted_n80_p8",
            "planted_n200_p8",
        ]
        seeds = seeds[:1]
    else:
        datasets = [
            "breast_cancer",
            "wine",
            "make_classification",
            "planted_n80_p8",
            "planted_n200_p8",
            "planted_n200_p16",
            "planted_n400_p8",
            "make_classification_large",
        ]
    payload = run_bakeoff(datasets, seeds)
    payload["summary"] = summarize(payload)
    text = json.dumps(payload, indent=2, sort_keys=False)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.write("\n")
        print(f"Wrote {args.out}", flush=True)
    else:
        print(text)


if __name__ == "__main__":
    main()
