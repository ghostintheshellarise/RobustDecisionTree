# Benchmarks

## `rdt_vs_rf_bakeoff.py`

Fair bake-off of `RobustDecisionTreeClassifier` backends against
`sklearn.ensemble.RandomForestClassifier` on classic sklearn sets and
planted mutation-path conjunction panels.

```bash
pip install -e ".[oct,gosdt,torch,dev]"
python3 benchmarks/rdt_vs_rf_bakeoff.py --out /tmp/rdt-vs-rf-bakeoff.json
python3 benchmarks/rdt_vs_rf_bakeoff.py --quick   # smoke
```

Project write-up (outside this package tree): `docs/rdt-vs-rf-bakeoff.md`
in the Robust Decision Tree Project store, with raw metrics in
`internal/rdt-vs-rf-bakeoff.json`.
