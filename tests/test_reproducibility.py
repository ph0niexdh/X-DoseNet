"""Same seed, same output (SYNTHETIC data)."""
import numpy as np

from xdosenet.evaluation.nested_cv import CVData, run_nested_cv
from xdosenet.models.registry import core_specs

CFG = {"seed": 3, "preprocessing": {}, "evaluation": {"outer_splits": 3, "outer_repeats": 1, "inner_splits": 3, "threshold": 0.5,
                                                       "tune_threshold": False},
       "models": {"elastic_net": {"alpha": [0.5], "lambda_ratio": [0.5, 0.2], "tol": 1e-6, "max_iter": 5000},
                  "lasso": {"lambda_ratio": [0.5]}, "final_lr_C": [1.0], "anova_k": [5],
                  "random_forest": {"n_estimators": 20, "min_samples_leaf": [1]}}}


def _d(X, y):
    f = [f"p{i}" for i in range(X.shape[1])]
    return CVData(X, y, [f"s{i}" for i in range(len(y))], f, f, {"p0": 0.5}, {}, {}, "gene")


def test_same_seed_same_results(synthetic, tmp_path):
    X, y = synthetic
    specs = [core_specs()[m] for m in ("XDOSENET", "RF")]
    a = run_nested_cv(_d(X, y), specs, CFG, tmp_path / "a", 3, 1)
    b = run_nested_cv(_d(X, y), specs, CFG, tmp_path / "b", 3, 2)
    for m in ("XDOSENET", "RF"):
        for ra, rb in zip(a[m], b[m]):
            assert ra["test"] == rb["test"] and ra["selected"] == rb["selected"]
            np.testing.assert_allclose(ra["p"], rb["p"])


def test_resume_reuses_finished_folds(synthetic, tmp_path):
    X, y = synthetic
    spec = [core_specs()["XDOSENET"]]
    run_nested_cv(_d(X, y), spec, CFG, tmp_path, 3, 1)
    files = sorted(tmp_path.rglob("*.joblib"))
    stamp = [f.stat().st_mtime_ns for f in files]
    run_nested_cv(_d(X, y), spec, CFG, tmp_path, 3, 1)
    assert [f.stat().st_mtime_ns for f in files] == stamp


def test_changed_weights_do_not_reuse_cache(synthetic, tmp_path):
    X, y = synthetic
    d1, d2 = _d(X, y), _d(X, y)
    d2.weight_of = {"p1": 0.5}
    spec = [core_specs()["XDOSENET"]]
    run_nested_cv(d1, spec, CFG, tmp_path, 3, 1)
    run_nested_cv(d2, spec, CFG, tmp_path, 3, 1)
    assert len({p.parent for p in tmp_path.rglob("*.joblib")}) == 2
