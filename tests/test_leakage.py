"""Test-fold rows must not influence anything fitted (SYNTHETIC data)."""
import numpy as np
import pytest

from xdosenet.evaluation.nested_cv import CVData, tune_and_fit
from xdosenet.models.base import FoldPreprocessor
from xdosenet.models.registry import core_specs

MINI = {"evaluation": {"inner_splits": 3, "threshold": 0.5, "tune_threshold": False},
        "models": {"elastic_net": {"alpha": [0.5], "lambda_ratio": [0.5, 0.2], "tol": 1e-6, "max_iter": 5000},
                   "lasso": {"lambda_ratio": [0.5]}, "final_lr_C": [1.0], "anova_k": [5], "logistic_regression": {"C": [1.0]},
                   "rfe": {"n_features": [5], "step": 0.3}}}


def _data(X, y):
    f = [f"p{i}" for i in range(X.shape[1])]
    g = [f"G{i // 2}" for i in range(X.shape[1])]  # two probes per gene
    return CVData(X.copy(), y, [f"s{i}" for i in range(len(y))], f, g, {"G0": 0.5}, {}, {}, "gene")


@pytest.mark.parametrize("model", ["XDOSENET", "EN", "LR", "RFE"])
def test_test_rows_cannot_change_the_fitted_model(synthetic, model):
    X, y = synthetic
    train, test = np.arange(0, 24), np.arange(24, 30)
    d1 = _data(X, y)
    X2 = X.copy()
    X2[test] = np.random.default_rng(9).normal(50, 30, size=X2[test].shape)   # corrupt only held-out rows
    X2[test[0], 3] = np.nan
    y2 = y.copy()
    y2[test] = 1 - y2[test]
    d2 = _data(X2, y2)
    spec = core_specs()[model]
    pre1, m1, f1, i1 = tune_and_fit(d1, train, spec, MINI, 0)
    pre2, m2, f2, i2 = tune_and_fit(d2, train, spec, MINI, 0)
    assert i1["params"] == i2["params"]
    np.testing.assert_array_equal(pre1.mean_, pre2.mean_)
    np.testing.assert_array_equal(pre1.median_, pre2.median_)
    np.testing.assert_array_equal(f1.columns, f2.columns)
    Z = pre1.transform(X[train])[:, m1]
    np.testing.assert_allclose(f1.predict_proba(Z), f2.predict_proba(pre2.transform(X[train])[:, m2]))


def test_scaling_and_imputation_use_training_rows_only():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 4))
    X[1, 2] = np.nan
    pre = FoldPreprocessor([f"f{i}" for i in range(4)], None, unit="probe").fit(X[:6])
    np.testing.assert_allclose(pre.median_[2], np.nanmedian(X[:6, 2]))
    Xi = np.where(np.isnan(X[:6]), pre.median_, X[:6])
    np.testing.assert_allclose(pre.mean_, Xi.mean(0))
    big = X.copy()
    big[6:] += 1000
    np.testing.assert_allclose(pre.transform(big[:6]), pre.transform(X[:6]))


def test_probe_collapse_uses_training_means():
    X = np.array([[1, 9], [2, 8], [10, 0], [11, 1]], float)
    pre = FoldPreprocessor(["a", "b"], ["G", "G"], unit="gene").fit(X[:2])
    assert list(pre.representatives_) == ["b"]
    pre = FoldPreprocessor(["a", "b"], ["G", "G"], unit="gene").fit(X[2:])
    assert list(pre.representatives_) == ["a"]


def test_differential_expression_is_not_imported_by_models():
    """Full-dataset DE must not be reachable from model code."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1] / "src" / "xdosenet"
    for f in list((root / "models").glob("*.py")) + list((root / "feature_selection").glob("*.py")) + [root / "evaluation" / "nested_cv.py"]:
        txt = f.read_text(encoding="utf-8")
        assert "differential_expression" not in txt and "de_limma" not in txt and "de_welch" not in txt, f.name
