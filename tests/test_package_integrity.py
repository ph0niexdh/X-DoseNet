"""Every module imports, and the solver converges on hard L1 problems (SYNTHETIC data)."""
import importlib
import pkgutil

import numpy as np


def test_every_module_imports():
    import xdosenet
    for m in pkgutil.walk_packages(xdosenet.__path__, "xdosenet."):
        importlib.import_module(m.name)


def test_cli_lists_all_commands():
    from typer.testing import CliRunner
    from xdosenet.cli import app
    out = CliRunner().invoke(app, ["--help"]).output
    for c in ("inspect", "extract", "prepare", "annotate", "differential-expression", "train", "ablation", "permutation",
              "explain", "biology", "validate", "report", "all"):
        assert c in out


def test_lasso_converges_cold_on_nearly_separable_data():
    """Small lambda, pure L1, n << p, separable classes, no warm start: KKT must still be met."""
    from xdosenet.feature_selection.dosage_weighted_elastic_net import fit, lambda_max
    rng = np.random.default_rng(11)
    X = rng.normal(size=(29, 3000))
    y = np.r_[np.ones(21), np.zeros(8)].astype(int)
    X[y == 1, :6] += 2.5
    X = (X - X.mean(0)) / X.std(0)
    r = fit(X, y, 0.05 * lambda_max(X, y, 1.0), 1.0, max_iter=2000)
    assert r.converged, r.kkt


def test_manifest_accepts_tuple_keys_and_numpy(cfg, tmp_path, monkeypatch):
    import json
    from xdosenet.config import write_manifest
    monkeypatch.setitem(cfg.raw["paths"], "results", str(tmp_path))
    p = write_manifest(cfg, "unit", "SYN", [], {"counts": {("list", "lib"): np.int64(3)}, "v": np.float64(0.5)})
    d = json.loads(p.read_text())
    assert d["counts"] == {"list / lib": 3} and d["v"] == 0.5
