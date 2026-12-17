"""Stability measures, BH and GSEA sanity (SYNTHETIC)."""
import numpy as np
import pandas as pd

from xdosenet.biology.gsea import prerank_gsea
from xdosenet.differential_expression.multiple_testing import benjamini_hochberg
from xdosenet.feature_selection.stability import mean_jaccard, nogueira


def test_stability_bounds():
    same = [["a", "b"]] * 5
    assert mean_jaccard(same) == 1.0
    assert abs(nogueira(same, 100)["stability"] - 1.0) < 1e-12
    rng = np.random.default_rng(0)
    rand = [list(rng.choice(1000, 10, replace=False).astype(str)) for _ in range(25)]
    assert abs(nogueira(rand, 1000)["stability"]) < 0.05


def test_bh_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.random.default_rng(1).random(500) ** 3
    np.testing.assert_allclose(benjamini_hochberg(p), multipletests(p, method="fdr_bh")[1])


def test_gsea_detects_top_set():
    genes = [f"g{i}" for i in range(500)]
    stat = pd.Series(np.linspace(3, -3, 500), index=genes)
    r = prerank_gsea(stat, {"top": set(genes[:20]), "random": set(genes[::25])}, 10, 100, 500, 0).set_index("term")
    assert r.loc["top", "es"] > 0.8 and r.loc["top", "p_value"] < 0.01 and r.loc["random", "p_value"] > 0.05
