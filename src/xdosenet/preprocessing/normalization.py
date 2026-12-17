"""Normalisation state inspection and count normalisation."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sample_distribution_table(X: pd.DataFrame) -> pd.DataFrame:
    """Per-sample quantiles; near-identical quantiles mean the matrix was already normalised."""
    q = X.quantile([.05, .25, .5, .75, .95], axis=1).T
    q.columns = ["q05", "q25", "median", "q75", "q95"]
    q["n_missing"] = X.isna().sum(axis=1)
    return q


def normalization_state(X: pd.DataFrame) -> dict:
    """Coefficient of variation of sample medians; small values mean normalisation is already present."""
    med = X.median(axis=1)
    cv = float(med.std() / abs(med.mean())) if med.mean() else float("nan")
    return {"median_cv": cv, "already_normalized": bool(cv < 0.05)}


def counts_to_log_cpm(counts: pd.DataFrame, prior: float = 1.0) -> pd.DataFrame:
    """log2 counts per million; uses each sample's own library size only."""
    lib = counts.sum(axis=1)
    return np.log2(counts.add(prior).div(lib + 2 * prior, axis=0) * 1e6)
