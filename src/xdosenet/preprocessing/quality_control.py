"""PCA, sample correlation, outlier flags and batch audit. Samples are flagged, never removed."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def run_pca(X: pd.DataFrame, n: int = 10) -> tuple[pd.DataFrame, np.ndarray]:
    """PCA of standardised features (descriptive, uses all samples)."""
    M = X.to_numpy(float)
    if np.isnan(M).any():
        M = np.where(np.isnan(M), np.nanmedian(M, axis=0), M)
    sd = M.std(axis=0)
    M = (M[:, sd > 0] - M[:, sd > 0].mean(0)) / sd[sd > 0]
    p = PCA(n_components=min(n, *M.shape), svd_solver="full")
    S = p.fit_transform(M)
    return pd.DataFrame(S, index=X.index, columns=[f"PC{i+1}" for i in range(S.shape[1])]), p.explained_variance_ratio_


def flag_outliers(scores: pd.DataFrame, corr: pd.DataFrame, z: float = 3.5) -> pd.DataFrame:
    """Robust z-scores (median/MAD) on PC1-PC3 and on mean sample correlation."""
    def rz(v: pd.Series) -> pd.Series:
        mad = np.median(np.abs(v - v.median())) * 1.4826
        return (v - v.median()) / mad if mad > 0 else v * 0
    out = pd.DataFrame({f"rz_{c}": rz(scores[c]) for c in scores.columns[:3]})
    out["mean_correlation"] = (corr.sum() - 1) / (len(corr) - 1)
    out["rz_mean_correlation"] = rz(out["mean_correlation"])
    hits = out[[c for c in out if c.startswith("rz_PC")]].abs().gt(z)
    hits["rz_mean_correlation"] = out["rz_mean_correlation"] < -z
    out["flagged"] = hits.any(axis=1)
    out["flag_reason"] = [", ".join(c for c in hits if r[c]) for _, r in hits.iterrows()]
    out["decision"] = np.where(out["flagged"], "retained, flagged for manual review", "retained")
    return out


def batch_audit(obs: pd.DataFrame) -> dict:
    """Is the group label separable from the array scan date?"""
    if "scan_date" not in obs:
        return {"available": False}
    d = pd.to_datetime(obs["scan_date"], errors="coerce")
    tab = pd.crosstab(obs["group"], d.dt.date.astype(str))
    years = pd.crosstab(obs["group"], d.dt.year)
    confounded = bool(((tab > 0).sum(axis=0) == 1).all() and len(tab) > 1)
    return {"available": True, "by_date": tab, "by_year": years, "completely_confounded": confounded}
