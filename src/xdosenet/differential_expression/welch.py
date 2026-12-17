"""Welch's t-test (descriptive; never used to choose classifier features)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .multiple_testing import benjamini_hochberg


def welch_table(X: pd.DataFrame, y: np.ndarray, log_scale: bool) -> pd.DataFrame:
    """One row per feature; effect is TS minus control."""
    a, b = X.to_numpy()[y == 1], X.to_numpy()[y == 0]
    with np.errstate(all="ignore"):
        t, p = stats.ttest_ind(a, b, axis=0, equal_var=False, nan_policy="omit")
    n1, n0 = len(a), len(b)
    m1, m0, v1, v0 = a.mean(0), b.mean(0), a.var(0, ddof=1), b.var(0, ddof=1)
    sp = np.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / (n1 + n0 - 2))
    with np.errstate(all="ignore"):
        d = (m1 - m0) / sp
    df = pd.DataFrame({"mean_TS": m1, "mean_control": m0, "difference": m1 - m0, "t": t, "p_value": p}, index=X.columns)
    df["log2_fold_change"] = df["difference"] if log_scale else np.log2((m1 + 1) / (m0 + 1))
    df["hedges_g"] = d * (1 - 3 / (4 * (n1 + n0) - 9))
    df["fdr"] = benjamini_hochberg(df["p_value"].to_numpy())
    df.index.name = "feature"
    return df.sort_values("p_value")
