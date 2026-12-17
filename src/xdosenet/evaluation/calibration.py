"""Calibration curves and expected calibration error."""
from __future__ import annotations

import numpy as np
import pandas as pd


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 5) -> pd.DataFrame:
    """Quantile bins of predicted probability with the observed TS fraction."""
    o = np.argsort(p, kind="stable")
    rows = [{"mean_predicted": p[k].mean(), "observed_fraction": y[k].mean(), "n": len(k)}
            for k in np.array_split(o, bins) if len(k)]
    return pd.DataFrame(rows)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 5) -> float:
    t = calibration_table(y, p, bins)
    return float((t["n"] * (t["mean_predicted"] - t["observed_fraction"]).abs()).sum() / t["n"].sum())
