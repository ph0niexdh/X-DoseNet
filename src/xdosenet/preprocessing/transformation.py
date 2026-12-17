"""Value-scale transformations with explicit guards against double logging."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from ..ingestion.dataset_adapter import DataValidationError
from ..ingestion.format_detection import detect_scale


def log2p1(X: pd.DataFrame, declared: str | None = None) -> tuple[pd.DataFrame, dict]:
    """log2(x+1) only when the data are demonstrably linear; otherwise refuse."""
    info = detect_scale(X.to_numpy())
    if info["scale"] not in ("linear", "raw_counts"):
        raise DataValidationError(f"Refusing log2(x+1): data look like '{info['scale']}' ({info['reason']}).")
    if declared and declared not in ("linear", "raw_counts", "tpm"):
        raise DataValidationError(f"Refusing log2(x+1): the dataset is declared '{declared}'.")
    return np.log2(X + 1.0), info


def rank_normal(X: np.ndarray) -> np.ndarray:
    """Within-sample rank to normal scores (ties averaged). Each row uses only itself."""
    X = np.asarray(X, float)
    if np.isnan(X).any():
        raise DataValidationError("rank_normal needs complete rows; drop or impute features first.")
    R = np.apply_along_axis(rankdata, 1, X)
    return norm.ppf((R - 0.375) / (X.shape[1] + 0.25))
