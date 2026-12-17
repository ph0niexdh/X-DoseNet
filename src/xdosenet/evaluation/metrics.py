"""Classification metrics, sample bootstrap and corrected resampled tests. TS is the positive class."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import metrics as M

METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "mcc",
           "brier", "log_loss"]


def compute(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y = np.asarray(y, int)
    h = (p >= threshold).astype(int)
    tn, fp, fn, tp = M.confusion_matrix(y, h, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "accuracy": M.accuracy_score(y, h),
        "balanced_accuracy": M.balanced_accuracy_score(y, h) if both else np.nan,
        "precision": M.precision_score(y, h, zero_division=0), "recall": M.recall_score(y, h, zero_division=0),
        "specificity": tn / (tn + fp) if tn + fp else np.nan, "f1": M.f1_score(y, h, zero_division=0),
        "roc_auc": M.roc_auc_score(y, p) if both else np.nan,
        "pr_auc": M.average_precision_score(y, p) if both else np.nan,
        "mcc": M.matthews_corrcoef(y, h), "brier": float(np.mean((p - y) ** 2)),
        "log_loss": M.log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1]),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def fast_metric(y: np.ndarray, p: np.ndarray, metric: str, threshold: float = 0.5) -> float:
    """Numpy versions of the bootstrapped metrics (identical definitions to compute(); tested against it)."""
    y = np.asarray(y, int)
    if metric == "roc_auc":
        n1, n0 = y.sum(), len(y) - y.sum()
        if n1 == 0 or n0 == 0:
            return np.nan
        r = stats.rankdata(p)
        return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    if metric in ("brier", "log_loss"):
        if metric == "brier":
            return float(np.mean((p - y) ** 2))
        q = np.clip(p, 1e-7, 1 - 1e-7)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
    h = (p >= threshold).astype(int)
    tp, tn = int(((h == 1) & (y == 1)).sum()), int(((h == 0) & (y == 0)).sum())
    fp, fn = int(((h == 1) & (y == 0)).sum()), int(((h == 0) & (y == 1)).sum())
    if metric == "balanced_accuracy":
        return 0.5 * (tp / (tp + fn) + tn / (tn + fp)) if (tp + fn) and (tn + fp) else np.nan
    if metric == "mcc":
        d = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return (tp * tn - fp * fn) / d if d else 0.0
    return compute(y, p, threshold)[metric]


def balanced_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    """Mean of the class-wise log losses; used for inner-fold tuning."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-0.5 * (np.log(p[y == 1]).mean() + np.log(1 - p[y == 0]).mean()))


def bootstrap_ci(y, p, metric: str, n: int, seed: int, threshold: float = 0.5) -> tuple[float, float]:
    """Stratified percentile bootstrap over people (pooled out-of-fold probabilities held fixed)."""
    rng = np.random.default_rng(seed)
    i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    v = []
    for _ in range(n):
        k = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        v.append(fast_metric(y[k], p[k], metric, threshold))
    return tuple(np.nanpercentile(v, [2.5, 97.5]))


def paired_bootstrap(y, pa, pb, metric: str, n: int, seed: int, threshold: float = 0.5) -> dict[str, float]:
    """Interval for metric(a) - metric(b) on the same resampled people."""
    rng = np.random.default_rng(seed)
    i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = []
    for _ in range(n):
        k = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        d.append(fast_metric(y[k], pa[k], metric, threshold) - fast_metric(y[k], pb[k], metric, threshold))
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return {"difference": compute(y, pa, threshold)[metric] - compute(y, pb, threshold)[metric], "low": lo, "high": hi}


def corrected_resampled_ttest(a: np.ndarray, b: np.ndarray, test_fraction: float) -> dict[str, float]:
    """Nadeau & Bengio corrected t-test for repeated cross-validation differences."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    n, v = len(d), d.var(ddof=1) if len(d) > 1 else np.nan
    if n < 2 or v == 0:
        return {"mean_difference": float(d.mean()) if n else np.nan, "t": np.nan, "p_value": np.nan}
    t = d.mean() / np.sqrt(v * (1 / n + test_fraction / (1 - test_fraction)))
    return {"mean_difference": float(d.mean()), "t": float(t), "p_value": float(2 * stats.t.sf(abs(t), n - 1))}


def fold_summary(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over outer test folds per model (the SD is not a confidence interval)."""
    g = folds.groupby("model", sort=False)[METRICS]
    return pd.concat({"mean": g.mean(), "sd": g.std(ddof=1)}, axis=1).swaplevel(axis=1).sort_index(axis=1)[METRICS]
