"""FS-2: recursive feature elimination with a linear logistic model."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def rfe_supports(X: np.ndarray, y: np.ndarray, sizes: list[int], step: float = 0.3, C: float = 1.0) -> dict[int, np.ndarray]:
    """Surviving column indices at each requested size; `step` is the fraction dropped per round."""
    if not 0 < step < 1:
        raise ValueError("step must be a fraction between 0 and 1.")
    sizes = sorted({min(s, X.shape[1]) for s in sizes}, reverse=True)
    keep = np.arange(X.shape[1])
    out: dict[int, np.ndarray] = {}
    for target in sizes:
        while len(keep) > target:
            est = LogisticRegression(C=C, class_weight="balanced", solver="liblinear", dual=True, max_iter=2000, random_state=0)
            est.fit(X[:, keep], y)
            n_next = max(target, int(np.floor(len(keep) * (1 - step))))
            order = np.argsort(-np.abs(est.coef_[0]), kind="stable")
            keep = np.sort(keep[order[:n_next]])
        out[target] = keep.copy()
    return out
