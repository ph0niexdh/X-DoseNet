"""Reviewer-requested baselines that need little or no machine learning.

XIST_ONLY  : logistic regression on XIST expression alone.
PAR1_MEAN  : the unweighted mean of training-standardised PAR1 genes, one score per sample; logistic regression on
             that single score (its ranking equals the raw score's, so ROC-AUC needs no fitted weights).
Both are fitted inside the same outer training folds as every other model.
"""
from __future__ import annotations

import numpy as np

from .base import FittedModel, ModelSpec
from .logistic_regression import make_lr


class MeanOfColumns:
    """Picklable feature block: mean of the given columns of the standardised matrix."""

    def __init__(self, cols: np.ndarray, sign: float = 1.0):
        self.cols, self.sign = np.asarray(cols, int), float(sign)

    def __call__(self, Z: np.ndarray) -> np.ndarray:
        return (self.sign * Z[:, self.cols].mean(axis=1))[:, None]


class GeneScoreSpec(ModelSpec):
    """A fixed gene (or the mean of a fixed gene set) followed by logistic regression; no selection, no tuning."""

    def __init__(self, name: str, label: str, genes: set[str], mean: bool):
        super().__init__(name, label)
        self.genes, self.mean = set(genes), mean

    def grid(self, cfg):
        return [{"C": 1.0}]

    def fit_grid(self, Z, y, ctx, grid):
        idx = np.flatnonzero(np.isin(ctx.names, list(self.genes)))
        if len(idx) == 0:
            raise ValueError(f"{self.name}: none of {sorted(self.genes)[:5]} is measured in this fold.")
        out = []
        for g in grid:
            if self.mean:
                fm = FittedModel(None, np.array([], int), ctx.names, {"genes": list(ctx.names[idx])}, MeanOfColumns(idx))
            else:
                fm = FittedModel(None, idx[:1], ctx.names, {"genes": list(ctx.names[idx[:1]])})
            fm.clf = make_lr(g["C"], ctx.seed).fit(fm.design(Z), y)
            out.append(fm)
        return out
