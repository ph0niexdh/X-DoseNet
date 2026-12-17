"""RBF support vector machine (E3)."""
from __future__ import annotations

import warnings

from sklearn.svm import SVC

from .base import FittedModel, ModelSpec, anova_order


def make_svm(C: float, gamma, seed: int) -> SVC:
    return SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced", probability=True, random_state=seed)


class SVMSpec(ModelSpec):
    def grid(self, cfg):
        return [{"k": k, "C": C, "gamma": g} for k in cfg["anova_k"] for C in cfg["svm"]["C"] for g in cfg["svm"]["gamma"]]

    def fit_grid(self, Z, y, ctx, grid):
        o = anova_order(Z, y)
        out = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            for g in grid:
                out.append(FittedModel(make_svm(g["C"], g["gamma"], ctx.seed).fit(Z[:, o[:g["k"]]], y), o[:g["k"]], ctx.names))
        return out
