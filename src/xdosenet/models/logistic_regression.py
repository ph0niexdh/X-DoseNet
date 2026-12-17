"""Logistic regression baseline (E1) and the shared regularised final LR."""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression

from .base import FittedModel, ModelSpec, anova_order


def make_lr(C: float, seed: int) -> LogisticRegression:
    return LogisticRegression(C=C, class_weight="balanced", solver="lbfgs", max_iter=5000, random_state=seed)


class LogisticSpec(ModelSpec):
    def grid(self, cfg):
        return [{"k": k, "C": C} for k in cfg["anova_k"] for C in cfg["logistic_regression"]["C"]]

    def fit_grid(self, Z, y, ctx, grid):
        o = anova_order(Z, y)
        return [FittedModel(make_lr(g["C"], ctx.seed).fit(Z[:, o[:g["k"]]], y), o[:g["k"]], ctx.names) for g in grid]
