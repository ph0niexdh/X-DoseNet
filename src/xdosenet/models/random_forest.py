"""Random forest (E2)."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

from .base import FittedModel, ModelSpec, anova_order


def make_rf(n_estimators: int, min_samples_leaf: int, seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                                  class_weight="balanced", random_state=seed, n_jobs=1)


class RandomForestSpec(ModelSpec):
    def grid(self, cfg):
        return [{"k": k, "min_samples_leaf": m} for k in cfg["anova_k"] for m in cfg["random_forest"]["min_samples_leaf"]]

    def fit_grid(self, Z, y, ctx, grid):
        o = anova_order(Z, y)
        n = ctx.cfg["random_forest"]["n_estimators"]
        return [FittedModel(make_rf(n, g["min_samples_leaf"], ctx.seed).fit(Z[:, o[:g["k"]]], y), o[:g["k"]], ctx.names)
                for g in grid]
