"""XGBoost comparison model."""
from __future__ import annotations

from xgboost import XGBClassifier

from .base import FittedModel, ModelSpec, anova_order


def make_xgb(n_estimators: int, max_depth: int, learning_rate: float, subsample: float, seed: int) -> XGBClassifier:
    return XGBClassifier(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, subsample=subsample,
                         eval_metric="logloss", random_state=seed, n_jobs=1, tree_method="hist")


class XGBoostSpec(ModelSpec):
    def grid(self, cfg):
        x = cfg["xgboost"]
        return [{"k": k, "n_estimators": n, "max_depth": d, "learning_rate": r}
                for k in cfg["anova_k"] for n in x["n_estimators"] for d in x["max_depth"] for r in x["learning_rate"]]

    def fit_grid(self, Z, y, ctx, grid):
        o = anova_order(Z, y)
        s = ctx.cfg["xgboost"]["subsample"]
        out = []
        for g in grid:
            m = make_xgb(g["n_estimators"], g["max_depth"], g["learning_rate"], s, ctx.seed)
            out.append(FittedModel(m.fit(Z[:, o[:g["k"]]], y), o[:g["k"]], ctx.names))
        return out
