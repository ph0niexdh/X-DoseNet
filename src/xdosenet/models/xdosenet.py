"""Penalised selectors followed by regularised logistic regression: LASSO, RFE, Elastic Net and X-DoseNet."""
from __future__ import annotations

import numpy as np

from ..feature_selection.dosage_weighted_elastic_net import fit_path
from ..feature_selection.rfe import rfe_supports
from .base import FittedModel, FoldContext, ModelSpec
from .logistic_regression import make_lr

SCORE_CATEGORIES = ("PAR", "escape", "variable", "subject", "autosomal")


def dosage_category_scores(Z: np.ndarray, categories: np.ndarray) -> np.ndarray:
    """Eq. (3): mean training-standardised expression per category, samples x SCORE_CATEGORIES."""
    cols = []
    for c in SCORE_CATEGORIES:
        m = categories == c
        cols.append(Z[:, m].mean(axis=1) if m.any() else np.zeros(len(Z)))
    return np.column_stack(cols)


class CategoryScores:
    """Picklable Eq. (3) feature block."""

    def __init__(self, categories: np.ndarray):
        self.categories = np.asarray(categories, dtype=object)

    def __call__(self, Z: np.ndarray) -> np.ndarray:
        return dosage_category_scores(Z, self.categories)


def _finish(Z, y, idx, C, ctx: FoldContext, info: dict, extra=None) -> FittedModel:
    if len(idx) == 0 and extra is None:
        return FittedModel(None, idx, ctx.names, {**info, "empty": True}, prior=0.5)
    m = FittedModel(None, idx, ctx.names, info, extra)
    m.clf = make_lr(C, ctx.seed).fit(m.design(Z), y)
    return m


class ElasticNetSpec(ModelSpec):
    """E4 when use_weights is False, X-DoseNet (E5) when it is True."""

    def __init__(self, name, label, use_weights: bool, lasso: bool = False, category_scores: bool = False, **kw):
        super().__init__(name, label, **kw)
        self.use_weights, self.lasso, self.category_scores = use_weights, lasso, category_scores

    def grid(self, cfg):
        alphas = [1.0] if self.lasso else cfg["elastic_net"]["alpha"]
        ratios = cfg["lasso"]["lambda_ratio"] if self.lasso else cfg["elastic_net"]["lambda_ratio"]
        return [{"alpha": a, "lambda_ratio": r, "C": C} for a in alphas for r in ratios for C in cfg["final_lr_C"]]

    def fit_grid(self, Z, y, ctx, grid):
        w = ctx.weights if self.use_weights else np.ones(Z.shape[1])
        en = ctx.cfg["elastic_net"]
        paths = {}
        full = ctx.cfg["lasso" if self.lasso else "elastic_net"]["lambda_ratio"]
        for a in sorted({g["alpha"] for g in grid}):
            need = {g["lambda_ratio"] for g in grid if g["alpha"] == a}
            # Warm-start through the configured path down to the smallest requested lambda (same optimum, faster).
            rs = sorted({r for r in full if r >= min(need)} | need, reverse=True)
            for r, res in zip(rs, fit_path(Z, y, rs, a, w, en["tol"], en["max_iter"])):
                paths[a, r] = res
        extra = CategoryScores(ctx.categories) if self.category_scores else None
        out = []
        for g in grid:
            res = paths[g["alpha"], g["lambda_ratio"]]
            info = {"kkt": res.kkt, "converged": res.converged, "n_iter": res.n_iter, "lambda": res.lam,
                    "en_coef": res.beta[res.selected]}
            out.append(_finish(Z, y, res.selected, g["C"], ctx, info, extra))
        return out


class RFESpec(ModelSpec):
    """FS-2 followed by regularised LR."""

    def grid(self, cfg):
        return [{"n_features": n, "C": C} for n in cfg["rfe"]["n_features"] for C in cfg["final_lr_C"]]

    def fit_grid(self, Z, y, ctx, grid):
        sup = rfe_supports(Z, y, sorted({g["n_features"] for g in grid}), ctx.cfg["rfe"]["step"])
        return [_finish(Z, y, sup[min(g["n_features"], Z.shape[1])], g["C"], ctx, {}) for g in grid]
