"""Fold-level preprocessing, context and the model-specification interface."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..ingestion.dataset_adapter import DataValidationError
from ..preprocessing.transformation import rank_normal


class FoldPreprocessor:
    """Impute, collapse probes to genes, drop constants and scale. Every statistic comes from fit() data only."""

    def __init__(self, features: list[str], genes: list[str] | None, unit: str = "gene",
                 rank: bool = False, restrict: set[str] | None = None, scale: bool = True):
        self.features, self.unit, self.rank, self.restrict, self.scale = list(features), unit, rank, restrict, scale
        self.genes = None if genes is None else np.asarray(genes, dtype=object)
        if unit == "gene" and genes is None:
            raise DataValidationError("Gene-level features need a feature-to-gene map.")

    def fit(self, X: np.ndarray) -> "FoldPreprocessor":
        X = np.asarray(X, float)
        if X.shape[1] != len(self.features):
            raise DataValidationError("Matrix columns do not match the preprocessor's features.")
        with np.errstate(all="ignore"):
            self.median_ = np.nan_to_num(np.nanmedian(X, axis=0))
        X = self._impute(X)
        if self.unit == "gene":
            mean = X.mean(axis=0)
            cols = pd.DataFrame({"i": np.arange(len(mean)), "g": self.genes, "m": mean})
            cols = cols[cols["g"].astype(str) != ""]
            if self.restrict is not None:
                cols = cols[cols["g"].isin(self.restrict)]
            cols = cols.sort_values(["g", "m", "i"], ascending=[True, False, True], kind="stable").drop_duplicates("g")
            self.columns_, names = cols["i"].to_numpy(), cols["g"].to_numpy(dtype=object)
        else:
            names = np.asarray(self.features, dtype=object)
            self.columns_ = np.arange(len(names))
        X = self._select(X)
        sd = X.std(axis=0)
        self.keep_ = sd > 1e-12
        self.names_ = names[self.keep_]
        self.representatives_ = np.asarray(self.features, dtype=object)[self.columns_][self.keep_]
        self.mean_, self.sd_ = X[:, self.keep_].mean(axis=0), sd[self.keep_]
        return self

    def _impute(self, X: np.ndarray) -> np.ndarray:
        return np.where(np.isnan(X), self.median_, X) if np.isnan(X).any() else X

    def _select(self, X: np.ndarray) -> np.ndarray:
        X = X[:, self.columns_]
        return rank_normal(X) if self.rank else X

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = self._select(self._impute(np.asarray(X, float)))[:, self.keep_]
        return (Z - self.mean_) / self.sd_ if self.scale else Z


@dataclass
class FoldContext:
    """What a model may know besides the training matrix."""

    names: np.ndarray
    weights: np.ndarray
    categories: np.ndarray
    seed: int
    cfg: dict[str, Any]


@dataclass
class FittedModel:
    """Classifier on a subset of preprocessed columns."""

    clf: Any
    columns: np.ndarray
    names: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)
    extra: Any = None  # optional callable Z -> extra columns
    prior: float | None = None  # constant prediction when nothing was selected

    def design(self, Z: np.ndarray) -> np.ndarray:
        D = Z[:, self.columns]
        return np.hstack([D, self.extra(Z)]) if self.extra is not None else D

    def predict_proba(self, Z: np.ndarray) -> np.ndarray:
        if self.clf is None:
            return np.full(len(Z), self.prior)
        return self.clf.predict_proba(self.design(Z))[:, 1]


class ModelSpec:
    """A named model with a parameter grid. Subclasses implement fit_grid."""

    def __init__(self, name: str, label: str, gene_filter=None, weights: dict[str, float] | None = None):
        self.name, self.label, self.gene_filter, self.weights = name, label, gene_filter, weights

    def grid(self, cfg: dict) -> list[dict]:
        raise NotImplementedError

    def fit_grid(self, Z: np.ndarray, y: np.ndarray, ctx: FoldContext, grid: list[dict]) -> list[FittedModel]:
        raise NotImplementedError

    def column_mask(self, names: np.ndarray, categories: np.ndarray, chromosomes: np.ndarray) -> np.ndarray:
        if self.gene_filter is None:
            return np.ones(len(names), bool)
        m = np.asarray(self.gene_filter(names, categories, chromosomes), bool)
        if not m.any():
            raise DataValidationError(f"{self.name}: the feature filter removed every gene.")
        return m


def anova_order(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Columns by decreasing training-fold ANOVA F."""
    from sklearn.feature_selection import f_classif
    with np.errstate(all="ignore"):
        F, _ = f_classif(Z, y)
    return np.argsort(-np.nan_to_num(F, nan=-1.0), kind="stable")
