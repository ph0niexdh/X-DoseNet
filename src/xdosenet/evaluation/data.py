"""Build CVData from a prepared training dataset."""
from __future__ import annotations

import numpy as np

from ..annotation.annotation_provenance import load_annotation
from ..config import Config
from ..ingestion.dataset_adapter import DataValidationError, ExpressionDataset
from ..preprocessing.transformation import log2p1
from .nested_cv import CVData, weight_map


def require_training(cfg: Config, name: str) -> None:
    role = cfg.dataset(name).get("role")
    if role != "training":
        raise DataValidationError(f"{name} has role '{role}' and cannot enter model development.")


def load_training(cfg: Config, name: str, scale: str | None = None) -> ExpressionDataset:
    """Included samples of a training dataset on the requested scale ('linear' or 'log2')."""
    require_training(cfg, name)
    ds = ExpressionDataset.load(cfg.path("processed"), name).included
    if ds.role != "training":
        raise DataValidationError(f"{name} was prepared with role '{ds.role}'.")
    want = scale or cfg["preprocessing"]["scale"]
    if want == "log2" and ds.scale in ("linear", "raw_counts"):
        ds.X, _ = log2p1(ds.X, cfg.dataset(name).get("declared_scale"))
        ds.scale = "log2"
        ds.log("log2(x+1)", note="sample-wise constant transform; learns nothing")
    elif want != ds.scale and not (want == "log2" and ds.scale.startswith("log")):
        raise DataValidationError(f"{name}: cannot provide scale '{want}' from '{ds.scale}'.")
    return ds


def build_cv_data(cfg: Config, name: str, kappa: float | None = None, rank: bool = False,
                  restrict: set[str] | None = None, unit: str | None = None) -> tuple[CVData, ExpressionDataset]:
    ds = load_training(cfg, name)
    a = load_annotation(cfg)
    d = CVData(ds.X.to_numpy(np.float64), ds.y, list(ds.X.index), list(ds.X.columns), list(ds.var["gene"]),
               weight_map(a, cfg["dosage"], kappa), a["category"].to_dict(), a["chromosome"].astype(str).to_dict(),
               unit or cfg["preprocessing"]["feature_unit"], rank, restrict)
    return d, ds
