"""Universal internal representation and the on-disk processed format."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROLES = ("unassigned", "training", "internal_validation", "external_validation", "context")


class DataValidationError(RuntimeError):
    """The data contradict what the pipeline needs to assume."""


@dataclass
class ExpressionDataset:
    """samples x features matrix plus metadata, platform, provenance and history."""

    name: str
    X: pd.DataFrame
    obs: pd.DataFrame
    var: pd.DataFrame
    platform: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    scale: str = "unknown"
    role: str = "unassigned"

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise DataValidationError(f"Unknown role '{self.role}'. Choose one of {ROLES}.")
        if not self.X.index.equals(self.obs.index):
            raise DataValidationError(f"{self.name}: expression rows and sample metadata differ.")
        if not self.X.columns.equals(self.var.index):
            raise DataValidationError(f"{self.name}: expression columns and feature metadata differ.")

    def log(self, step: str, **info: Any) -> None:
        self.history.append({"step": step, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **info})

    @property
    def included(self) -> "ExpressionDataset":
        """Only samples with status 'included'."""
        keep = (self.obs["status"] == "included").to_numpy() if "status" in self.obs else np.ones(len(self.obs), bool)
        return ExpressionDataset(self.name, self.X.loc[keep], self.obs.loc[keep], self.var, self.platform,
                                 self.provenance, list(self.history), self.scale, self.role)

    @property
    def y(self) -> np.ndarray:
        """1 = Turner syndrome, 0 = control."""
        g = self.obs["group"]
        if not g.isin(["TS", "control"]).all():
            raise DataValidationError(f"{self.name}: unresolved labels among the selected samples.")
        return (g == "TS").astype(int).to_numpy()

    def save(self, root: Path) -> Path:
        d = root / self.name
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "expression.npz", X=self.X.to_numpy(dtype=np.float64),
                            samples=self.X.index.to_numpy(dtype=str), features=self.X.columns.to_numpy(dtype=str))
        self.obs.to_csv(d / "samples.csv", encoding="utf-8")
        self.var.to_csv(d / "features.csv", encoding="utf-8")
        meta = {k: getattr(self, k) for k in ("name", "platform", "provenance", "history", "scale", "role")}
        (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        return d

    @classmethod
    def load(cls, root: Path, name: str) -> "ExpressionDataset":
        d = root / name
        if not (d / "expression.npz").exists():
            raise DataValidationError(f"{name} is not prepared. Run: python run.py prepare --dataset {name}")
        z = np.load(d / "expression.npz", allow_pickle=False)
        obs = pd.read_csv(d / "samples.csv", index_col=0, dtype=str, keep_default_na=False)
        var = pd.read_csv(d / "features.csv", index_col=0, dtype=str, keep_default_na=False)
        obs.index, var.index = obs.index.astype(str), var.index.astype(str)
        X = pd.DataFrame(z["X"], index=pd.Index(z["samples"].astype(str), dtype=object),
                         columns=pd.Index(z["features"].astype(str), dtype=object))
        if list(X.index) != list(obs.index) or list(X.columns) != list(var.index):
            raise DataValidationError(f"{name}: processed files disagree; run prepare --force.")
        X.index, X.columns = obs.index, var.index
        return cls(X=X, obs=obs, var=var, **json.loads((d / "meta.json").read_text(encoding="utf-8")))
