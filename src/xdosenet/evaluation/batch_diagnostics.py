"""Negative controls for technical batch. These qualify every GSE46687 result; they do not change any model."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import Config, write_manifest
from ..differential_expression.welch import welch_table
from ..logging_config import get_logger
from .data import load_training
from .metrics import compute

log = get_logger("batch")


def _cv(X: np.ndarray, y: np.ndarray, seed: int, k: int | None, splits: int = 5) -> dict:
    steps = [("scale", StandardScaler())]
    if k:
        steps.append(("select", SelectKBest(f_classif, k=min(k, X.shape[1]))))
    steps.append(("clf", LogisticRegression(class_weight="balanced", max_iter=5000)))
    P, n = np.zeros(len(y)), np.zeros(len(y))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, te in RepeatedStratifiedKFold(n_splits=splits, n_repeats=5, random_state=seed).split(X, y):
            P[te] += Pipeline(steps).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            n[te] += 1
    m = compute(y, P / n)
    return {q: m[q] for q in ("balanced_accuracy", "roc_auc", "mcc")}


def run_batch_diagnostics(cfg: Config, name: str) -> pd.DataFrame | None:
    ds = load_training(cfg, name, "log2")
    if "scan_date" not in ds.obs:
        log.info("No scan dates for %s; batch diagnostics skipped.", name)
        return None
    tdir = cfg.out("tables", name, "x").parent
    X, y = ds.X, ds.y
    d = pd.to_datetime(ds.obs["scan_date"])
    rows = []
    spike = [c for c in X if c.startswith("AFFX-")]
    # Bacterial/phage hybridisation and labelling controls carry no human biology.
    exo = [c for c in spike if any(s in c.lower() for s in ("biob", "bioc", "biodn", "crex", "dapx", "lysx", "phex", "thrx", "trpnx", "affx-r2-bs", "affx-r2-ec", "affx-r2-p1"))]
    rows.append({"test": "Karyotype from exogenous spike-in controls only", "n_features": len(exo), "n_samples": len(y),
                 "positives": int(y.sum()), **_cv(X[exo].to_numpy(), y, cfg.seed, None)})
    ts = ds.obs["group"] == "TS"
    late = (d[ts].dt.year == 2008).astype(int).to_numpy()
    rows.append({"test": "Scan year 2008 vs 2006 within TS (all probe sets, top 100)", "n_features": X.shape[1],
                 "n_samples": len(late), "positives": int(late.sum()), **_cv(X[ts].to_numpy(), late, cfg.seed, 100)})
    aut = ~ds.var["gene"].isin(_x_y_genes(cfg))
    rows.append({"test": "Karyotype from non-sex-chromosome probe sets only (top 100)", "n_features": int(aut.sum()), "n_samples": len(y),
                 "positives": int(y.sum()), **_cv(X.loc[:, aut.to_numpy()].to_numpy(), y, cfg.seed, 100)})
    w = welch_table(X[ts], late, True)
    out = pd.DataFrame(rows)
    out["interpretation"] = ["well above 0.5 AUC means hybridisation batch alone predicts karyotype",
                             "well above 0.5 AUC means scan batch changes expression strongly in one karyotype",
                             "cannot separate autosomal biology from batch"]
    out.to_csv(tdir / "batch_diagnostics.csv", index=False)
    n_sig = int((w["fdr"] < 0.05).sum())
    pd.DataFrame({"comparison": ["TS scanned 2008 vs 2006"], "n_2008": [int(late.sum())], "n_2006": [int((1 - late).sum())],
                  "probe_sets_fdr_0.05": [n_sig]}).to_csv(tdir / "batch_de_within_ts.csv", index=False)
    log.warning("Batch diagnostics:\n%s\nWithin-TS 2008 vs 2006: %d probe sets FDR<0.05", out.drop(columns="interpretation").round(3).to_string(index=False), n_sig)
    write_manifest(cfg, "batch-diagnostics", name, [tdir / "batch_diagnostics.csv"], {"within_ts_batch_de": n_sig, "rows": rows})
    return out


def _x_y_genes(cfg: Config) -> set[str]:
    from ..annotation.annotation_provenance import load_annotation
    a = load_annotation(cfg)
    return set(a.index[a["chromosome"].isin(["X", "Y"])]) | {""}
