"""Fold-wise SHAP values for fitted fold models."""
from __future__ import annotations

import warnings

import numpy as np


def fold_shap(rec: dict) -> dict | None:
    """SHAP values on the held-out and training rows of one outer fold.

    Linear models: shap.LinearExplainer with the training design as background (log-odds scale).
    Tree models: shap.TreeExplainer (random forest: probability of TS; XGBoost: log-odds).
    The SVM is not explained (KernelSHAP on 7-9 test rows is unstable); this is reported, not hidden.
    """
    import shap

    clf = rec["clf"]
    if clf is None:
        return None
    kind = type(clf).__name__
    Xtr, Xte = np.asarray(rec["design_train"]), np.asarray(rec["design_test"])
    names = list(rec["selected"]) + [f"score:{c}" for c in ("PAR", "escape", "variable", "subject", "autosomal")][: rec["n_extra"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "LogisticRegression":
            ex = shap.LinearExplainer(clf, shap.maskers.Independent(Xtr, max_samples=len(Xtr)))
            vte, vtr, scale = ex.shap_values(Xte), ex.shap_values(Xtr), "log-odds"
        elif kind in ("RandomForestClassifier", "XGBClassifier"):
            ex = shap.TreeExplainer(clf)
            vte, vtr = ex.shap_values(Xte), ex.shap_values(Xtr)
            if isinstance(vte, list):
                vte, vtr = vte[1], vtr[1]
            if np.ndim(vte) == 3:
                vte, vtr = vte[..., 1], vtr[..., 1]
            scale = "probability" if kind == "RandomForestClassifier" else "log-odds"
        else:
            return None
    return {"names": names, "test": np.asarray(vte), "train": np.asarray(vtr), "x_test": Xte, "scale": scale,
            "test_rows": rec["test"], "train_rows": rec["train"]}
