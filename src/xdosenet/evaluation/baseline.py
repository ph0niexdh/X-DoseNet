"""Reproduction of the paper's fixed conventional baseline (probe sets, linear scale, ANOVA top 100, 5x5 CV)."""
from __future__ import annotations

import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import Config, write_manifest
from ..logging_config import get_logger
from ..models.random_forest import make_rf
from ..models.svm import make_svm
from ..models.xgboost_model import make_xgb
from .data import load_training
from .metrics import compute, fold_summary

log = get_logger("baseline")

PAPER = {"LR": {"accuracy": 0.971, "balanced_accuracy": 0.950, "roc_auc": 0.996, "mcc": 0.929, "pooled_roc_auc": 0.992},
         "RF": {"accuracy": 0.971, "balanced_accuracy": 0.950, "roc_auc": 0.996, "mcc": 0.929, "pooled_roc_auc": 1.000},
         "SVM": {"accuracy": 0.944, "balanced_accuracy": 0.931, "roc_auc": 1.000, "mcc": 0.876, "pooled_roc_auc": 0.992},
         "XGB": {"accuracy": 0.854, "balanced_accuracy": 0.795, "roc_auc": 0.955, "mcc": 0.631, "pooled_roc_auc": 0.938}}


def make_pipeline(clf, k: int) -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("variance", VarianceThreshold(0.0)),
                     ("scale", StandardScaler()), ("select", SelectKBest(f_classif, k=k)), ("clf", clf)])


def classifiers(cfg: Config) -> dict:
    b, s = cfg["models"]["baseline"], cfg.seed
    x = b["xgb"]
    return {"LR": LogisticRegression(class_weight="balanced", max_iter=5000, random_state=s),
            "RF": make_rf(b["rf_trees"], 1, s), "SVM": make_svm(1.0, "scale", s),
            "XGB": make_xgb(x["n_estimators"], x["max_depth"], x["learning_rate"], x["subsample"], s)}


def _one(X, y, tr, te, name, pipe, i):
    from ..performance import disable_power_throttling
    disable_power_throttling()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = clone(pipe).fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        h = m.predict(X[te])
        sup = m["variance"].get_support(indices=True)[m["select"].get_support(indices=True)]
    # SVC.predict uses the decision function while Platt probabilities may disagree; both are recorded.
    c = compute(y[te], p)
    c["accuracy_from_predict"] = float((h == y[te]).mean())
    if name == "SVM":
        from sklearn.metrics import roc_auc_score
        c["roc_auc_decision"] = roc_auc_score(y[te], m.decision_function(X[te]))
    return {"model": name, "outer_fold": i, **c}, te, p, sup


def run_baseline(cfg: Config, name: str) -> dict:
    tdir = cfg.out("tables", name, "x").parent
    ev, k = cfg["evaluation"], cfg["models"]["baseline"]["k"]
    res: dict = {}
    for scale in ("linear", "log2"):
        ds = load_training(cfg, name, scale)
        X, y = ds.X.to_numpy(), ds.y
        splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=cfg.seed).split(X, y))
        clf = classifiers(cfg)
        out = joblib.Parallel(n_jobs=cfg.n_jobs, max_nbytes="1M")(
            joblib.delayed(_one)(X, y, tr, te, n, make_pipeline(c, k), i) for n, c in clf.items() for i, (tr, te) in enumerate(splits))
        folds = pd.DataFrame([o[0] for o in out])
        preds = pd.DataFrame([{"model": o[0]["model"], "outer_fold": o[0]["outer_fold"], "sample": ds.X.index[j], "y": int(y[j]), "p": q}
                              for o in out for j, q in zip(o[1], o[2])])
        pooled = preds.groupby(["model", "sample"], sort=False).agg(y=("y", "first"), p=("p", "mean")).reset_index()
        folds.to_csv(tdir / f"baseline_{scale}_folds.csv", index=False)
        pooled.to_csv(tdir / f"baseline_{scale}_pooled.csv", index=False)
        summ = fold_summary(folds)
        summ.columns = [f"{a}_{b}" for a, b in summ.columns]
        summ.to_csv(tdir / f"baseline_{scale}_summary.csv")
        sel = pd.Series([ds.X.columns[j] for o in out if o[0]["model"] == "LR" for j in o[3]]).value_counts() / len(splits)
        sel.rename("selection_frequency").to_frame().join(ds.var["gene"]).to_csv(tdir / f"baseline_{scale}_selection_frequency.csv")
        for m in clf:
            g = pooled[pooled["model"] == m]
            res[f"{scale}/{m}"] = {"accuracy": summ.loc[m, "accuracy_mean"], "balanced_accuracy": summ.loc[m, "balanced_accuracy_mean"],
                                   "roc_auc": summ.loc[m, "roc_auc_mean"], "mcc": summ.loc[m, "mcc_mean"],
                                   "pooled_roc_auc": compute(g["y"].to_numpy(), g["p"].to_numpy())["roc_auc"]}
    rows = [{"model": m, "metric": q, "paper": PAPER[m][q], "this_run_linear": res[f"linear/{m}"][q], "this_run_log2": res[f"log2/{m}"][q],
             "difference_linear": res[f"linear/{m}"][q] - PAPER[m][q]} for m in PAPER for q in PAPER[m]]
    cmp_ = pd.DataFrame(rows)
    cmp_.to_csv(tdir / "baseline_vs_paper.csv", index=False)
    log.info("Baseline vs paper (linear scale):\n%s", cmp_.round(3).to_string(index=False))
    ds = load_training(cfg, name, "linear")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        n, tr, te = learning_curve(make_pipeline(classifiers(cfg)["RF"], k), ds.X.to_numpy(), ds.y, scoring="balanced_accuracy",
                                   cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=cfg.seed),
                                   train_sizes=np.linspace(0.45, 1.0, 5), n_jobs=cfg.n_jobs, shuffle=True, random_state=cfg.seed,
                                   error_score=np.nan)
    pd.DataFrame({"n_train": n, "train_mean": np.nanmean(tr, 1), "train_sd": np.nanstd(tr, 1), "validation_mean": np.nanmean(te, 1),
                  "validation_sd": np.nanstd(te, 1)}).to_csv(tdir / "learning_curve_rf.csv", index=False)
    write_manifest(cfg, "baseline", name, sorted(tdir.glob("baseline_*.csv")), {"result": res})
    return res
