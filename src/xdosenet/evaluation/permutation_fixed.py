"""E7 extended: 1,000 shuffled priors per scheme with fixed hyperparameters (added in response to peer review).

Fully nested tuning for 1,000 shuffles would take tens of CPU-hours, so every run here uses X-DoseNet's modal
hyperparameters from the nested CV (alpha, lambda ratio, final C) with no inner tuning. The real prior is evaluated
with exactly the same protocol, folds and preprocessing, so the comparison is like for like. The 30 fully nested
shuffles of permutation.py remain the primary E7 analysis.
"""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd

from ..config import Config, write_manifest
from ..feature_selection.dosage_weighted_elastic_net import fit_path
from ..feature_selection.stability import mean_jaccard, nogueira
from ..logging_config import get_logger
from ..models.logistic_regression import make_lr
from .data import build_cv_data
from .metrics import balanced_log_loss, compute
from .nested_cv import _prepare, outer_splits
from .permutation import permuted_weights

log = get_logger("permutation_fixed")


def _modal_params(cfg: Config, name: str) -> dict:
    p = pd.read_csv(cfg.path("results") / "tables" / name / "nested_cv_chosen_parameters.csv")
    p = p[p["model"] == "XDOSENET"]
    return {k: float(p[k].mode().iloc[0]) for k in ("alpha", "lambda_ratio", "C")}


def _prepare_folds(d, splits):
    folds = []
    for tr, te in splits:
        pre = d.preprocessor().fit(d.X[tr])
        folds.append({"Ztr": pre.transform(d.X[tr]), "Zte": pre.transform(d.X[te]), "names": pre.names_,
                      "ytr": d.y[tr], "test": np.asarray(te)})
    return folds


def _evaluate(folds, weight_of, prm, ratios, y, n_samples, seed, tol, max_iter):
    from threadpoolctl import threadpool_limits
    from ..performance import disable_power_throttling
    disable_power_throttling()
    sets, ba, P, C = [], [], np.zeros(n_samples), np.zeros(n_samples)
    with threadpool_limits(1):
        for f in folds:
            w = np.array([weight_of.get(g, 1.0) for g in f["names"]])
            res = fit_path(f["Ztr"], f["ytr"], ratios, prm["alpha"], w, tol, max_iter)[-1]
            sel = res.selected
            if len(sel):
                clf = make_lr(prm["C"], seed).fit(f["Ztr"][:, sel], f["ytr"])
                p = clf.predict_proba(f["Zte"][:, sel])[:, 1]
            else:
                p = np.full(len(f["test"]), 0.5)
            sets.append(list(f["names"][sel]))
            ba.append(compute(y[f["test"]], p)["balanced_accuracy"])
            P[f["test"]] += p
            C[f["test"]] += 1
    pooled = P / C
    return {"balanced_accuracy_mean": float(np.nanmean(ba)), "pooled_log_loss": float(compute(y, pooled)["log_loss"]),
            "pooled_balanced_log_loss": balanced_log_loss(y, pooled), "pooled_roc_auc": float(compute(y, pooled)["roc_auc"]),
            "mean_size": float(np.mean([len(s) for s in sets])), "mean_jaccard": mean_jaccard(sets),
            "stability": nogueira(sets, int(np.median([len(f["names"]) for f in folds])))["stability"]}


def run_permutation_fixed(cfg: Config, name: str, n_shuffles: int = 1000) -> pd.DataFrame:
    d, _ = build_cv_data(cfg, name)
    d = _prepare(d)
    splits = outer_splits(d.y, cfg["evaluation"], cfg.seed)
    prm = _modal_params(cfg, name)
    grid = cfg["models"]["elastic_net"]["lambda_ratio"]
    ratios = sorted({r for r in grid if r >= prm["lambda_ratio"]} | {prm["lambda_ratio"]}, reverse=True)
    en = cfg["models"]["elastic_net"]
    log.info("Fixed hyperparameters (modal X-DoseNet choice): %s; preparing %d folds", prm, len(splits))
    folds = _prepare_folds(d, splits)
    measured = sorted(set(d.genes) - {""})
    chrx = [g for g in measured if d.chromosome_of.get(g) == "X"]
    jobs = [("observed", "XDOSENET", d.weight_of), ("observed", "EN (w = 1)", {})]
    for scheme, pool, off in (("genome", measured, 500_000), ("chrX", chrx, 900_000)):
        sub = {g: d.weight_of.get(g, 1.0) for g in pool}
        for r in range(n_shuffles):
            jobs.append((scheme, f"{scheme}_{r:04d}", permuted_weights(sub, pool, np.random.default_rng(cfg.seed * 1000 + off + r))))
    t0 = time.time()
    res = joblib.Parallel(n_jobs=cfg.n_jobs, batch_size=8, verbose=0)(
        joblib.delayed(_evaluate)(folds, w, prm, ratios, d.y, len(d.y), cfg.seed, en["tol"], en["max_iter"]) for _, _, w in jobs)
    log.info("%d runs in %.0f s", len(jobs), time.time() - t0)
    t = pd.DataFrame([{"scheme": s, "run": n, **r} for (s, n, _), r in zip(jobs, res)])
    tdir = cfg.out("tables", name, "x").parent
    t.to_csv(tdir / "permutation_1000_fixed_runs.csv", index=False)
    obs = t[t["run"] == "XDOSENET"].iloc[0]
    rows = []
    for scheme in ("genome", "chrX"):
        null = t[t["scheme"] == scheme]
        for q, higher in (("balanced_accuracy_mean", True), ("pooled_roc_auc", True), ("pooled_log_loss", False),
                          ("stability", True), ("mean_jaccard", True)):
            v = null[q].to_numpy()
            ge = (v >= obs[q] - 1e-12).sum() if higher else (v <= obs[q] + 1e-12).sum()
            rows.append({"scheme": scheme, "metric": q, "xdosenet": obs[q], "elastic_net_w1": t.loc[t["run"] == "EN (w = 1)", q].iloc[0],
                         "null_mean": v.mean(), "null_sd": v.std(ddof=1), "null_q95": np.quantile(v, 0.95 if higher else 0.05),
                         "shuffles_at_least_as_good": int(ge), "empirical_p": (1 + ge) / (1 + len(v)), "n_shuffles": len(v),
                         "protocol": f"fixed alpha={prm['alpha']:g}, lambda ratio={prm['lambda_ratio']:g}, C={prm['C']:g}"})
    tests = pd.DataFrame(rows)
    tests.to_csv(tdir / "permutation_1000_fixed_tests.csv", index=False)
    write_manifest(cfg, "permutation-1000-fixed", name, [tdir / "permutation_1000_fixed_runs.csv", tdir / "permutation_1000_fixed_tests.csv"],
                   {"note": "added in response to peer review", "params": prm, "n_shuffles": n_shuffles})
    log.info("1,000-shuffle control (fixed hyperparameters)\n%s", tests.drop(columns="protocol").round(4).to_string(index=False))
    return tests
