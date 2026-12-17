"""Shared driver: run specs through nested CV and write tables, comparisons and stability."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config, write_manifest
from ..feature_selection.stability import selection_frequency, stability_summary
from ..logging_config import get_logger
from .calibration import calibration_table, expected_calibration_error
from .data import build_cv_data
from .metrics import METRICS, bootstrap_ci, compute, corrected_resampled_ttest, fold_summary, paired_bootstrap
from .nested_cv import CVData, collect, fold_table, outer_splits, run_nested_cv

log = get_logger("experiments")


def cache_root(cfg: Config, name: str) -> Path:
    p = cfg.path("results") / "models" / name / "nested_cv"
    p.mkdir(parents=True, exist_ok=True)
    return p


def stability_tables(results: dict[str, list[dict]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, freq = [], {}
    for m, recs in results.items():
        sets = [r["selected"] for r in recs]
        n = int(np.median([r["n_candidates"] for r in recs]))
        rows.append({"model": m, "n_candidates": n, **stability_summary(sets, n)})
        freq[m] = selection_frequency(sets)
    f = pd.DataFrame(freq).fillna(0.0)
    f.index.name = "gene"
    return pd.DataFrame(rows), f


def pooled_table(cfg: Config, pooled: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ev = cfg["evaluation"]
    for m, g in pooled.groupby("model", sort=False):
        y, p = g["y"].to_numpy(), g["p"].to_numpy()
        row = {"model": m, **compute(y, p, 0.5), "ece": expected_calibration_error(y, p)}
        for q in ("balanced_accuracy", "roc_auc", "mcc"):
            row[f"{q}_ci_low"], row[f"{q}_ci_high"] = bootstrap_ci(y, p, q, ev["bootstrap"], cfg.seed)
        rows.append(row)
    return pd.DataFrame(rows)


def compare(cfg: Config, tabs: dict, reference: str, stab: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every model against `reference` on identical splits: corrected t-tests and paired bootstrap."""
    ev = cfg["evaluation"]
    F = tabs["folds"].pivot(index="outer_fold", columns="model")
    P = tabs["pooled"].pivot(index="sample", columns="model", values="p")
    y = tabs["pooled"].drop_duplicates("sample").set_index("sample")["y"].reindex(P.index).to_numpy()
    rows = []
    for m in P.columns:
        if m == reference:
            continue
        for q in ("balanced_accuracy", "roc_auc", "mcc", "log_loss", "brier"):
            t = corrected_resampled_ttest(F[q][m], F[q][reference], 1 / ev["outer_splits"])
            b = paired_bootstrap(y, P[m].to_numpy(), P[reference].to_numpy(), q, ev["bootstrap"], cfg.seed)
            rows.append({"model": m, "reference": reference, "metric": q, "fold_mean_difference": t["mean_difference"],
                         "corrected_t_p": t["p_value"], "pooled_difference": b["difference"], "boot_low": b["low"],
                         "boot_high": b["high"]})
    return pd.DataFrame(rows)


def write_results(cfg: Config, name: str, tag: str, d: CVData, results: dict, reference: str | None = None) -> dict:
    tdir = cfg.out("tables", name, "x").parent
    tabs = collect(results, d)
    s = fold_summary(tabs["folds"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    stab, freq = stability_tables(results)
    s = s.join(stab.set_index("model")[["mean_size", "mean_jaccard", "stability"]])
    s.to_csv(tdir / f"{tag}_fold_summary.csv")
    tabs["folds"].to_csv(tdir / f"{tag}_folds.csv", index=False)
    tabs["predictions"].to_csv(tdir / f"{tag}_predictions.csv", index=False)
    tabs["pooled"].to_csv(tdir / f"{tag}_pooled_probabilities.csv", index=False)
    tabs["params"].to_csv(tdir / f"{tag}_chosen_parameters.csv", index=False)
    pt = pooled_table(cfg, tabs["pooled"])
    pt.to_csv(tdir / f"{tag}_pooled_metrics.csv", index=False)
    stab.to_csv(tdir / f"{tag}_stability.csv", index=False)
    freq.to_csv(tdir / f"{tag}_selection_frequency.csv")
    pd.concat([calibration_table(g["y"].to_numpy(), g["p"].to_numpy()).assign(model=m)
               for m, g in tabs["pooled"].groupby("model", sort=False)]).to_csv(tdir / f"{tag}_calibration.csv", index=False)
    if reference and reference in results and len(results) > 1:
        compare(cfg, tabs, reference).to_csv(tdir / f"{tag}_comparison_vs_{reference}.csv", index=False)
    bad = tabs["params"]["converged"].eq(False).sum()
    if bad:
        log.warning("%d selected fits did not reach the KKT tolerance (see chosen_parameters.csv)", bad)
    log.info("%s: fold means\n%s", tag, s[["accuracy_mean", "balanced_accuracy_mean", "roc_auc_mean", "mcc_mean", "log_loss_mean",
                                          "mean_size", "mean_jaccard", "stability"]].round(3).to_string())
    return {**tabs, "summary": s, "pooled_metrics": pt, "stability": stab, "n_unconverged": int(bad)}


def run_specs(cfg: Config, name: str, specs: dict, tag: str, force: bool = False, reference: str | None = None,
              d: CVData | None = None, extra_for_tables: dict | None = None) -> dict:
    if d is None:
        d, _ = build_cv_data(cfg, name)
    tdir = cfg.out("tables", name, "x").parent
    fold_table(outer_splits(d.y, cfg["evaluation"], cfg.seed), d.samples, d.y, cfg["evaluation"]["outer_splits"]
               ).to_csv(tdir / "outer_fold_assignments.csv", index=False)
    res = run_nested_cv(d, list(specs.values()), cfg.raw, cache_root(cfg, name), cfg.seed, cfg.n_jobs, force)
    allres = {**(extra_for_tables or {}), **res}
    out = write_results(cfg, name, tag, d, allres, reference)
    write_manifest(cfg, tag, name, sorted(tdir.glob(f"{tag}_*.csv")),
                   {"models": {k: s.label for k, s in specs.items()}, "n_unconverged": out["n_unconverged"],
                    "summary": out["summary"].round(5).to_dict(orient="index")})
    out["results"] = res
    out["data"] = d
    return out
