"""Analyses added in response to peer review (labelled as such in every output).

1. Baselines: XIST alone, unweighted mean PAR1 expression (with and without any fitting), and Elastic Net restricted
   to PAR + escape genes with w = 1 (matched to X-DoseNet on the same restricted gene set, with and without XIC).
2. The same baselines on GSE126712. This is a second, recorded use of the external cohort, added after the
   one-time test: the lock file gets a new entry with its reason, and the original E8 files are left unchanged.
3. Transfer diagnostics for the frozen E8 models (where each model put its weight), to examine why XGBoost
   transferred while the other ANOVA-based pipelines did not.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..annotation.annotation_provenance import load_annotation
from ..config import Config, sha256_file, write_manifest
from ..ingestion.dataset_adapter import DataValidationError, ExpressionDataset
from ..logging_config import get_logger
from ..models.registry import ablation_specs, core_specs, reviewer_specs
from ..preprocessing.transformation import rank_normal
from .data import build_cv_data, load_training
from .experiments import cache_root, compare, run_specs
from .external_validation import external_matrix, shared_genes
from .metrics import bootstrap_ci, compute
from .nested_cv import run_nested_cv, tune_and_fit

log = get_logger("reviewer")

PAIRS = [("XD_PARescape", "EN_PARescape"), ("XD_PARescape_noXIC", "EN_PARescape_noXIC")]
NOTE = "added in response to peer review"


def par1_genes(cfg: Config) -> set[str]:
    a = load_annotation(cfg)
    return set(a.index[a["par"].fillna("") == "PAR1"])


def _specs(cfg: Config) -> dict:
    return reviewer_specs(par1_genes(cfg))


def matched(cfg: Config, name: str, tag: str, pairs) -> pd.DataFrame:
    """Prior minus w = 1 on identical splits and an identical candidate gene set."""
    tdir = cfg.out("tables", name, "x").parent
    folds = pd.read_csv(tdir / f"{tag}_folds.csv")
    pooled = pd.read_csv(tdir / f"{tag}_pooled_probabilities.csv")
    stab = pd.read_csv(tdir / f"{tag}_stability.csv").set_index("model")
    rows = []
    for a, b in pairs:
        c = compare(cfg, {"folds": folds[folds["model"].isin([a, b])], "pooled": pooled[pooled["model"].isin([a, b])]}, b)
        c = c[c["model"] == a].copy()
        for k in ("stability", "low", "high", "mean_size"):
            c[f"{k}_dosage"], c[f"{k}_w1"] = stab.loc[a, k], stab.loc[b, k]
        rows.append(c)
    out = pd.concat(rows).assign(note=NOTE)
    out.to_csv(tdir / f"{tag}_matched_comparisons.csv", index=False)
    return out


def unfitted_scores(X: pd.DataFrame, genes: list[str], par1: set[str]) -> pd.DataFrame:
    """Scores with no fitting at all: −XIST and −mean(PAR1); the sign is fixed in advance (one X copy lowers both)."""
    p1 = [g for g in genes if g in par1]
    return pd.DataFrame({"XIST": -X["XIST"], "PAR1_mean": -X[p1].mean(axis=1)}, index=X.index), p1


def run_internal(cfg: Config, name: str, force: bool = False) -> dict:
    d, ds = build_cv_data(cfg, name)
    specs = _specs(cfg)
    core = {**core_specs(), **ablation_specs()}
    keep = {k: core[k] for k in ("XDOSENET", "EN", "XD_noXIC", "EN_noXIC")}
    base = run_nested_cv(d, list(keep.values()), cfg.raw, cache_root(cfg, name), cfg.seed, cfg.n_jobs)
    out = run_specs(cfg, name, specs, "reviewer_baselines", force, "XDOSENET", d, base)
    matched(cfg, name, "reviewer_baselines", PAIRS)
    # No fitting at all (log2 values of the training cohort, all 36 samples): AUC of each a-priori score.
    lg = load_training(cfg, name, "log2")
    v = lg.var[lg.var["gene"] != ""].assign(m=lg.X.mean())
    rep = v.sort_values("m", ascending=False).drop_duplicates("gene")
    G = lg.X[rep.index]
    G.columns = rep["gene"].to_numpy()
    S, p1 = unfitted_scores(G, list(G.columns), par1_genes(cfg))
    y = lg.y
    raw = pd.DataFrame([{"score": c, "genes": "XIST" if c == "XIST" else ";".join(p1), "roc_auc": roc_auc_score(y, S[c]),
                         "note": "no fitting; sign fixed a priori; all GSE46687 samples"} for c in S])
    raw.to_csv(cfg.out("tables", name, "reviewer_unfitted_scores.csv"), index=False)
    write_manifest(cfg, "reviewer-internal", name, [cfg.out("tables", name, "reviewer_unfitted_scores.csv")],
                   {"note": NOTE, "unfitted": raw.to_dict(orient="records")})
    log.info("Unfitted scores on GSE46687:\n%s", raw.round(3).to_string(index=False))
    return out


def run_external(cfg: Config, train: str, external: str, reason: str) -> pd.DataFrame:
    """Second, recorded use of the external cohort for the reviewer baselines."""
    if cfg.dataset(external).get("role") != "external_validation":
        raise DataValidationError(f"{external} is not an external validation cohort.")
    lock = cfg.out("models", train, f"E8_LOCK_{external}.json")
    if not lock.exists():
        raise DataValidationError("Run the primary external validation first; reviewer baselines are an addition to it.")
    rec = json.loads(lock.read_text(encoding="utf-8"))
    if any(r.get("reason") == reason for r in rec["runs"]):
        raise DataValidationError(f"Already run with this reason ({lock}); results are in results/tables/{external}/.")
    ext = ExpressionDataset.load(cfg.path("processed"), external).included
    d0, _ = build_cv_data(cfg, train)
    d, _ = build_cv_data(cfg, train, rank=True, restrict=shared_genes(d0.genes, ext))
    specs = _specs(cfg)
    # Freeze first (training data only), record the run, then score.
    caches, frozen = {}, {}
    for n, s in specs.items():
        pre, m, fm, info = tune_and_fit(d, np.arange(len(d.y)), s, cfg.raw, cfg.seed, caches)
        frozen[n] = {"mask": m, "fitted": fm, "info": info, "selected": list(pre.names_[m][fm.columns])}
    path = cfg.out("models", train, f"frozen_reviewer_baselines_for_{external}.joblib")
    joblib.dump({"models": frozen, "preprocessor": pre, "config_hash": cfg.model_hash(), "note": NOTE}, path, compress=3)
    rec["runs"].append({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "frozen_sha256": sha256_file(path),
                        "reason": reason, "models": list(specs)})
    lock.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    Z, y = external_matrix(ext, pre), ext.y
    rows = []
    for n, b in frozen.items():
        p = b["fitted"].predict_proba(Z[:, b["mask"]])
        r = {"model": n, "label": specs[n].label, "n_features": max(1, len(b["selected"])), **compute(y, p, 0.5)}
        for q in ("balanced_accuracy", "roc_auc"):
            r[f"{q}_ci_low"], r[f"{q}_ci_high"] = bootstrap_ci(y, p, q, cfg["evaluation"]["bootstrap"], cfg.seed)
        rows.append(r)
    # Scores with no fitting at all on the external cohort (within-sample rank-normal values).
    genes = list(np.asarray(pre.genes, dtype=object)[pre.columns_])
    R = pd.DataFrame(rank_normal(ext.X[genes].to_numpy(float)), index=ext.X.index, columns=genes)
    S, p1 = unfitted_scores(R, genes, par1_genes(cfg))
    for c in S:
        rows.append({"model": f"{c}_unfitted", "label": f"{c} score, no fitting", "n_features": 1 if c == "XIST" else len(p1),
                     "roc_auc": roc_auc_score(y, S[c])})
    out = pd.DataFrame(rows).assign(note=f"{NOTE}; second recorded use of {external}")
    tdir = cfg.out("tables", external, "x").parent
    out.to_csv(tdir / "external_reviewer_baselines.csv", index=False)
    write_manifest(cfg, "reviewer-external", external, [tdir / "external_reviewer_baselines.csv", path],
                   {"reason": reason, "runs": rec["runs"]})
    log.info("Reviewer baselines on %s\n%s", external,
             out[["model", "n_features", "roc_auc", "balanced_accuracy", "specificity"]].round(3).to_string(index=False))
    return out


def transfer_diagnostics(cfg: Config, train: str, external: str) -> pd.DataFrame:
    """Share of each frozen E8 model's weight on XIST and on PAR/escape genes (no external labels used)."""
    b = joblib.load(cfg.path("results") / "models" / train / f"frozen_for_{external}.joblib")
    ann = load_annotation(cfg)
    rows = []
    for n, m in b["models"].items():
        fm = m["fitted"]
        genes = list(m["selected"])
        if fm.clf is None or not genes:
            continue
        kind = type(fm.clf).__name__
        if kind == "LogisticRegression":
            w = np.abs(fm.clf.coef_[0][: len(genes)])
        elif kind == "XGBClassifier":
            imp = fm.clf.get_booster().get_score(importance_type="gain")
            w = np.array([imp.get(f"f{i}", 0.0) for i in range(len(genes))])
        elif kind == "RandomForestClassifier":
            w = fm.clf.feature_importances_[: len(genes)]
        else:
            continue  # the SVM has no per-feature weights
        w = w / w.sum() if w.sum() else w
        cat = np.array([ann["category"].get(g, "other") for g in genes])
        rows.append({"model": n, "importance": "abs coefficient" if kind == "LogisticRegression" else ("gain" if kind == "XGBClassifier" else "impurity"),
                     "n_features": len(genes), "share_XIST_TSIX_JPX": float(w[np.isin(genes, ["XIST", "TSIX", "JPX"])].sum()),
                     "share_PAR_escape": float(w[np.isin(cat, ["PAR", "escape"])].sum()),
                     "share_autosomal": float(w[cat == "autosomal"].sum()),
                     "top_features": ";".join(np.array(genes)[np.argsort(-w)[:5]])})
    out = pd.DataFrame(rows).assign(note=f"{NOTE}; frozen E8 models, weights only")
    out.to_csv(cfg.out("tables", external, "external_transfer_diagnostics.csv"), index=False)
    log.info("Where the frozen models put their weight\n%s", out.drop(columns="note").round(3).to_string(index=False))
    return out
