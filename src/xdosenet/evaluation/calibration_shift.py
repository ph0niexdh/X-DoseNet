"""Why the 0.5 threshold failed on the external cohort (post hoc, descriptive).

No model, gene set or threshold is changed. Labels of the external cohort are read only to report accuracy.

1. Score distributions and the per-gene decomposition of the logit shift between external and training controls.
2. Zeros and tied ranks, over all genes and over the signature genes.
3. Label-free counterfactual: the same frozen classifiers after each gene is standardised with the external cohort's
   own mean and SD (no labels). If the failure is a marginal shift of the inputs, the fixed threshold should recover.
4. Model instability: the 25 outer-fold refits of the rank pipeline are each applied to the external cohort.
5. Zero-censoring simulation on the training cohort: the lowest ranks of every held-out sample are tied, as RNA-seq
   zeros are, and scored with the fold model that never saw the sample.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..config import Config, write_manifest
from ..ingestion.dataset_adapter import ExpressionDataset
from ..logging_config import get_logger
from ..models.registry import ablation_specs, core_specs
from ..preprocessing.transformation import rank_normal
from .data import build_cv_data
from .experiments import cache_root
from .external_validation import external_matrix, shared_genes
from .metrics import compute
from .nested_cv import _mask, _prepare, run_nested_cv

log = get_logger("calibration_shift")
REASON = "post-hoc diagnostics of the threshold failure (score distributions, zeros, label-free re-standardisation, fold refits)"
MODELS = ("XDOSENET", "XD_noXIC", "EN", "EN_noXIC", "LASSO", "RFE", "XGB", "LR", "RF", "SVM")


def _acc(y, p) -> dict:
    m = compute(y, p, 0.5)
    return {k: m[k] for k in ("roc_auc", "balanced_accuracy", "recall", "specificity", "brier")}


def _record(lock, reason) -> None:
    rec = json.loads(lock.read_text(encoding="utf-8"))
    if not any(r.get("reason") == reason for r in rec["runs"]):
        rec["runs"].append({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reason": reason})
        lock.write_text(json.dumps(rec, indent=2), encoding="utf-8")


def run_shift(cfg: Config, train: str, external: str) -> dict[str, pd.DataFrame]:
    _record(cfg.out("models", train, f"E8_LOCK_{external}.json"), REASON)
    b = joblib.load(cfg.path("results") / "models" / train / f"frozen_for_{external}.joblib")
    pre, ext = b["preprocessor"], ExpressionDataset.load(cfg.path("processed"), external).included
    d0, _ = build_cv_data(cfg, train)
    d, _ = build_cv_data(cfg, train, rank=True, restrict=shared_genes(d0.genes, ext))
    d = _prepare(d)
    Zt, Ze, yt, ye = pre.transform(d.X), external_matrix(ext, pre), d.y, ext.y
    names = np.asarray(pre.names_, dtype=object)
    all_genes = np.asarray(pre.genes, dtype=object)[pre.columns_]
    zero = (ext.X[list(all_genes)].to_numpy(float) == 0)
    Zs = (Ze - Ze.mean(0)) / np.where(Ze.std(0) > 1e-12, Ze.std(0), 1.0)

    # 1. scores and 3. label-free counterfactual
    rows, contrib, samples = [], [], []
    for m in MODELS:
        mb = b["models"][m]
        fm, mask = mb["fitted"], mb["mask"]
        pe, ps, pt = (fm.predict_proba(Z[:, mask]) for Z in (Ze, Zs, Zt))
        rows.append({"model": m, **{f"frozen_{k}": v for k, v in _acc(ye, pe).items()},
                     **{f"restandardised_{k}": v for k, v in _acc(ye, ps).items()}})
        if type(fm.clf).__name__ == "LogisticRegression" and m in ("XDOSENET", "XD_noXIC", "EN", "EN_noXIC"):
            sel, w = np.asarray(mb["selected"], dtype=object), fm.clf.coef_[0]
            De, Dt = fm.design(Ze[:, mask]), fm.design(Zt[:, mask])
            le, lt = De @ w + fm.clf.intercept_[0], Dt @ w + fm.clf.intercept_[0]
            ls = fm.design(Zs[:, mask]) @ w + fm.clf.intercept_[0]
            for grp, s, y in (("training", lt, yt), ("external", le, ye), ("external, re-centred", ls, ye)):
                samples += [{"model": m, "set": grp, "y": int(c), "logit": float(v)} for c, v in zip(y, s)]
                for c, lab in ((0, "control"), (1, "TS")):
                    v = s[y == c]
                    contrib.append({"model": m, "item": f"logit {grp} {lab}", "mean": v.mean(), "min": v.min(), "max": v.max()})
            zf = pd.Series(zero[ye == 0].mean(0), index=all_genes)
            for g, wj, a, c in zip(sel, w, De[ye == 0].mean(0), Dt[yt == 0].mean(0)):
                contrib.append({"model": m, "item": f"gene {g}", "coef": wj, "mean": wj * (a - c), "external_control_z": a,
                                "training_control_z": c, "zero_fraction_controls": zf[g]})
    scores, contrib = pd.DataFrame(rows), pd.DataFrame(contrib)

    # 2. zeros, ties and where the spread of the external z-scores comes from
    offs, within = Ze.mean(0), Ze.std(0)
    never0 = ~zero[:, pre.keep_].any(0)
    sig = np.isin(all_genes, list(b["models"]["XDOSENET"]["selected"]))
    shift = pd.DataFrame([
        ("zero fraction per sample, all genes", zero.mean()), ("zero fraction per sample, X-DoseNet signature genes", zero[:, sig].mean()),
        ("genes with no zero in any external sample", never0.mean()), ("external z SD, all genes", Ze.std()),
        ("SD of per-gene mean shift (platform offset)", offs.std()), ("root mean within-gene variance", np.sqrt((within**2).mean())),
        ("share of z variance from per-gene offsets", offs.var() / Ze.var()),
        ("external z SD, genes never zero", Ze[:, never0].std()), ("SD of per-gene offset, genes never zero", offs[never0].std())],
        columns=["item", "value"])

    # 4. 25 fold refits of the rank pipeline and 5. zero censoring of held-out training samples
    core = {**core_specs(), **ablation_specs()}
    specs = [core[m] for m in ("XDOSENET", "XD_noXIC", "EN", "EN_noXIC")]
    res = run_nested_cv(d, specs, cfg.raw, cache_root(cfg, train), cfg.seed, cfg.n_jobs)
    q = float(zero.mean())
    fr = []
    for f in range(len(res["XDOSENET"])):
        r0 = res["XDOSENET"][f]
        tr, te = np.asarray(r0["train"]), np.asarray(r0["test"])
        p = d.preprocessor().fit(d.X[tr])
        cols = np.asarray(p.genes, dtype=object)[p.columns_]
        Zx = (rank_normal(ext.X[list(cols)].to_numpy(float))[:, p.keep_] - p.mean_) / p.sd_
        raw = d.X[te][:, p.columns_].copy()
        cut = np.quantile(raw, q, axis=1, keepdims=True)
        Zc = (rank_normal(np.where(raw <= cut, 0.0, raw))[:, p.keep_] - p.mean_) / p.sd_
        for s in specs:
            r = res[s.name][f]
            pos = {g: i for i, g in enumerate(np.asarray(p.names_, dtype=object)[_mask(d, s, p.names_)])}
            ix = [pos[g] for g in r["selected"]]
            M = _mask(d, s, p.names_)
            if not ix:
                continue
            pe = r["clf"].predict_proba(Zx[:, M][:, ix])[:, 1]
            pc = r["clf"].predict_proba(Zc[:, M][:, ix])[:, 1]
            fr.append({"model": s.name, "outer_fold": f, **{f"external_{k}": v for k, v in _acc(ye, pe).items()},
                       "heldout_ba": compute(d.y[te], r["p"], 0.5)["balanced_accuracy"],
                       "heldout_ba_censored": compute(d.y[te], pc, 0.5)["balanced_accuracy"],
                       "heldout_spec_censored": compute(d.y[te], pc, 0.5)["specificity"]})
    folds = pd.DataFrame(fr)
    tdir = cfg.out("tables", external, "x").parent
    out = {"scores": scores, "contributions": contrib, "zeros": shift, "fold_refits": folds, "sample_logits": pd.DataFrame(samples)}
    for k, t in out.items():
        t.assign(note="post hoc, descriptive; no model or threshold changed").to_csv(tdir / f"external_shift_{k}.csv", index=False)
    write_manifest(cfg, "calibration-shift", external, sorted(tdir.glob("external_shift_*.csv")), {"reason": REASON})
    return out


def verify_external(cfg: Config, train: str, external: str, refit: bool = False) -> pd.DataFrame:
    """Reproducibility check for a fresh clone: rescore the committed frozen models and compare with the committed
    external table. With refit=True, X-DoseNet and the Elastic Net are also refitted on the training cohort."""
    from ..config import sha256_file
    from .nested_cv import tune_and_fit
    path = cfg.path("results") / "models" / train / f"frozen_for_{external}.joblib"
    rec = json.loads((path.parent / f"E8_LOCK_{external}.json").read_text(encoding="utf-8"))
    if sha256_file(path) != rec["runs"][0]["frozen_sha256"]:
        raise RuntimeError("The frozen model file differs from the one recorded in the lock file.")
    b = joblib.load(path)
    pre, ext = b["preprocessor"], ExpressionDataset.load(cfg.path("processed"), external).included
    Ze = external_matrix(ext, pre)
    ref = pd.read_csv(cfg.path("results") / "tables" / external / "external_metrics.csv").set_index("model")
    rows = []
    for m, mb in b["models"].items():
        got = _acc(ext.y, mb["fitted"].predict_proba(Ze[:, mb["mask"]]))
        rows.append({"model": m, "check": "rescored frozen model",
                     "max_abs_difference": max(abs(got[k] - ref.loc[m, k]) for k in ("roc_auc", "balanced_accuracy", "brier"))})
    if refit:
        d0, _ = build_cv_data(cfg, train)
        d, _ = build_cv_data(cfg, train, rank=True, restrict=shared_genes(d0.genes, ext))
        core = {**core_specs(), **ablation_specs()}
        caches: dict = {}
        for m in ("XDOSENET", "XD_noXIC", "EN", "EN_noXIC"):
            p2, m2, fm, _ = tune_and_fit(d, np.arange(len(d.y)), core[m], cfg.raw, cfg.seed, caches)
            sel = list(p2.names_[m2][fm.columns])
            old = b["models"][m]
            same = sel == list(old["selected"])
            rows.append({"model": m, "check": f"refitted, same genes: {same}",
                         "max_abs_difference": float(np.abs(fm.clf.coef_ - old["fitted"].clf.coef_).max()) if same else np.nan})
    t = pd.DataFrame(rows)
    log.info("External reproducibility check\n%s", t.to_string(index=False))
    if not (t["max_abs_difference"] < 1e-6).all():
        raise RuntimeError("The committed external results were not reproduced; see the table above.")
    return t
