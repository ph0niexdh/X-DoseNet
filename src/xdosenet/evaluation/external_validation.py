"""E8: freeze once, test once.

Scaling rule (fixed with the study owner before GSE126712 was scored): expression is converted to within-sample
rank-normal scores over the genes measured in both cohorts. Each external sample is processed alone. The class
threshold is 0.5 and is not adapted.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..annotation.annotation_provenance import load_annotation
from ..config import Config, sha256_file, write_manifest
from ..ingestion.dataset_adapter import DataValidationError, ExpressionDataset
from ..logging_config import get_logger
from ..models.registry import ablation_specs, core_specs
from ..preprocessing.transformation import rank_normal
from .data import build_cv_data
from .experiments import cache_root, run_specs
from .metrics import METRICS, bootstrap_ci, compute, paired_bootstrap
from .nested_cv import tune_and_fit

log = get_logger("external")

E8_MODELS = ("LR", "RF", "SVM", "XGB", "LASSO", "RFE", "EN", "XDOSENET")
# Secondary models, declared before the external test: XIST alone nearly determines karyotype (paper, Discussion),
# so the dosage prior is also compared without the X-inactivation-centre transcripts.
E8_SECONDARY = ("EN_noXIC", "XD_noXIC")


def e8_specs() -> dict:
    s = {**core_specs(), **ablation_specs()}
    return {n: s[n] for n in E8_MODELS + E8_SECONDARY}


def shared_genes(train_genes, external: ExpressionDataset) -> set[str]:
    """Gene names only; no external expression value or label is used."""
    return (set(train_genes) & set(external.var["gene"])) - {""}


def freeze(cfg: Config, train: str, external: str, force: bool = False) -> Path:
    """Fit every E8 model on the complete training cohort and write the frozen bundle."""
    path = cfg.out("models", train, f"frozen_for_{external}.joblib")
    lock = cfg.out("models", train, f"E8_LOCK_{external}.json")
    if path.exists() and not force:
        return path
    if lock.exists():
        raise DataValidationError(f"{external} was already scored; the frozen models cannot be refitted ({lock}).")
    if cfg.dataset(external).get("role") != "external_validation":
        raise DataValidationError(f"{external} does not have the role external_validation.")
    ext = ExpressionDataset.load(cfg.path("processed"), external)
    d0, _ = build_cv_data(cfg, train)
    genes = shared_genes(d0.genes, ext)
    d, ds = build_cv_data(cfg, train, rank=True, restrict=genes)
    overlap = set(d.samples) & set(ext.X.index)
    if overlap:
        raise DataValidationError(f"Samples occur in both cohorts: {sorted(overlap)[:3]}")
    log.info("Freezing %d models on %s (%d samples, %d shared genes)", len(E8_MODELS + E8_SECONDARY), train, len(d.y), len(genes))
    bundle: dict = {"train": train, "external": external, "shared_genes": sorted(genes), "models": {},
                    "config_hash": cfg.model_hash(), "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "train_samples": d.samples, "scaling_rule": "within-sample rank-normal over shared genes, then training scaling"}
    caches: dict = {}
    specs = e8_specs()
    with threadpool_limits(4):
        for n in specs:
            pre, m, fm, info = tune_and_fit(d, np.arange(len(d.y)), specs[n], cfg.raw, cfg.seed, caches)
            names = pre.names_[m]
            bundle["models"][n] = {"mask": m, "fitted": fm, "info": info, "selected": list(names[fm.columns])}
            bundle["preprocessor"] = pre
    joblib.dump(bundle, path, compress=3)
    rows = [{"model": n, "gene": g, "coef": c} for n, b in bundle["models"].items()
            for g, c in zip(b["selected"], b["fitted"].clf.coef_[0] if hasattr(b["fitted"].clf, "coef_") and b["fitted"].clf.__class__.__name__ == "LogisticRegression" else [np.nan] * len(b["selected"]))]
    pd.DataFrame(rows).to_csv(cfg.out("tables", train, "frozen_signatures.csv"), index=False)
    write_manifest(cfg, f"freeze-{external}", train, [path], {"n_shared_genes": len(genes),
                   "params": {n: b["info"] for n, b in bundle["models"].items()}})
    return path


def run_bridge(cfg: Config, train: str, external: str) -> dict:
    """Internal nested CV of the E8 (rank-based) pipeline, so internal and external numbers are comparable."""
    ext = ExpressionDataset.load(cfg.path("processed"), external)
    d0, _ = build_cv_data(cfg, train)
    d, _ = build_cv_data(cfg, train, rank=True, restrict=shared_genes(d0.genes, ext))
    return run_specs(cfg, train, e8_specs(), "rank_bridge", False, "EN", d)


def external_matrix(ext: ExpressionDataset, pre) -> np.ndarray:
    """Rank-normal scores in the frozen gene order, scaled with training statistics."""
    all_names = np.asarray(pre.genes, dtype=object)[pre.columns_]
    X = ext.X[list(all_names)].to_numpy(float)
    return (rank_normal(X)[:, pre.keep_] - pre.mean_) / pre.sd_


def validate(cfg: Config, external: str, train: str | None = None, override_reason: str | None = None) -> pd.DataFrame:
    """Score the external cohort once. A lock file blocks repeats unless a reason is recorded."""
    st = cfg.dataset(external)
    if st.get("role") != "external_validation":
        raise DataValidationError(f"{external} has role '{st.get('role')}', not external_validation.")
    train = train or next(n for n, s in cfg.datasets.items() if s.get("role") == "training")
    tdir = cfg.out("tables", external, "x").parent
    lock = cfg.out("models", train, f"E8_LOCK_{external}.json")
    if lock.exists() and not override_reason:
        rec = json.loads(lock.read_text(encoding="utf-8"))
        raise DataValidationError(
            f"{external} was already used for the one-time external test on {rec['runs'][-1]['utc']}. Results: {tdir}. "
            "A repeat is only possible with --override-lock \"<reason>\" and is recorded.")
    path = freeze(cfg, train, external)
    digest = sha256_file(path)
    bundle = joblib.load(path)
    if bundle["config_hash"] != cfg.model_hash():
        raise DataValidationError("Scientific settings changed after freezing; the frozen bundle no longer matches the configuration.")
    rec = json.loads(lock.read_text(encoding="utf-8")) if lock.exists() else {"runs": []}
    rec["runs"].append({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "frozen_sha256": digest,
                        "reason": override_reason or "first and only planned use"})
    lock.write_text(json.dumps(rec, indent=2), encoding="utf-8")   # written before any score is computed

    ext = ExpressionDataset.load(cfg.path("processed"), external).included
    Z = external_matrix(ext, bundle["preprocessor"])
    y = ext.y
    preds, rows = [], []
    for n, b in bundle["models"].items():
        p = b["fitted"].predict_proba(Z[:, b["mask"]])
        thr = b["info"]["threshold"]
        row = {"model": n, "status": "secondary" if n in E8_SECONDARY else "primary", "n_features": len(b["selected"]), **compute(y, p, thr)}
        for q in ("balanced_accuracy", "roc_auc", "mcc"):
            row[f"{q}_ci_low"], row[f"{q}_ci_high"] = bootstrap_ci(y, p, q, cfg["evaluation"]["bootstrap"], cfg.seed, thr)
        rows.append(row)
        preds += [{"model": n, "sample": s, "y": int(t), "p": float(v), "platform": pl}
                  for s, t, v, pl in zip(ext.X.index, y, p, ext.obs["platform"])]
    res, pr = pd.DataFrame(rows), pd.DataFrame(preds)
    res.to_csv(tdir / "external_metrics.csv", index=False)
    pr.to_csv(tdir / "external_predictions.csv", index=False)
    P = pr.pivot(index="sample", columns="model", values="p").reindex(ext.X.index)
    cmp_ = [{"model": "XDOSENET", "reference": m, "metric": q,
             **paired_bootstrap(y, P["XDOSENET"].to_numpy(), P[m].to_numpy(), q, cfg["evaluation"]["bootstrap"], cfg.seed)}
            for m in P.columns if m != "XDOSENET" for q in ("balanced_accuracy", "roc_auc", "mcc", "brier")]
    pd.DataFrame(cmp_).to_csv(tdir / "external_comparison.csv", index=False)
    _signature_direction(cfg, bundle, ext, y, tdir)
    log.info("External validation on %s\n%s", external, res[["model", "n_features", "accuracy", "balanced_accuracy", "recall", "specificity", "roc_auc", "pr_auc", "mcc"]].round(3).to_string(index=False))
    write_manifest(cfg, "validate", external, sorted(tdir.glob("external_*.csv")),
                   {"trained_on": train, "frozen_sha256": digest, "runs": rec["runs"], "n_TS": int(y.sum()), "n_control": int((1 - y).sum()),
                    "metrics": res.set_index("model")[METRICS].round(5).to_dict(orient="index")})
    return res


def shift_diagnostics(cfg: Config, external: str, train: str) -> pd.DataFrame | None:
    """Post-hoc, descriptive: why the frozen 0.5 threshold did or did not transfer. Changes no model or result."""
    path = cfg.path("results") / "models" / train / f"frozen_for_{external}.joblib"
    if not (path.exists() and (cfg.path("results") / "models" / train / f"E8_LOCK_{external}.json").exists()):
        return None
    b = joblib.load(path)
    ext = ExpressionDataset.load(cfg.path("processed"), external).included
    pre, y = b["preprocessor"], ext.y
    Z = external_matrix(ext, pre)
    genes = list(np.asarray(pre.genes, dtype=object)[pre.columns_])
    rows = [{"model": "(all genes)", "item": "external z-score SD (training = 1)", "value": float(Z.std())},
            {"model": "(all genes)", "item": "fraction of external values with |z| > 3", "value": float((np.abs(Z) > 3).mean())},
            {"model": "(all genes)", "item": "fraction of external genes with TPM = 0 per sample (tied lowest rank)",
             "value": float((ext.X[genes] == 0).to_numpy().mean())}]
    for n, m in b["models"].items():
        fm = m["fitted"]
        if fm.clf is None:
            continue
        p = np.clip(fm.predict_proba(Z[:, m["mask"]]), 1e-12, 1 - 1e-12)
        lg = np.log(p / (1 - p))
        rows += [{"model": n, "item": "mean logit, external controls", "value": float(lg[y == 0].mean())},
                 {"model": n, "item": "mean logit, external TS", "value": float(lg[y == 1].mean())},
                 {"model": n, "item": "fraction of external controls with P(TS) >= 0.5", "value": float((p[y == 0] >= 0.5).mean())}]
    out = pd.DataFrame(rows)
    out["note"] = "post-hoc description after the one-time test; no threshold or model was changed"
    out.to_csv(cfg.out("tables", external, "external_shift_diagnostics.csv"), index=False)
    return out


def _signature_direction(cfg, bundle, ext, y, tdir) -> None:
    """Do the frozen X-DoseNet and Elastic Net genes change in the same direction externally? (after the test)"""
    ann = load_annotation(cfg)
    L = np.log2(ext.X + 1)
    rows = []
    for n in ("EN", "XDOSENET", "EN_noXIC", "XD_noXIC"):
        b = bundle["models"][n]
        if b["fitted"].clf is None:
            continue
        for g, c in zip(b["selected"], b["fitted"].clf.coef_[0][: len(b["selected"])]):
            lfc = float(L.loc[y == 1, g].mean() - L.loc[y == 0, g].mean())
            rows.append({"model": n, "gene": g, "coef": c, "external_log2fc": lfc, "same_direction": bool(np.sign(c) == np.sign(lfc)),
                         "external_mean_log2_tpm": float(L[g].mean()), "chromosome": ann["chromosome"].get(g), "category": ann["category"].get(g)})
    pd.DataFrame(rows).to_csv(tdir / "external_signature_direction.csv", index=False)
