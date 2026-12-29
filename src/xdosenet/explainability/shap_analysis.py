"""Stage 6: held-out and training-fold SHAP, gene rankings, category shares and the paper's all-sample RF SHAP."""
from __future__ import annotations

import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..annotation.annotation_provenance import load_annotation
from ..annotation.evidence_scoring import with_report_class
from ..config import Config, write_manifest
from ..evaluation.baseline import classifiers, make_pipeline
from ..evaluation.data import build_cv_data, load_training
from ..evaluation.nested_cv import data_fingerprint
from ..evaluation.experiments import cache_root
from ..logging_config import get_logger
from ..models.registry import ablation_specs, core_specs
from .feature_attribution import fold_shap

log = get_logger("shap")

EXPLAIN = ("XDOSENET", "EN", "LASSO", "RFE", "LR", "RF", "XGB", "XD_noXIC", "EN_noXIC")


def _load_records(cfg: Config, name: str, spec, d) -> list[dict] | None:
    folder = cache_root(cfg, name) / f"{spec.name}_{data_fingerprint(d, cfg.raw, spec)}"
    files = sorted(folder.glob(f"{spec.name}__fold*.joblib"))
    n = cfg["evaluation"]["outer_splits"] * cfg["evaluation"]["outer_repeats"]
    if len(files) < n:
        return None
    return [joblib.load(f) for f in files[:n]]


def run_explain(cfg: Config, name: str) -> dict:
    tdir = cfg.out("tables", name, "x").parent
    sdir = cfg.out("tables", name, "shap", "x").parent
    d, ds = build_cv_data(cfg, name)
    ann = with_report_class(load_annotation(cfg))
    specs = {**core_specs(), **ablation_specs()}
    summary, missing, rank_tables = {}, [], {}
    for m in EXPLAIN:
        recs = _load_records(cfg, name, specs[m], d)
        if recs is None:
            missing.append(m)
            log.error("SHAP for %s skipped: nested-CV folds are not complete (run 'train'/'ablation' first)", m)
            continue
        rows, per_sample, dep = [], [], []
        for r in recs:
            s = fold_shap(r)
            if s is None:
                continue
            for split, V in (("held_out", s["test"]), ("training", s["train"])):
                for j, g in enumerate(s["names"]):
                    rows.append({"outer_fold": r["outer_fold"], "split": split, "gene": g, "mean_abs_shap": float(np.abs(V[:, j]).mean()),
                                 "mean_shap": float(V[:, j].mean())})
            for i, row in enumerate(s["test_rows"]):
                for j, g in enumerate(s["names"]):
                    per_sample.append({"sample": d.samples[row], "y": int(d.y[row]), "outer_fold": r["outer_fold"], "gene": g,
                                       "shap": float(s["test"][i, j]), "value": float(s["x_test"][i, j])})
        if not rows:
            continue
        R = pd.DataFrame(rows)
        n_folds = len(recs)
        # Genes not selected in a fold contribute zero attribution in that fold.
        rank = (R.groupby(["split", "gene"])["mean_abs_shap"].sum() / n_folds).unstack(0).fillna(0.0)
        rank["folds_present"] = R[R["split"] == "held_out"].groupby("gene")["outer_fold"].nunique()
        rank = rank.sort_values("held_out", ascending=False)
        rank["rank_held_out"] = np.arange(1, len(rank) + 1)
        rank = rank.join(ann[["chromosome", "category", "S"]])
        # Probe set that represented each gene (chosen by training-fold mean) in the folds where it was selected.
        probe = pd.DataFrame([(g, p) for r in recs for g, p in zip(r["selected"], r["representative"])], columns=["gene", "probe"])
        if len(probe):
            rank["representative_probes"] = probe.groupby("gene")["probe"].agg(
                lambda s: ";".join(f"{k} ({v})" for k, v in s.value_counts().items()))
        rank.index.name = "gene"
        rank.to_csv(sdir / f"{m}_gene_ranking.csv")
        R.to_csv(sdir / f"{m}_foldwise.csv", index=False)
        P = pd.DataFrame(per_sample)
        P.to_csv(sdir / f"{m}_per_sample_held_out.csv", index=False)
        P.groupby(["sample", "gene"]).agg(y=("y", "first"), shap=("shap", "mean"), value=("value", "mean")).reset_index() \
            .to_csv(sdir / f"{m}_per_sample_mean.csv", index=False)
        cat = rank["category"].fillna("score/other")
        share = (rank["held_out"].groupby(cat).sum() / rank["held_out"].sum()).rename("share_of_attribution")
        share.to_csv(sdir / f"{m}_category_share.csv")
        rank_tables[m] = rank
        summary[m] = {"top10": list(rank.index[:10]), "category_share": share.round(4).to_dict(), "scale": s["scale"] if s else None}
    _compare_with_de(cfg, name, rank_tables, sdir)
    summary["paper_rf_all_samples"] = _paper_rf_shap(cfg, name, sdir)
    write_manifest(cfg, "explain", name, sorted(sdir.glob("*.csv")), {"summary": summary, "not_explained": missing + ["SVM (KernelSHAP not run)"]})
    return summary


def _compare_with_de(cfg: Config, name: str, ranks: dict, sdir) -> None:
    p = cfg.path("results") / "tables" / name / "de_limma_gene.csv"
    if not p.exists():
        p = cfg.path("results") / "tables" / name / "de_welch_log2_gene.csv"
    if not p.exists():
        log.error("SHAP-DE comparison skipped: run differential-expression first")
        return
    de = pd.read_csv(p, index_col=0)
    de["de_rank"] = de["p_value"].rank(method="first")
    rows = []
    for m, r in ranks.items():
        genes = [g for g in r.index if g in de.index]
        if len(genes) < 3:
            continue
        rho = spearmanr(r.loc[genes, "rank_held_out"], de.loc[genes, "de_rank"]).statistic
        top = set(r.index[:20])
        rows.append({"model": m, "genes_with_attribution": len(genes), "spearman_rank_correlation": rho,
                     "overlap_top20_with_DE_top20": len(top & set(de.sort_values("de_rank").index[:20])),
                     "median_DE_rank_of_SHAP_top20": float(de.loc[[g for g in r.index[:20] if g in de.index], "de_rank"].median())})
    pd.DataFrame(rows).to_csv(sdir / "shap_vs_de.csv", index=False)


def _paper_rf_shap(cfg: Config, name: str, sdir) -> dict:
    """Paper section V-E: RF pipeline fitted on all 36 samples. Descriptive only, not a held-out explanation."""
    import shap
    ds = load_training(cfg, name, "linear")
    pipe = make_pipeline(classifiers(cfg)["RF"], cfg["models"]["baseline"]["k"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(ds.X.to_numpy(), ds.y)
        idx = pipe["variance"].get_support(indices=True)[pipe["select"].get_support(indices=True)]
        Z = pipe[:-1].transform(ds.X.to_numpy())
        V = shap.TreeExplainer(pipe["clf"]).shap_values(Z)
    V = V[1] if isinstance(V, list) else (V[..., 1] if np.ndim(V) == 3 else V)
    probes = ds.X.columns[idx]
    t = pd.DataFrame({"probe": probes, "gene": ds.var.loc[probes, "gene"].to_numpy(), "mean_abs_shap": np.abs(V).mean(0),
                      "impurity_importance": pipe["clf"].feature_importances_}).sort_values("mean_abs_shap", ascending=False)
    t["note"] = "fitted on all samples: descriptive, not an independent test-set explanation"
    t.to_csv(sdir / "paper_rf_all_samples_shap.csv", index=False)
    pd.DataFrame(V, index=ds.X.index, columns=probes).to_csv(sdir / "paper_rf_all_samples_shap_values.csv")
    top = list(t["probe"][:5])
    log.info("All-sample RF SHAP top 5 (paper: 235446_at, 227671_at, 215936_s_at, 36553_at, 221728_x_at): %s", top)
    return {"top5": top, "max_mean_abs": float(t["mean_abs_shap"].max())}
