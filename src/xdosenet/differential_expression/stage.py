"""Stage 2 driver: descriptive tables only. No model code reads these files."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..annotation.annotation_provenance import load_annotation
from ..annotation.evidence_scoring import penalty_weights, prioritisation, with_report_class
from ..config import Config, write_manifest
from ..evaluation.data import load_training
from ..logging_config import get_logger
from ..models.xdosenet import SCORE_CATEGORIES
from .limma_runner import LimmaUnavailableError, run_limma
from .welch import welch_table

log = get_logger("de")


def run_de(cfg: Config, name: str) -> dict:
    tdir = cfg.out("tables", name, "x").parent
    fdr = cfg["differential_expression"]["fdr"]
    lin, lg = load_training(cfg, name, "linear"), load_training(cfg, name, "log2")
    y = lin.y
    base = load_annotation(cfg)
    ann = with_report_class(base)
    out: dict = {}
    extra = lin.var[["gene", "map_status"]]
    w_lin = welch_table(lin.X, y, False).join(extra)
    w_log = welch_table(lg.X, y, True).join(extra)
    out["welch_linear_sig"], out["welch_log2_sig"] = int((w_lin["fdr"] < fdr).sum()), int((w_log["fdr"] < fdr).sum())
    log.info("Welch, linear scale (paper): %d of %d probe sets FDR<%.2f; log2 scale: %d", out["welch_linear_sig"],
             len(w_lin), fdr, out["welch_log2_sig"])
    annot_cols = ["chromosome", "par", "category", "evidence_key", "S", "B"]
    for n, t in (("de_welch_linear_probe", w_lin), ("de_welch_log2_probe", w_log)):
        t.join(ann[annot_cols], on="gene").to_csv(tdir / f"{n}.csv")
    # Descriptive gene table: probe with the highest overall mean per gene.
    v = lg.var[lg.var["gene"] != ""].assign(m=lg.X.mean().loc[lambda s: s.index])
    rep = v.sort_values("m", ascending=False, kind="stable").drop_duplicates("gene")
    Xg = lg.X[rep.index].copy()
    Xg.columns = rep["gene"].to_numpy()
    gene = welch_table(Xg, y, True).join(ann[annot_cols + ["confidence", "tissue_relevance"]])
    gene["D_score"] = prioritisation(gene["log2_fold_change"], ann)
    gene["w"] = penalty_weights(gene["S"].fillna(0), gene["B"].fillna(1), cfg["dosage"]["kappa"], cfg["dosage"]["w_min"])
    gene["representative_probe"] = pd.Series(rep.index, index=rep["gene"].to_numpy()).reindex(gene.index)
    gene.to_csv(tdir / "de_welch_log2_gene.csv")
    out["genes_tested"], out["gene_sig"] = len(gene), int((gene["fdr"] < fdr).sum())
    gene.sort_values("D_score", ascending=False).head(200).to_csv(tdir / "dosage_prioritisation_descriptive.csv")
    Z = (Xg - Xg.mean()) / Xg.std(ddof=0).replace(0, np.nan)
    cat = base["category"].reindex(Xg.columns)
    scores = pd.DataFrame({c: Z.loc[:, (cat == c).to_numpy()].mean(axis=1) for c in SCORE_CATEGORIES})
    scores.join(lg.obs["group"]).to_csv(tdir / "dosage_category_scores_descriptive.csv")
    try:
        lp0 = run_limma(cfg, lg.X, y, tdir)
        out["limma_versions"] = lp0.attrs.get("versions", "")
        lp = lp0.join(extra).join(ann[annot_cols], on="gene")
        lp.to_csv(tdir / "de_limma_probe.csv")
        run_limma(cfg, Xg, y, tdir).join(ann[annot_cols]).to_csv(tdir / "de_limma_gene.csv")
        out["limma_probe_sig"] = int((lp["fdr"] < fdr).sum())
        out["limma_status"] = "completed"
        log.info("limma (log2): %d probe sets FDR<%.2f", out["limma_probe_sig"], fdr)
    except LimmaUnavailableError as e:
        out["limma_status"] = f"NOT RUN: {e}"
        log.error("limma was not run: %s", e)
    write_manifest(cfg, "differential-expression", name, sorted(tdir.glob("de_*.csv")), {"result": out})
    return out
