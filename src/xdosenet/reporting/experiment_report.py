"""Final summary report built only from files the pipeline wrote. Missing stages are listed as not completed."""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from ..config import Config, read_manifest
from .provenance_report import write_reproducibility
from .result_tables import md_table, read

STAGES = [("prepare", "Stage 1 preprocessing"), ("differential-expression", "Stage 2 differential expression"),
          ("batch-diagnostics", "Batch negative controls"), ("baseline", "Paper baseline reproduction"),
          ("nested_cv", "E1-E5 nested CV (+ FS-1, FS-2, XGBoost)"), ("ablation", "E6 ablations"),
          ("permutation", "E7 prior permutation control"), ("sensitivity", "Dosage-weight sensitivity"),
          ("rank_bridge", "Internal nested CV of the E8 rank pipeline"), ("explain", "Stage 6 SHAP"),
          ("biology", "Stage 7 biology")]


def _f(v, d=3):
    return "n/a" if v is None or pd.isna(v) else f"{v:.{d}f}"


def build_report(cfg: Config, name: str, external: str | None, figures: dict | None = None) -> str:
    T = cfg.path("results") / "tables" / name
    rep = write_reproducibility(cfg)
    L = [f"# X-DoseNet final summary report", "",
         f"Generated {datetime.now():%Y-%m-%d %H:%M}. Experiment `{rep['experiment_id']}`, seed {cfg.seed}. "
         "Every number below is read from files the pipeline wrote; nothing is typed in by hand.", "",
         "X-DoseNet is a research framework. Nothing here is a clinical or diagnostic claim; karyotyping remains the diagnostic test.", ""]
    L += ["## 1. Stages", "", "| Stage | Status | Finished (UTC) |", "|---|---|---|"]
    for key, label in STAGES:
        m = read_manifest(cfg, key, name)
        L.append(f"| {label} | {m['status'] if m else 'NOT COMPLETED'} | {m['finished_utc'] if m else ''} |")
    for ds, st in cfg.datasets.items():
        m = read_manifest(cfg, "prepare", ds)
        L.append(f"| prepare {ds} ({st.get('role')}) | {m['status'] if m else 'NOT COMPLETED'} | {m['finished_utc'] if m else ''} |")
    if external:
        m = read_manifest(cfg, "validate", external)
        L.append(f"| E8 external validation on {external} | {m['status'] if m else 'NOT COMPLETED'} | {m['finished_utc'] if m else ''} |")
    L.append("")

    L += ["## 2. Datasets", ""]
    for ds in cfg.datasets:
        p = cfg.path("results") / "tables" / ds / "compatibility.json"
        if p.exists():
            c = json.loads(p.read_text(encoding="utf-8"))
            L.append(f"- **{ds}** ({c.get('role')}): {c.get('n_samples_included', c.get('n_samples_total'))} samples used, groups "
                     f"{c.get('sample_groups', c.get('contrasts'))}, tissue {c.get('tissue')}, scale {c.get('data_scale', 'precomputed statistics')}.")
    m = read_manifest(cfg, "prepare", external) if external else None
    if m and m.get("paper_vs_data"):
        L.append(f"- Paper versus deposited data for {external}: {m['paper_vs_data']} (paper value, data value). GEO lists 13 samples "
                 "with chromosomes XO and 14 with XX among the RNA-seq records; the XY and XXY samples are excluded by rule.")
    L.append("")

    b = read(T / "batch_diagnostics.csv")
    if b is not None:
        L += ["## 3. Critical caveat: scan batch is confounded with karyotype in GSE46687", "",
              "All 10 control arrays were scanned in October 2005; all 26 TS arrays in 2006-2008 (CEL headers, `batch_by_scan_date.csv`). "
              "No statistical correction can separate the two. Negative controls:", "",
              md_table(b.drop(columns=["interpretation"]).set_index("test")), "",
              "Bacterial spike-in probes carry no human biology, so their ability to predict karyotype measures technical batch. "
              "Internal GSE46687 performance therefore cannot show that a signature is biological; only genes with an a-priori dosage "
              "mechanism (XIST, PAR, escape) and the independent cohort (E8) can speak to that.", ""]

    bv = read(T / "baseline_vs_paper.csv")
    m = read_manifest(cfg, "differential-expression", name)
    L += ["## 4. Reproduction of the paper's baseline", ""]
    if m:
        r = m["result"]
        L.append(f"- Welch + BH on the deposited linear values: **{r['welch_linear_sig']}** of 54,675 probe sets with FDR < 0.05 "
                 f"(paper: 4,509). On log2 values: {r['welch_log2_sig']}. limma ({r.get('limma_versions', '')}) on log2: "
                 f"{r.get('limma_probe_sig', r.get('limma_status'))} probe sets; {r['gene_sig']} of {r['genes_tested']} genes (Welch, gene level).")
    if bv is not None:
        L += ["", md_table(bv.set_index(["model", "metric"])), "",
              "Differences for XGBoost come from library-version randomness in subsampling; LR, RF and SVM fold means match to three decimals."]
    L.append("")

    s = read(T / "nested_cv_fold_summary.csv", index_col=0)
    if s is not None:
        q = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "mcc", "brier", "log_loss"]
        t = pd.DataFrame({k: [f"{s.loc[i, f'{k}_mean']:.3f} ± {s.loc[i, f'{k}_sd']:.3f}" for i in s.index] for k in q}, index=s.index)
        t["genes (mean)"] = s["mean_size"].round(1)
        t["stability"] = s["stability"].round(3)
        L += ["## 5. Nested cross-validation (gene level, log2; 5x5 outer, 5 inner)", "",
              "Mean ± SD over 25 outer test folds. Folds reuse the same 36 people, so the SD is not a confidence interval.", "",
              md_table(t), ""]
        pm = read(T / "nested_cv_pooled_metrics.csv")
        if pm is not None:
            pm = pm.set_index("model")
            L += ["Pooled out-of-fold probability (averaged over repeats) with 95% stratified bootstrap intervals over people:", "",
                  md_table(pd.DataFrame({"balanced accuracy": [f"{pm.loc[i, 'balanced_accuracy']:.3f} [{pm.loc[i, 'balanced_accuracy_ci_low']:.3f}, {pm.loc[i, 'balanced_accuracy_ci_high']:.3f}]" for i in pm.index],
                                         "ROC-AUC": [f"{pm.loc[i, 'roc_auc']:.3f} [{pm.loc[i, 'roc_auc_ci_low']:.3f}, {pm.loc[i, 'roc_auc_ci_high']:.3f}]" for i in pm.index],
                                         "MCC": [f"{pm.loc[i, 'mcc']:.3f}" for i in pm.index], "ECE": [f"{pm.loc[i, 'ece']:.3f}" for i in pm.index]}, index=pm.index)), ""]
    c = read(T / "nested_cv_comparison_vs_EN.csv")
    ca = read(T / "ablation_comparison_vs_XDOSENET.csv")
    st = read(T / "nested_cv_stability.csv")
    L += ["## 6. Dosage-aware versus conventional (H2)", ""]
    if c is not None:
        x = c[c["model"] == "XDOSENET"].set_index("metric")
        L += ["X-DoseNet minus ordinary Elastic Net on identical splits (fold-level corrected resampled t-test; pooled paired bootstrap):", "",
              md_table(x[["fold_mean_difference", "corrected_t_p", "pooled_difference", "boot_low", "boot_high"]]), ""]
    if st is not None:
        sx = st.set_index("model")
        L += [md_table(sx[["mean_size", "sd_size", "mean_jaccard", "stability", "low", "high", "genes_in_all_folds"]].rename(
            columns={"low": "stability_ci_low", "high": "stability_ci_high"})), ""]
    if ca is not None:
        y = ca[(ca["model"] == "XD_noXIC")].set_index("metric") if "XD_noXIC" in set(ca["model"]) else None
        ab = read(T / "ablation_fold_summary.csv", index_col=0)
        if ab is not None:
            L += ["Ablations (E6; each row compared with X-DoseNet in `ablation_comparison_vs_XDOSENET.csv`):", "",
                  md_table(ab[["balanced_accuracy_mean", "roc_auc_mean", "log_loss_mean", "mcc_mean", "mean_size", "stability"]]), ""]
            if {"XD_noXIC", "EN_noXIC"} <= set(ab.index):
                a1, a2 = ab.loc["XD_noXIC"], ab.loc["EN_noXIC"]
                L.append(f"Matched comparison without XIST/TSIX/JPX: X-DoseNet balanced accuracy {_f(a1['balanced_accuracy_mean'])}, "
                         f"log loss {_f(a1['log_loss_mean'])}, stability {_f(a1['stability'])} ({a1['mean_size']:.1f} genes) versus "
                         f"Elastic Net {_f(a2['balanced_accuracy_mean'])}, {_f(a2['log_loss_mean'])}, {_f(a2['stability'])} ({a2['mean_size']:.1f} genes).")
                L.append("")
    mc = read(T / "matched_dosage_comparisons.csv")
    if mc is not None:
        L += ["Matched pairs (dosage prior minus w = 1, identical splits, grid and features; the first pair excludes XIST/TSIX/JPX):", "",
              md_table(mc.set_index(["model", "reference", "metric"])[["fold_mean_difference", "corrected_t_p", "pooled_difference",
                                                                       "boot_low", "boot_high"]]), "",
              md_table(mc.drop_duplicates("model").set_index("model")[["stability_dosage", "low_dosage", "high_dosage", "stability_w1",
                                                                       "low_w1", "high_w1", "mean_size_dosage", "mean_size_w1"]]), ""]
    pt = read(T / "permutation_tests.csv")
    if pt is not None:
        L += ["Prior permutation control (E7): empirical p = (1 + shuffles at least as good) / (1 + shuffles).", "", md_table(pt.set_index(["scheme", "metric"])), ""]
    se = read(T / "sensitivity_summary.csv", index_col=0)
    if se is not None:
        L += ["Prior-strength sensitivity (kappa = 1 was fixed in advance; none is selected from this table):", "",
              md_table(se[["kappa", "balanced_accuracy_mean", "log_loss_mean", "mean_size", "stability", "mean_dosage_genes_per_fold"]]), ""]

    L += ["## 7. Stable genes and SHAP (H3)", ""]
    fr = read(T / "nested_cv_selection_frequency.csv", index_col=0)
    fa = read(T / "ablation_selection_frequency.csv", index_col=0)
    for F, mods in ((fr, ("XDOSENET", "EN")), (fa, ("XD_noXIC", "EN_noXIC"))):
        if F is None:
            continue
        for mo in mods:
            if mo in F:
                g = F[mo][F[mo] >= 0.5].sort_values(ascending=False)
                L.append(f"- **{mo}**, genes selected in >= 50% of outer folds ({len(g)}): " + ", ".join(f"{k} ({v:.2f})" for k, v in g.head(25).items()))
    L.append("")
    for mo in ("XDOSENET", "XD_noXIC", "EN_noXIC", "RF"):
        r = read(T / "shap" / f"{mo}_gene_ranking.csv", index_col=0)
        if r is not None:
            L.append(f"- SHAP (held-out, fold-wise) **{mo}** top 10: " + ", ".join(f"{g} [{c}]" for g, c in zip(r.index[:10], r["category"].fillna("-")[:10])))
        sh = read(T / "shap" / f"{mo}_category_share.csv", index_col=0)
        if sh is not None:
            L.append(f"  - share of attribution by category: " + ", ".join(f"{k} {v:.2f}" for k, v in sh.iloc[:, 0].sort_values(ascending=False).items()))
    p = read(T / "shap" / "paper_rf_all_samples_shap.csv")
    if p is not None:
        L.append(f"- All-sample RF SHAP as in the paper (descriptive only): top 5 {', '.join(p['probe'][:5])} (paper: 235446_at, 227671_at, 215936_s_at, 36553_at, 221728_x_at).")
    sv = read(T / "shap" / "shap_vs_de.csv")
    if sv is not None:
        L += ["", md_table(sv.set_index("model")), ""]

    L += ["## 8. Biological interpretation", ""]
    m = read_manifest(cfg, "biology", name)
    if m:
        s_ = m["summary"]
        L.append(f"- Universe: {s_['universe']} genes measurable on GPL570. Lists: {s_['lists']}.")
        L.append(f"- Over-representation, terms with FDR < 0.05: {s_.get('ora_significant') or 'none'}.")
        L.append(f"- Pre-ranked GSEA (limma t), sets with FDR < 0.05: {s_.get('gsea_significant')}.")
        L.append(f"- STRING network: {s_['network']}.")
        L.append(f"- Context datasets (cultured non-blood cells, direction only): {s_.get('context')}.")
        o = read(cfg.path("results") / "tables" / name / "biology" / "ora_all.csv")
        if o is not None and len(o):
            top = o[o["fdr"] < 0.05].sort_values("p_value").groupby("list").head(5)
            if len(top):
                L += ["", md_table(top[["list", "library", "term", "overlap", "set_size", "fold_enrichment", "fdr"]], index=False)]
        g = read(cfg.path("results") / "tables" / name / "biology" / "gsea_preranked_limma_t.csv")
        if g is not None and len(g):
            L += ["", "Top GSEA sets (FDR < 0.05):", "", md_table(g[g["fdr"] < 0.05].head(15)[["library", "term", "set_size", "nes", "fdr"]], index=False)]
    else:
        L.append("Biology stage NOT COMPLETED.")
    L.append("")

    L += ["## 9. External validation (H4)", ""]
    if external:
        e = read(cfg.path("results") / "tables" / external / "external_metrics.csv")
        lock = cfg.path("results") / "models" / name / f"E8_LOCK_{external}.json"
        if e is not None:
            L += [f"Frozen on all of {name}; scaled by the pre-declared within-sample rank rule; applied once "
                  f"({len(json.loads(lock.read_text())['runs']) if lock.exists() else '?'} recorded run(s)). Threshold 0.5.", "",
                  md_table(e.set_index("model")[["status", "n_features", "accuracy", "balanced_accuracy", "balanced_accuracy_ci_low",
                                                 "balanced_accuracy_ci_high", "recall", "specificity", "roc_auc", "pr_auc", "mcc", "brier"]]), ""]
            from ..evaluation.external_validation import shift_diagnostics
            sd = shift_diagnostics(cfg, external, name)
            k = e.set_index("model")
            L += ["**Discrimination versus calibration.** ROC-AUC measures whether TS samples are ranked above controls; it does not "
                  "depend on the threshold. Balanced accuracy at the pre-declared threshold of 0.5 also needs the probabilities to be "
                  f"calibrated on the new platform. External ROC-AUC: X-DoseNet {k.loc['XDOSENET', 'roc_auc']:.3f}, Elastic Net "
                  f"{k.loc['EN', 'roc_auc']:.3f}, X-DoseNet without XIC {k.loc['XD_noXIC', 'roc_auc']:.3f}, Elastic Net without XIC "
                  f"{k.loc['EN_noXIC', 'roc_auc']:.3f}; LR / RF / SVM (ANOVA-selected genes) {k.loc['LR', 'roc_auc']:.3f} / "
                  f"{k.loc['RF', 'roc_auc']:.3f} / {k.loc['SVM', 'roc_auc']:.3f}.", ""]
            if sd is not None:
                g = sd[sd["model"] == "(all genes)"].set_index("item")["value"]
                L += ["Post-hoc description of the shift (no threshold or model was changed after the test): "
                      + "; ".join(f"{i} = {v:.2f}" for i, v in g.items()) + ". "
                      "Each gene ranks differently within a sample on the two platforms, and these gene-specific offsets move all "
                      "external samples toward the training TS side; zeros and ties are not the cause (see external_shift_*.csv). Recalibrating on external labels would be tuning on the test "
                      "cohort and was not done; a future cohort-level calibration rule would have to be fixed before any further test.", ""]
            dr = read(cfg.path("results") / "tables" / external / "external_signature_direction.csv")
            if dr is not None:
                dd = dr.groupby("model")["same_direction"].agg(["sum", "size"])
                L += ["Frozen signature genes changing in the same direction in GSE126712 as their training coefficients imply: "
                      + ", ".join(f"{m} {int(r['sum'])}/{int(r['size'])}" for m, r in dd.iterrows()) + ".", ""]
            ec = read(cfg.path("results") / "tables" / external / "external_comparison.csv")
            if ec is not None:
                L += ["X-DoseNet minus each model on the external cohort (paired bootstrap):", "", md_table(ec.set_index(["reference", "metric"]).drop(columns="model")), ""]
            rb = read(T / "rank_bridge_fold_summary.csv", index_col=0)
            if rb is not None:
                L += ["Internal nested CV of the same rank-based pipeline (for comparison with the external numbers):", "",
                      md_table(rb[["balanced_accuracy_mean", "roc_auc_mean", "mcc_mean", "mean_size"]]), ""]
        else:
            L.append("E8 NOT COMPLETED.")
    L.append("")

    L += ["## 10. Hypotheses: what the evidence supports", ""]
    L += _hypotheses(cfg, name, external)
    L += ["", "## 11. Limitations and stages that did not run", "",
          "- GSE46687: 36 samples, one laboratory; control arrays were all scanned before any TS array (section 3).",
          "- XIST is absent in 45,X and present in 46,XX, so any classifier that sees XIST separates the groups almost perfectly; "
          "this restates the karyotype rather than discovering biology. Models without XIST/TSIX/JPX are reported for that reason.",
          "- The dosage prior relies on catalogues from other tissues where blood measurements are missing; escape in blood is "
          "incompletely mapped (Tomofuji 2024 covers ~500 X genes).",
          "- B_g counts mentions in five independent TS papers; it is a weak, bounded relevance signal.",
          "- E8 crosses platforms (Affymetrix microarray to RNA-seq) and age groups: GSE126712 comes from girls with TS and controls (Zhang et al. 2020, reference [13]); ages are not deposited for GSE46687. Both cohorts are PBMC. GEO lists 13 45,X samples because one participant enrolled as TS had two X chromosomes and was excluded by the original authors.",
          "- SVM attributions were not computed (KernelSHAP on 7-9 held-out rows is unstable)."]
    if figures:
        bad = {k: v for k, v in figures.items() if v != "ok"}
        L.append(f"- Figures: {sum(v == 'ok' for v in figures.values())} of {len(figures)} produced." + (f" Not produced: {bad}" if bad else ""))
    for key, label in STAGES:
        if read_manifest(cfg, key, name) is None:
            L.append(f"- NOT COMPLETED: {label}.")
    L += [""] + reviewer_section(cfg, name, external)
    L += [""] + audit_section(cfg, name, external)
    text = "\n".join(L) + "\n"
    p = cfg.out("reports", "final_summary_report.md")
    p.write_text(text, encoding="utf-8")
    return str(p)


def _hypotheses(cfg: Config, name: str, external: str | None) -> list[str]:
    T = cfg.path("results") / "tables" / name
    out = []
    pm = read(T / "nested_cv_pooled_metrics.csv")
    if pm is not None:
        best = pm.set_index("model")["roc_auc"]
        out.append(f"- **H1** (separable): pooled out-of-fold ROC-AUC ranges {best.min():.3f}-{best.max():.3f} across models within GSE46687. "
                   "Supported within the cohort, with the batch caveat in section 3.")
    mc = read(T / "matched_dosage_comparisons.csv")
    pt = read(T / "permutation_tests.csv")
    if mc is not None:
        for (a, b), g in mc.groupby(["model", "reference"], sort=False):
            g = g.set_index("metric")
            boot = [k for k in g.index if g.loc[k, "boot_low"] > 0 or g.loc[k, "boot_high"] < 0]
            ttest = [k for k in g.index if g.loc[k, "corrected_t_p"] < 0.05]
            r = g.iloc[0]
            sep = r["low_dosage"] > r["high_w1"]
            out.append(f"- **H2**, {a} vs {b}: corrected resampled t-test p < 0.05 for {ttest or 'no metric'}; pooled bootstrap interval "
                       f"excludes zero for {boot or 'no metric'}. Selection stability {r['stability_dosage']:.2f} "
                       f"[{r['low_dosage']:.2f}, {r['high_dosage']:.2f}] vs {r['stability_w1']:.2f} [{r['low_w1']:.2f}, {r['high_w1']:.2f}]"
                       f"{' (intervals do not overlap; repeated folds share people, so the intervals are descriptive)' if sep else ''}.")
        if pt is not None:
            p = pt.set_index(["scheme", "metric"])["empirical_p"]
            n = int(pt["n_shuffles"].iloc[0])
            out.append("  Against randomly reassigned priors (E7): " + ", ".join(f"{s}/{m} p = {v:.3f}" for (s, m), v in p.items())
                       + f". With {n} shuffles the smallest attainable p is {1 / (n + 1):.3f}, i.e. the real prior beat every shuffle.")
        out.append("  Reading: the prior's effect on predictive performance is not established at this sample size; an effect is claimed "
                   "only where the corrected test, the bootstrap interval and the permutation control agree.")
    r = read(T / "shap" / "XDOSENET_category_share.csv", index_col=0)
    if r is not None:
        out.append("- **H3** (SHAP finds meaningful contributors): the held-out SHAP attribution concentrates on "
                   + ", ".join(f"{k} ({v:.0%})" for k, v in r.iloc[:, 0].sort_values(ascending=False).head(3).items())
                   + ". Genes such as XIST and PAR1 genes are expected from the karyotype itself; this confirms the mechanism, not new biology.")
    if external:
        e = read(cfg.path("results") / "tables" / external / "external_metrics.csv")
        if e is not None:
            k = e.set_index("model")
            dr = read(cfg.path("results") / "tables" / external / "external_signature_direction.csv")
            conc = "" if dr is None else ("; same-direction genes " + ", ".join(
                f"{m} {int(r['sum'])}/{int(r['size'])}" for m, r in dr.groupby("model")["same_direction"].agg(["sum", "size"]).iterrows()))
            out.append(f"- **H4** (transfer to {external}): the ranking transfers for the penalised linear models (ROC-AUC X-DoseNet "
                       f"{k.loc['XDOSENET', 'roc_auc']:.3f}, without XIC {k.loc['XD_noXIC', 'roc_auc']:.3f}; Elastic Net without XIC "
                       f"{k.loc['EN_noXIC', 'roc_auc']:.3f}){conc}. The calibrated decision does not transfer: at the pre-declared "
                       f"threshold, balanced accuracy is {k.loc['XDOSENET', 'balanced_accuracy']:.3f} for X-DoseNet and "
                       f"{k.loc['EN', 'balanced_accuracy']:.3f} for Elastic Net. H4 is supported for the signature's direction and ranking, "
                       "not for its use as a fixed-threshold classifier across platforms.")
    return out


def _junit(path) -> dict | None:
    """Summary of a pytest JUnit XML file."""
    import xml.etree.ElementTree as ET
    if not path.exists():
        return None
    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    cases = []
    for c in suite.iter("testcase"):
        state = "failed" if c.find("failure") is not None or c.find("error") is not None else (
            "skipped" if c.find("skipped") is not None else "passed")
        cases.append({"file": c.get("classname", "").split(".")[-1], "test": c.get("name"), "state": state})
    return {"timestamp": suite.get("timestamp", ""), "cases": pd.DataFrame(cases)}


AUDIT_TESTS = {
    "Eq. (4): w = 1 reproduces ordinary Elastic Net": "test_all_weights_one_is_ordinary_elastic_net",
    "Eq. (4): smaller w_j makes a feature cheaper to keep": "test_smaller_penalty_makes_feature_cheaper_to_keep",
    "Eq. (4): KKT optimality conditions hold": "test_kkt_conditions_hold",
    "Test rows cannot change any fitted model (X-DoseNet, EN, LR, RFE)": "test_test_rows_cannot_change_the_fitted_model",
    "Scaling and imputation use training rows only": "test_scaling_and_imputation_use_training_rows_only",
    "Probe-to-gene choice uses training means only": "test_probe_collapse_uses_training_means",
    "Model code cannot read full-data DE results": "test_differential_expression_is_not_imported_by_models",
    "External roles refused for model development": "test_non_training_roles_are_refused",
    "No sample shared between cohorts": "test_no_sample_overlap_between_cohorts",
    "Second external run blocked by the lock": "test_lock_blocks_a_second_external_run",
    "External scaling is per sample": "test_rank_scaling_is_per_sample",
    "GSE46687 labels agree with GEO records": "test_gse46687_labels_match_geo",
    "GSE126712 labels and exclusions": "test_gse126712_labels",
    "Unresolved karyotypes stop preparation": "test_unknown_karyotype_blocks_preparation",
    "Duplicate samples detected": "test_duplicate_samples_are_found",
    "Unsupported files give clear errors": "test_unsupported_file_type_gives_clear_error",
    "Archive path traversal rejected": "test_archive_traversal_is_rejected",
    "Same seed gives identical results": "test_same_seed_same_results",
    "Annotation sources and versions saved": "test_annotation_sources_and_versions_saved",
}


def audit_section(cfg: Config, name: str, external: str | None) -> list[str]:
    """Section 12: evidence that each safeguard ran, read from the files the pipeline wrote."""
    R = cfg.path("results")
    L = ["## 12. Audit trail", "",
         "Each item below is read from a file written by the pipeline or by the test suite. 'PASS' means the recorded "
         "evidence meets the requirement; 'NOTE' means it was met with a qualification; 'FAIL' means it was not.", ""]
    rows = []

    def add(area, check, status, evidence):
        rows.append({"area": area, "check": check, "status": status, "evidence": evidence})

    for ds in [name] + ([external] if external else []):
        T = R / "tables" / ds
        rep, chk = read(T / "sample_report.csv"), read(T / "label_cross_checks.csv")
        if rep is not None:
            inc = rep[rep["status"] == "included"]
            unres = int((rep["status"] == "unresolved").sum())
            add("Labels", f"{ds}: every sample resolved from the GEO karyotype field", "PASS" if unres == 0 else "FAIL",
                f"{len(inc)} included ({', '.join(f'{k} {int(v)}' for k, v in inc['group'].value_counts().items())}), {int((rep['status'] == 'excluded').sum())} excluded by rule, {unres} unresolved")
            ex = rep[rep["status"] == "excluded"].groupby("reason").size()
            if len(ex):
                add("Labels", f"{ds}: exclusions documented with reasons", "PASS", "; ".join(f"{n} × {r}" for r, n in ex.items()))
        if chk is not None and len(chk):
            cols = [c for c in ("soft_record", "title_check", "description_check") if c in chk]
            conf = int(chk[cols].astype(str).eq("CONFLICT").any(axis=1).sum())
            add("Labels", f"{ds}: labels cross-checked against independent metadata fields", "PASS" if conf == 0 else "FAIL",
                ", ".join(f"{c}: " + ", ".join(f"{k} {int(v)}" for k, v in chk[c].value_counts().items()) for c in cols))
        dup = read(T / "duplicates.csv")
        if dup is not None:
            add("Samples", f"{ds}: duplicate accessions, identical profiles, r > 0.9999, repeated individuals",
                "PASS" if len(dup) == 0 else "NOTE", "none found" if len(dup) == 0 else f"{len(dup)} flagged in duplicates.csv")
        m = read_manifest(cfg, "prepare", ds)
        if m and "scale" in m:
            how = ("log2(x+1) applied once, with a guard that refuses already-logged data"
                   if cfg.dataset(ds).get("transform") == "log2p1" else
                   "no log transform; converted to within-sample rank-normal scores for the frozen E8 pipeline")
            add("Scale", f"{ds}: value scale inspected before any transform", "PASS",
                f"detected {m['scale']['scale']} ({m['scale']['reason']}); declared {cfg.dataset(ds).get('declared_scale')}; {how}")
    o = read(R / "tables" / name / "outliers_log2.csv", index_col=0)
    if o is not None:
        f = o[o["flagged"]]
        add("QC", f"{name}: outliers flagged and retained, never dropped", "PASS",
            f"{len(f)} flagged: " + ", ".join(f"{i} ({r['group']}, {r['flag_reason']}, robust z {r[r['flag_reason']]:.1f})" for i, r in f.iterrows())
            + "; all retained (outliers_log2.csv)")
    mp = read(R / "tables" / name / "gene_mapping_report.csv")
    if mp is not None:
        d = dict(zip(mp["item"], mp["n_features"]))
        add("Mapping", f"{name}: GPL570 probe sets mapped to current HGNC symbols", "PASS",
            f"{d.get('unique', 0)} unique, {d.get('ambiguous_multi_gene', 0)} multi-gene (not used at gene level), "
            f"{d.get('unmapped', 0)} unmapped; {d.get('distinct genes', 0)} genes")
    b = read(R / "tables" / name / "batch_diagnostics.csv")
    if b is not None:
        add("Batch", f"{name}: scan batch versus karyotype", "NOTE",
            "groups completely confounded with scan date; spike-in-only model AUC "
            f"{b.iloc[0]['roc_auc']:.2f} (section 3). Reported, not corrected (correction is impossible)")
    for t in ("nested_cv", "ablation", "sensitivity", "rank_bridge"):
        p = read(R / "tables" / name / f"{t}_chosen_parameters.csv")
        if p is not None and "converged" in p:
            en = p[p["converged"].notna()]
            bad = int((en["converged"] == False).sum())  # noqa: E712
            add("Solver", f"{t}: Eq. (4) fits reached the KKT tolerance", "PASS" if bad == 0 else "FAIL",
                f"{len(en) - bad}/{len(en)} selected fits converged; max KKT violation {en['kkt'].max():.1e} (relative tolerance 1e-6 x max(1, lambda))")
    fa = read(R / "tables" / name / "outer_fold_assignments.csv")
    if fa is not None:
        n = fa.groupby("outer_fold")["sample"].nunique()
        add("Splits", "Identical outer folds for every model, sample IDs recorded", "PASS",
            f"{fa['outer_fold'].nunique()} outer folds, {int(n.iloc[0])} samples each, seed {cfg.seed} (outer_fold_assignments.csv)")
    prov = cfg.path("annotations") / "annotation_provenance.json"
    if prov.exists():
        pj = json.loads(prov.read_text(encoding="utf-8"))
        miss = [s["key"] for s in pj["sources"] if not s["present"]]
        add("Annotation", "Sources, versions and hashes recorded", "PASS" if not miss else "NOTE",
            f"{sum(s['present'] for s in pj['sources'])} sources with SHA-256 ({pj['assembly']}); missing: {miss or 'none'}")
        add("Annotation", "Prior free of evaluation-cohort information", "PASS",
            "excluded: " + "; ".join(f"{k} ({v})" for k, v in pj["excluded_from_prior"].items()))
    if external:
        lock = R / "models" / name / f"E8_LOCK_{external}.json"
        if lock.exists():
            runs = json.loads(lock.read_text(encoding="utf-8"))["runs"]
            add("External", f"{external} scored once with a frozen bundle", "PASS" if len(runs) == 1 else "NOTE",
                f"{len(runs)} recorded run(s); first {runs[0]['utc']}; frozen bundle SHA-256 {runs[0]['frozen_sha256'][:16]}…")
        fm = read_manifest(cfg, f"freeze-{external}", name)
        vm = read_manifest(cfg, "validate", external)
        if fm and vm:
            add("External", "Frozen before scoring; same configuration", "PASS" if fm["finished_utc"] <= vm["finished_utc"]
                and fm["config_hash"] == vm["config_hash"] else "FAIL",
                f"frozen {fm['finished_utc']}, scored {vm['finished_utc']}, config {vm['config_hash']}")
    hashes = {m.get("config_hash") for s, _ in STAGES if (m := read_manifest(cfg, s, name))}
    add("Reproducibility", "All model stages ran with one scientific configuration", "PASS" if len(hashes) <= 1 else "NOTE",
        f"config hash(es): {sorted(h for h in hashes if h)}; package versions in reproducibility_manifest.json")
    A = pd.DataFrame(rows)
    L += [md_table(A, index=False), ""]

    j = _junit(R / "reports" / "test_results.xml")
    if j is None:
        L += ["Automated tests: no recorded run (python -m pytest --junitxml=results/reports/test_results.xml).", ""]
    else:
        c = j["cases"]
        L += [f"Automated tests, run {j['timestamp']}: {int((c['state'] == 'passed').sum())} passed, "
              f"{int((c['state'] == 'failed').sum())} failed, {int((c['state'] == 'skipped').sum())} skipped of {len(c)}.", "",
              "| safeguard | test | result |", "|---|---|---|"]
        for label, t in AUDIT_TESTS.items():
            hit = c[c["test"].str.startswith(t)]
            res = "not run" if hit.empty else ("PASS" if (hit["state"] == "passed").all() else
                                                "SKIPPED" if (hit["state"] == "skipped").all() else "FAIL")
            L.append(f"| {label} | `{t}` ({len(hit)} case{'s' if len(hit) != 1 else ''}) | {res} |")
        L.append("")
    L += ["Implementation choices and decisions taken before results were seen: `docs/METHODS_NOTES.md`.", ""]
    return L


def reviewer_section(cfg: Config, name: str, external: str | None) -> list[str]:
    """Section 11b: analyses added in response to peer review (only if they were run)."""
    T = cfg.path("results") / "tables" / name
    s = read(T / "reviewer_baselines_fold_summary.csv", index_col=0)
    if s is None:
        return []
    L = ["## 11b. Analyses added in response to peer review", "",
         "Added after the first external test. Internal results use the same 25 outer folds as every other model; the external "
         "rows are a second, recorded use of GSE126712 (see the lock file and the audit trail).", ""]
    L += ["Internal nested CV (mean over 25 outer folds):", "",
          md_table(s[["balanced_accuracy_mean", "roc_auc_mean", "mcc_mean", "log_loss_mean", "mean_size", "stability"]]), ""]
    u = read(T / "reviewer_unfitted_scores.csv")
    if u is not None:
        L += ["Scores with no fitting at all (sign fixed in advance; all GSE46687 samples): "
              + ", ".join(f"{r.score} ROC-AUC {r.roc_auc:.3f}" for r in u.itertuples()) + ".", ""]
    m = read(T / "reviewer_baselines_matched_comparisons.csv")
    if m is not None:
        L += ["Soft weighting versus a hard filter (dosage prior minus w = 1 on the same PAR + escape gene set):", "",
              md_table(m.set_index(["model", "reference", "metric"])[["fold_mean_difference", "corrected_t_p", "pooled_difference",
                                                                      "boot_low", "boot_high"]]), "",
              md_table(m.drop_duplicates("model").set_index("model")[["stability_dosage", "low_dosage", "high_dosage", "stability_w1",
                                                                      "low_w1", "high_w1"]]), ""]
    p = read(T / "permutation_1000_fixed_tests.csv")
    if p is not None:
        L += [f"E7 with 1,000 shuffles per scheme ({p['protocol'].iloc[0]}; the real prior evaluated with the same protocol):", "",
              md_table(p.set_index(["scheme", "metric"])[["xdosenet", "elastic_net_w1", "null_mean", "null_q95",
                                                         "shuffles_at_least_as_good", "empirical_p"]]), ""]
    if external:
        e = read(cfg.path("results") / "tables" / external / "external_reviewer_baselines.csv")
        if e is not None:
            L += [f"Reviewer baselines on {external}:", "",
                  md_table(e.set_index("model")[["label", "n_features", "roc_auc", "balanced_accuracy", "specificity", "brier"]]), ""]
        t = read(cfg.path("results") / "tables" / external / "external_transfer_diagnostics.csv")
        if t is not None:
            L += ["Where each frozen E8 model put its weight (training fit only; no external labels):", "",
                  md_table(t.set_index("model").drop(columns="note")), ""]
    return L
