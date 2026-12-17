"""Copy the figures cited in the Results section to results/figures/paper/ with paper numbering and legends.

Usage:  python scripts/export_paper_figures.py      (run after: python run.py report)

Numbering follows first mention in the Results draft; Figure 1 is the framework diagram.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "figures"
OUT = SRC / "paper"

# (paper number, pipeline figure stem, legend)
FIGURES = [
    (1, "fig01_architecture", "The X-DoseNet framework. Seven stages; stages 3 to 5 are fitted inside the nested cross-validation "
        "loop on training folds only. Dashed boxes (GSE126712 and the external test) were held out until the pipeline was frozen."),
    (2, "fig02_sample_distribution", "Samples and scan batch. Left: samples per cohort by group, including those excluded by rule. "
        "Right: CEL scan dates in GSE46687; all controls were scanned in October 2005 and all TS arrays in 2006-2008."),
    (3, "fig05_volcano", "Gene-level differential expression in GSE46687 (limma, log2 scale; descriptive, all samples). "
        "Coloured points are genes with FDR < 0.05, coloured by XCI category."),
    (4, "fig08_chromosome_de", "Differential expression by chromosome. Top: percentage of measured genes with FDR < 0.05. "
        "Bottom: distribution of log2 fold changes (TS minus control)."),
    (5, "fig10_xci_category_expression", "Expression change by XCI category. PAR and escape genes, expressed from both X chromosomes "
        "in 46,XX cells, are lower in 45,X samples; subject, unresolved and autosomal genes are centred on zero."),
    (6, "fig17_learning_curve", "Learning curve of the reproduced random-forest baseline (balanced accuracy, mean ± SD over "
        "repeated folds)."),
    (7, "fig12_model_comparison", "Classifier performance. Left: the paper's fixed baseline reproduced (probe sets, linear scale, "
        "top-100 ANOVA). Right: nested cross-validation (gene level, log2, inner-fold tuning). Means over 25 outer test folds."),
    (8, "fig13_roc_curves", "ROC curves from out-of-fold probabilities averaged over five repeats (nested cross-validation). "
        "All eight pipelines are drawn; line width and style differ so that identical curves (SVM and XGBoost; LASSO and X-DoseNet) remain visible."),
    (9, "fig14_pr_curves", "Precision-recall curves from the same pooled probabilities; grey dashed line, prevalence of TS. Line styles as in Fig. 8."),
    (10, "fig15_confusion_matrices", "Confusion matrices from pooled out-of-fold probabilities at a threshold of 0.5."),
    (11, "fig16_calibration", "Calibration curves, five quantile bins of pooled out-of-fold probabilities. With nearly separated classes, calibration "
         "mainly reflects how extreme the probabilities are."),
    (12, "fig18_xdosenet_vs_elastic_net", "X-DoseNet versus ordinary Elastic Net on identical outer folds, with all genes (top) and "
         "without XIST, TSIX and JPX (bottom). Lines join the same fold; right, selection size, Jaccard index and Nogueira stability."),
    (13, "fig19_dosage_ablation", "E6 ablations. Balanced accuracy (mean ± SD over 25 folds) and Nogueira selection stability. "
         "Red, dosage prior; violet, w = 1."),
    (14, "fig20_prior_permutation", "E7 prior permutation control. Histograms of 30 runs with the dosage weights reassigned at random "
         "across all genes (top) or among X-linked genes (bottom); solid line, X-DoseNet; dashed line, Elastic Net (w = 1)."),
    (15, "fig21_dosage_weight_sensitivity", "Sensitivity to prior strength κ (κ = 0 is ordinary Elastic Net; κ = 1 was fixed before "
         "evaluation). No value was selected from this analysis."),
    (16, "fig22_shap_summary", "SHAP summary for X-DoseNet on held-out samples of all 25 outer folds (log-odds of TS). Colour, "
         "training-fold standardised expression."),
    (17, "fig23_shap_importance", "Gene-level SHAP importance (mean |SHAP| on held-out samples, averaged over folds) for X-DoseNet "
         "and for X-DoseNet without XIST, TSIX and JPX, coloured by XCI category."),
    (18, "fig24_selection_stability", "Feature-selection stability. Left: fraction of the 25 outer training folds in which each gene "
         "was selected. Right: Nogueira stability and mean number of genes selected per fold."),
    (19, "fig25_pathway_enrichment", "Biological interpretation. A: over-representation analysis against the GPL570 gene universe "
         "(top five terms per gene list, FDR < 0.05). B: pre-ranked GSEA on the limma t-statistic (FDR < 0.05)."),
    (20, "fig26_protein_network", "STRING v12 interactions (combined score ≥ 700) among stable signature genes and top differentially "
         "expressed genes; isolated nodes hidden. Black outline, stable signature gene; colour, XCI category."),
    (21, "fig27_external_validation", "External validation on GSE126712 (13 TS, 14 controls), applied once with frozen models. "
         "Left: ROC curves. Right: balanced accuracy at the pre-declared threshold of 0.5 with 95% bootstrap intervals."),
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    missing, lines = [], ["# Figure legends", ""]
    for n, stem, legend in FIGURES:
        png, pdf = SRC / "png" / f"{stem}.png", SRC / "pdf" / f"{stem}.pdf"
        if not png.exists():
            missing.append(stem)
            continue
        shutil.copy2(png, OUT / f"Figure_{n:02d}.png")
        if pdf.exists():
            shutil.copy2(pdf, OUT / f"Figure_{n:02d}.pdf")
        lines += [f"**Fig. {n}.** {legend}", f"(source: `results/figures/png/{stem}.png`, data: `results/figure_data/{stem}.csv`)", ""]
    (OUT / "figure_legends.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {len(FIGURES) - len(missing)} figures to {OUT}")
    if missing:
        print("MISSING (run python run.py report first):", ", ".join(missing))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
