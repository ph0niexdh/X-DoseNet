# Figure legends

**Fig. 1.** The X-DoseNet framework. Seven stages; stages 3 to 5 are fitted inside the nested cross-validation loop on training folds only. Dashed boxes (GSE126712 and the external test) were held out until the pipeline was frozen.
(source: `results/figures/png/fig01_architecture.png`, data: `results/figure_data/fig01_architecture.csv`)

**Fig. 2.** Samples and scan batch. Left: samples per cohort by group, including those excluded by rule. Right: CEL scan dates in GSE46687; all controls were scanned in October 2005 and all TS arrays in 2006-2008.
(source: `results/figures/png/fig02_sample_distribution.png`, data: `results/figure_data/fig02_sample_distribution.csv`)

**Fig. 3.** Gene-level differential expression in GSE46687 (limma, log2 scale; descriptive, all samples). Coloured points are genes with FDR < 0.05, coloured by XCI category.
(source: `results/figures/png/fig05_volcano.png`, data: `results/figure_data/fig05_volcano.csv`)

**Fig. 4.** Differential expression by chromosome. Top: percentage of measured genes with FDR < 0.05. Bottom: distribution of log2 fold changes (TS minus control).
(source: `results/figures/png/fig08_chromosome_de.png`, data: `results/figure_data/fig08_chromosome_de.csv`)

**Fig. 5.** Expression change by XCI category. PAR and escape genes, expressed from both X chromosomes in 46,XX cells, are lower in 45,X samples; subject, unresolved and autosomal genes are centred on zero.
(source: `results/figures/png/fig10_xci_category_expression.png`, data: `results/figure_data/fig10_xci_category_expression.csv`)

**Fig. 6.** Learning curve of the reproduced random-forest baseline (balanced accuracy, mean ± SD over repeated folds).
(source: `results/figures/png/fig17_learning_curve.png`, data: `results/figure_data/fig17_learning_curve.csv`)

**Fig. 7.** Classifier performance. Left: the paper's fixed baseline reproduced (probe sets, linear scale, top-100 ANOVA). Right: nested cross-validation (gene level, log2, inner-fold tuning). Means over 25 outer test folds.
(source: `results/figures/png/fig12_model_comparison.png`, data: `results/figure_data/fig12_model_comparison.csv`)

**Fig. 8.** ROC curves from out-of-fold probabilities averaged over five repeats (nested cross-validation). All eight pipelines are drawn; line width and style differ so that identical curves (SVM and XGBoost; LASSO and X-DoseNet) remain visible.
(source: `results/figures/png/fig13_roc_curves.png`, data: `results/figure_data/fig13_roc_curves.csv`)

**Fig. 9.** Precision-recall curves from the same pooled probabilities; grey dashed line, prevalence of TS. Line styles as in Fig. 8.
(source: `results/figures/png/fig14_pr_curves.png`, data: `results/figure_data/fig14_pr_curves.csv`)

**Fig. 10.** Confusion matrices from pooled out-of-fold probabilities at a threshold of 0.5.
(source: `results/figures/png/fig15_confusion_matrices.png`, data: `results/figure_data/fig15_confusion_matrices.csv`)

**Fig. 11.** Calibration curves, five quantile bins of pooled out-of-fold probabilities. With nearly separated classes, calibration mainly reflects how extreme the probabilities are.
(source: `results/figures/png/fig16_calibration.png`, data: `results/figure_data/fig16_calibration.csv`)

**Fig. 12.** X-DoseNet versus ordinary Elastic Net on identical outer folds, with all genes (top) and without XIST, TSIX and JPX (bottom). Lines join the same fold; right, selection size, Jaccard index and Nogueira stability.
(source: `results/figures/png/fig18_xdosenet_vs_elastic_net.png`, data: `results/figure_data/fig18_xdosenet_vs_elastic_net.csv`)

**Fig. 13.** E6 ablations. Balanced accuracy (mean ± SD over 25 folds) and Nogueira selection stability. Red, dosage prior; violet, w = 1.
(source: `results/figures/png/fig19_dosage_ablation.png`, data: `results/figure_data/fig19_dosage_ablation.csv`)

**Fig. 14.** E7 prior permutation control. Histograms of 30 runs with the dosage weights reassigned at random across all genes (top) or among X-linked genes (bottom); solid line, X-DoseNet; dashed line, Elastic Net (w = 1).
(source: `results/figures/png/fig20_prior_permutation.png`, data: `results/figure_data/fig20_prior_permutation.csv`)

**Fig. 15.** Sensitivity to prior strength κ (κ = 0 is ordinary Elastic Net; κ = 1 was fixed before evaluation). No value was selected from this analysis.
(source: `results/figures/png/fig21_dosage_weight_sensitivity.png`, data: `results/figure_data/fig21_dosage_weight_sensitivity.csv`)

**Fig. 16.** SHAP summary for X-DoseNet on held-out samples of all 25 outer folds (log-odds of TS). Colour, training-fold standardised expression.
(source: `results/figures/png/fig22_shap_summary.png`, data: `results/figure_data/fig22_shap_summary.csv`)

**Fig. 17.** Gene-level SHAP importance (mean |SHAP| on held-out samples, averaged over folds) for X-DoseNet and for X-DoseNet without XIST, TSIX and JPX, coloured by XCI category.
(source: `results/figures/png/fig23_shap_importance.png`, data: `results/figure_data/fig23_shap_importance.csv`)

**Fig. 18.** Feature-selection stability. Left: fraction of the 25 outer training folds in which each gene was selected. Right: Nogueira stability and mean number of genes selected per fold.
(source: `results/figures/png/fig24_selection_stability.png`, data: `results/figure_data/fig24_selection_stability.csv`)

**Fig. 19.** Biological interpretation. A: over-representation analysis against the GPL570 gene universe (top five terms per gene list, FDR < 0.05). B: pre-ranked GSEA on the limma t-statistic (FDR < 0.05).
(source: `results/figures/png/fig25_pathway_enrichment.png`, data: `results/figure_data/fig25_pathway_enrichment.csv`)

**Fig. 20.** STRING v12 interactions (combined score ≥ 700) among stable signature genes and top differentially expressed genes; isolated nodes hidden. Black outline, stable signature gene; colour, XCI category.
(source: `results/figures/png/fig26_protein_network.png`, data: `results/figure_data/fig26_protein_network.csv`)

**Fig. 21.** External validation on GSE126712 (13 TS, 14 controls), applied once with frozen models. Left: ROC curves. Right: balanced accuracy at the pre-declared threshold of 0.5 with 95% bootstrap intervals.
(source: `results/figures/png/fig27_external_validation.png`, data: `results/figure_data/fig27_external_validation.csv`)
