# X-DoseNet final summary report

Generated 2026-12-29 19:58. Experiment `xdn-0ca8aab6e8d6`, seed 42. Every number below is read from files the pipeline wrote; nothing is typed in by hand.

X-DoseNet is a research framework. Nothing here is a clinical or diagnostic claim; karyotyping remains the diagnostic test.

## 1. Stages

| Stage | Status | Finished (UTC) |
|---|---|---|
| Stage 1 preprocessing | completed | 2026-12-09T08:19:51+00:00 |
| Stage 2 differential expression | completed | 2026-12-29T03:20:28+00:00 |
| Batch negative controls | completed | 2026-12-09T08:22:22+00:00 |
| Paper baseline reproduction | completed | 2026-12-09T08:22:52+00:00 |
| E1-E5 nested CV (+ FS-1, FS-2, XGBoost) | completed | 2026-12-09T08:23:03+00:00 |
| E6 ablations | completed | 2026-12-29T03:21:17+00:00 |
| E7 prior permutation control | completed | 2026-12-09T08:27:25+00:00 |
| Dosage-weight sensitivity | completed | 2026-12-09T08:26:27+00:00 |
| Internal nested CV of the E8 rank pipeline | completed | 2026-12-09T08:29:16+00:00 |
| Stage 6 SHAP | completed | 2026-12-29T03:20:28+00:00 |
| Stage 7 biology | completed | 2026-12-29T03:21:49+00:00 |
| prepare GSE46687 (training) | completed | 2026-12-09T08:19:51+00:00 |
| prepare GSE126712 (external_validation) | completed | 2026-12-09T08:20:25+00:00 |
| prepare GSE264742 (context) | completed | 2026-12-09T08:21:42+00:00 |
| prepare GSE271780 (context) | completed | 2026-12-09T08:21:50+00:00 |
| E8 external validation on GSE126712 | completed | 2026-12-09T07:39:22+00:00 |

## 2. Datasets

- **GSE46687** (training): 36 samples used, groups {'TS': 26, 'control': 10}, tissue peripheral blood mononuclear cells, scale linear.
- **GSE126712** (external_validation): 27 samples used, groups {'control': 14, 'TS': 13}, tissue primary lymphocytes, scale linear.
- **GSE264742** (context): 52 samples used, groups ['female_donor_45X_vs_46XX', 'male_donor1_45X_vs_46XY', 'male_donor2_45X_vs_46XY'], tissue iPSC-derived neural crest cells, scale precomputed statistics.
- **GSE271780** (context): 10 samples used, groups ['iPSC_granulosa_45X_vs_46XX'], tissue iPSC-derived granulosa cells, scale precomputed statistics.
- Paper versus deposited data for GSE126712: {'TS': [14, 13]} (paper value, data value). GEO lists 13 samples with chromosomes XO and 14 with XX among the RNA-seq records; the XY and XXY samples are excluded by rule.

## 3. Critical caveat: scan batch is confounded with karyotype in GSE46687

All 10 control arrays were scanned in October 2005; all 26 TS arrays in 2006-2008 (CEL headers, `batch_by_scan_date.csv`). No statistical correction can separate the two. Negative controls:

| test | n_features | n_samples | positives | balanced_accuracy | roc_auc | mcc |
|---|---|---|---|---|---|---|
| Karyotype from exogenous spike-in controls only | 45 | 36 | 26 | 0.912 | 0.923 | 0.800 |
| Scan year 2008 vs 2006 within TS (all probe sets, top 100) | 54675 | 26 | 19 | 1.000 | 1.000 | 1.000 |
| Karyotype from non-sex-chromosome probe sets only (top 100) | 40246 | 36 | 26 | 0.912 | 0.958 | 0.800 |

Bacterial spike-in probes carry no human biology, so their ability to predict karyotype measures technical batch. Internal GSE46687 performance therefore cannot show that a signature is biological; only genes with an a-priori dosage mechanism (XIST, PAR, escape) and the independent cohort (E8) can speak to that.

## 4. Reproduction of the paper's baseline

- Welch + BH on the deposited linear values: **4509** of 54,675 probe sets with FDR < 0.05 (paper: 4,509). On log2 values: 4002. limma (R 4.6.2; limma 4.0.0) on log2: 2139 probe sets; 1956 of 19963 genes (Welch, gene level).

| model | metric | paper | this_run_linear | this_run_log2 | difference_linear |
|---|---|---|---|---|---|
| LR | accuracy | 0.971 | 0.971 | 0.944 | 0.000 |
| LR | balanced_accuracy | 0.950 | 0.950 | 0.931 | 0.000 |
| LR | roc_auc | 0.996 | 0.996 | 0.963 | 0.000 |
| LR | mcc | 0.929 | 0.929 | 0.876 | 0.000 |
| LR | pooled_roc_auc | 0.992 | 0.992 | 0.958 | 0.000 |
| RF | accuracy | 0.971 | 0.971 | 0.950 | 0.000 |
| RF | balanced_accuracy | 0.950 | 0.950 | 0.941 | 0.000 |
| RF | roc_auc | 0.996 | 0.996 | 1.000 | 0.000 |
| RF | mcc | 0.929 | 0.929 | 0.891 | 0.000 |
| RF | pooled_roc_auc | 1.000 | 0.992 | 0.996 | -0.008 |
| SVM | accuracy | 0.944 | 0.944 | 0.971 | 0.000 |
| SVM | balanced_accuracy | 0.931 | 0.931 | 0.950 | 0.000 |
| SVM | roc_auc | 1.000 | 1.000 | 1.000 | 0.000 |
| SVM | mcc | 0.876 | 0.876 | 0.929 | 0.000 |
| SVM | pooled_roc_auc | 0.992 | 0.992 | 0.992 | 0.000 |
| XGB | accuracy | 0.854 | 0.860 | 0.868 | 0.006 |
| XGB | balanced_accuracy | 0.795 | 0.818 | 0.835 | 0.023 |
| XGB | roc_auc | 0.955 | 0.939 | 0.943 | -0.016 |
| XGB | mcc | 0.631 | 0.664 | 0.684 | 0.033 |
| XGB | pooled_roc_auc | 0.938 | 0.942 | 0.942 | 0.004 |

Differences for XGBoost come from library-version randomness in subsampling; LR, RF and SVM fold means match to three decimals.

## 5. Nested cross-validation (gene level, log2; 5x5 outer, 5 inner)

Mean ± SD over 25 outer test folds. Folds reuse the same 36 people, so the SD is not a confidence interval.

| model | accuracy | balanced_accuracy | precision | recall | specificity | f1 | roc_auc | pr_auc | mcc | brier | log_loss | genes (mean) | stability |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LR | 0.939 ± 0.079 | 0.928 ± 0.102 | 0.967 ± 0.068 | 0.956 ± 0.094 | 0.900 ± 0.204 | 0.957 ± 0.058 | 0.959 ± 0.077 | 0.988 ± 0.021 | 0.870 ± 0.166 | 0.052 ± 0.055 | 0.520 ± 0.798 | 78.000 | 0.392 |
| RF | 0.944 ± 0.070 | 0.931 ± 0.100 | 0.967 ± 0.068 | 0.963 ± 0.077 | 0.900 ± 0.204 | 0.961 ± 0.049 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.876 ± 0.157 | 0.045 ± 0.032 | 0.179 ± 0.071 | 62.000 | 0.423 |
| SVM | 0.966 ± 0.061 | 0.947 ± 0.102 | 0.967 ± 0.068 | 0.993 ± 0.033 | 0.900 ± 0.204 | 0.978 ± 0.040 | 0.996 ± 0.020 | 0.999 ± 0.007 | 0.919 ± 0.148 | 0.039 ± 0.038 | 0.161 ± 0.094 | 104.000 | 0.397 |
| XGB | 0.963 ± 0.071 | 0.943 ± 0.104 | 0.969 ± 0.064 | 0.987 ± 0.067 | 0.900 ± 0.204 | 0.975 ± 0.050 | 0.993 ± 0.033 | 0.998 ± 0.008 | 0.913 ± 0.159 | 0.033 ± 0.047 | 0.146 ± 0.116 | 122.000 | 0.443 |
| LASSO | 0.973 ± 0.066 | 0.975 ± 0.063 | 0.993 ± 0.033 | 0.971 ± 0.084 | 0.980 ± 0.100 | 0.979 ± 0.051 | 0.981 ± 0.054 | 0.995 ± 0.015 | 0.947 ± 0.126 | 0.022 ± 0.050 | 0.149 ± 0.328 | 2.500 | 0.426 |
| RFE | 0.961 ± 0.063 | 0.961 ± 0.074 | 0.987 ± 0.046 | 0.963 ± 0.077 | 0.960 ± 0.138 | 0.972 ± 0.046 | 0.963 ± 0.077 | 0.990 ± 0.021 | 0.919 ± 0.135 | 0.043 ± 0.053 | 0.495 ± 0.825 | 47.600 | 0.265 |
| EN | 0.968 ± 0.069 | 0.978 ± 0.047 | 1.000 ± 0.000 | 0.956 ± 0.094 | 1.000 ± 0.000 | 0.975 ± 0.054 | 0.971 ± 0.069 | 0.992 ± 0.019 | 0.941 ± 0.125 | 0.030 ± 0.059 | 0.263 ± 0.529 | 3.100 | 0.399 |
| XDOSENET | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.005 ± 0.002 | 14.200 | 0.854 |

Pooled out-of-fold probability (averaged over repeats) with 95% stratified bootstrap intervals over people:

| model | balanced accuracy | ROC-AUC | MCC | ECE |
|---|---|---|---|---|
| LR | 0.931 [0.812, 1.000] | 0.958 [0.877, 1.000] | 0.862 | 0.053 |
| RF | 0.931 [0.812, 1.000] | 0.988 [0.954, 1.000] | 0.862 | 0.088 |
| SVM | 0.950 [0.850, 1.000] | 0.992 [0.965, 1.000] | 0.931 | 0.068 |
| XGB | 0.950 [0.850, 1.000] | 0.992 [0.965, 1.000] | 0.931 | 0.071 |
| LASSO | 0.981 [0.942, 1.000] | 1.000 [1.000, 1.000] | 0.935 | 0.032 |
| RFE | 0.981 [0.942, 1.000] | 0.962 [0.885, 1.000] | 0.935 | 0.041 |
| EN | 0.981 [0.942, 1.000] | 0.962 [0.885, 1.000] | 0.935 | 0.039 |
| XDOSENET | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 | 0.003 |

## 6. Dosage-aware versus conventional (H2)

X-DoseNet minus ordinary Elastic Net on identical splits (fold-level corrected resampled t-test; pooled paired bootstrap):

| metric | fold_mean_difference | corrected_t_p | pooled_difference | boot_low | boot_high |
|---|---|---|---|---|---|
| balanced_accuracy | 0.022 | 0.392 | 0.019 | 0.000 | 0.058 |
| roc_auc | 0.029 | 0.437 | 0.038 | 0.000 | 0.115 |
| mcc | 0.059 | 0.385 | 0.065 | 0.000 | 0.175 |
| log_loss | -0.258 | 0.375 | -0.165 | -0.457 | -0.013 |
| brier | -0.030 | 0.348 | -0.029 | -0.085 | -0.000 |

| model | mean_size | sd_size | mean_jaccard | stability | stability_ci_low | stability_ci_high | genes_in_all_folds |
|---|---|---|---|---|---|---|---|
| LR | 78.000 | 56.051 | 0.268 | 0.392 | 0.342 | 0.441 | 6 |
| RF | 62.000 | 33.166 | 0.290 | 0.423 | 0.364 | 0.481 | 6 |
| SVM | 104.000 | 69.101 | 0.261 | 0.397 | 0.338 | 0.455 | 6 |
| XGB | 122.000 | 63.048 | 0.289 | 0.443 | 0.384 | 0.502 | 7 |
| LASSO | 2.520 | 2.551 | 0.565 | 0.426 | 0.317 | 0.535 | 1 |
| RFE | 47.600 | 32.696 | 0.165 | 0.265 | 0.223 | 0.307 | 2 |
| EN | 3.080 | 4.132 | 0.527 | 0.399 | 0.311 | 0.487 | 1 |
| XDOSENET | 14.160 | 3.625 | 0.775 | 0.854 | 0.816 | 0.892 | 10 |

Ablations (E6; each row compared with X-DoseNet in `ablation_comparison_vs_XDOSENET.csv`):

| model | balanced_accuracy_mean | roc_auc_mean | log_loss_mean | mcc_mean | mean_size | stability |
|---|---|---|---|---|---|---|
| EN | 0.978 | 0.971 | 0.263 | 0.941 | 3.080 | 0.399 |
| XDOSENET | 1.000 | 1.000 | 0.005 | 1.000 | 14.160 | 0.854 |
| XD_DC | 1.000 | 1.000 | 0.005 | 1.000 | 14.160 | 0.854 |
| XD_noDosageGenes | 0.940 | 0.963 | 0.518 | 0.876 | 47.440 | 0.210 |
| XD_noPAR | 0.997 | 1.000 | 0.022 | 0.990 | 7.040 | 0.494 |
| XD_noEscape | 1.000 | 1.000 | 0.020 | 1.000 | 12.240 | 0.711 |
| XD_noEscapeKeepXIST | 1.000 | 1.000 | 0.007 | 1.000 | 9.280 | 0.913 |
| XD_noXIST | 1.000 | 1.000 | 0.011 | 1.000 | 15.480 | 0.712 |
| XD_noVariable | 1.000 | 1.000 | 0.005 | 1.000 | 14.160 | 0.854 |
| XD_noSubject | 1.000 | 1.000 | 0.005 | 1.000 | 14.560 | 0.839 |
| XD_noXIC | 0.990 | 1.000 | 0.027 | 0.986 | 16.200 | 0.671 |
| EN_noXIC | 0.923 | 0.967 | 0.490 | 0.855 | 60.120 | 0.220 |
| EN_autosomal | 0.920 | 0.955 | 0.545 | 0.848 | 69.760 | 0.238 |
| XD_Xlinked | 1.000 | 1.000 | 0.005 | 1.000 | 14.160 | 0.852 |
| XD_PARescape | 1.000 | 1.000 | 0.005 | 1.000 | 15.320 | 0.775 |

Matched comparison without XIST/TSIX/JPX: X-DoseNet balanced accuracy 0.990, log loss 0.027, stability 0.671 (16.2 genes) versus Elastic Net 0.923, 0.490, 0.220 (60.1 genes).

Matched pairs (dosage prior minus w = 1, identical splits, grid and features; the first pair excludes XIST/TSIX/JPX):

| model | reference | metric | fold_mean_difference | corrected_t_p | pooled_difference | boot_low | boot_high |
|---|---|---|---|---|---|---|---|
| XD_noXIC | EN_noXIC | balanced_accuracy | 0.067 | 0.191 | 0.088 | 0.000 | 0.208 |
| XD_noXIC | EN_noXIC | roc_auc | 0.033 | 0.386 | 0.042 | 0.000 | 0.123 |
| XD_noXIC | EN_noXIC | mcc | 0.131 | 0.126 | 0.200 | 0.000 | 0.415 |
| XD_noXIC | EN_noXIC | log_loss | -0.463 | 0.267 | -0.281 | -0.691 | -0.051 |
| XD_noXIC | EN_noXIC | brier | -0.055 | 0.060 | -0.051 | -0.116 | -0.006 |
| XDOSENET | EN | balanced_accuracy | 0.022 | 0.392 | 0.019 | 0.000 | 0.058 |
| XDOSENET | EN | roc_auc | 0.029 | 0.437 | 0.038 | 0.000 | 0.115 |
| XDOSENET | EN | mcc | 0.059 | 0.385 | 0.065 | 0.000 | 0.175 |
| XDOSENET | EN | log_loss | -0.258 | 0.375 | -0.165 | -0.457 | -0.013 |
| XDOSENET | EN | brier | -0.030 | 0.348 | -0.029 | -0.085 | -0.000 |

| model | stability_dosage | low_dosage | high_dosage | stability_w1 | low_w1 | high_w1 | mean_size_dosage | mean_size_w1 |
|---|---|---|---|---|---|---|---|---|
| XD_noXIC | 0.671 | 0.570 | 0.771 | 0.220 | 0.146 | 0.294 | 16.200 | 60.120 |
| XDOSENET | 0.854 | 0.816 | 0.892 | 0.399 | 0.311 | 0.487 | 14.160 | 3.080 |

Prior permutation control (E7): empirical p = (1 + shuffles at least as good) / (1 + shuffles).

| scheme | metric | xdosenet | null_mean | null_sd | null_best | empirical_p | n_shuffles |
|---|---|---|---|---|---|---|---|
| genome | balanced_accuracy_mean | 1.000 | 0.951 | 0.018 | 0.981 | 0.032 | 30 |
| genome | roc_auc_mean | 1.000 | 0.959 | 0.012 | 0.987 | 0.032 | 30 |
| genome | log_loss_mean | 0.005 | 0.455 | 0.090 | 0.241 | 0.032 | 30 |
| genome | pooled_log_loss | 0.005 | 0.407 | 0.118 | 0.120 | 0.032 | 30 |
| genome | stability | 0.854 | 0.421 | 0.087 | 0.682 | 0.032 | 30 |
| genome | mean_jaccard | 0.775 | 0.329 | 0.067 | 0.553 | 0.032 | 30 |
| chrX | balanced_accuracy_mean | 1.000 | 0.972 | 0.021 | 1.000 | 0.097 | 30 |
| chrX | roc_auc_mean | 1.000 | 0.974 | 0.016 | 1.000 | 0.129 | 30 |
| chrX | log_loss_mean | 0.005 | 0.267 | 0.145 | 0.020 | 0.032 | 30 |
| chrX | pooled_log_loss | 0.005 | 0.179 | 0.150 | 0.020 | 0.032 | 30 |
| chrX | stability | 0.854 | 0.522 | 0.097 | 0.708 | 0.032 | 30 |
| chrX | mean_jaccard | 0.775 | 0.419 | 0.080 | 0.574 | 0.032 | 30 |

Prior-strength sensitivity (kappa = 1 was fixed in advance; none is selected from this table):

| model | kappa | balanced_accuracy_mean | log_loss_mean | mean_size | stability | mean_dosage_genes_per_fold |
|---|---|---|---|---|---|---|
| kappa_0 | 0.000 | 0.978 | 0.263 | 3.080 | 0.399 | 1.240 |
| kappa_0.5 | 0.500 | 1.000 | 0.008 | 11.560 | 0.701 | 10.360 |
| kappa_1 | 1.000 | 1.000 | 0.005 | 14.160 | 0.854 | 14.160 |
| kappa_2 | 2.000 | 1.000 | 0.005 | 13.960 | 0.871 | 13.960 |
| kappa_4 | 4.000 | 1.000 | 0.005 | 14.480 | 0.867 | 14.480 |

## 7. Stable genes and SHAP (H3)

- **XDOSENET**, genes selected in >= 50% of outer folds (13): AKAP17A (1.00), ASMTL (1.00), CD99 (1.00), CSF2RA (1.00), DHRSX (1.00), IL3RA (1.00), JPX (1.00), SLC25A6 (1.00), PUDP (1.00), XIST (1.00), P2RY8 (0.96), SMC1A (0.68), KDM6A (0.64)
- **EN**, genes selected in >= 50% of outer folds (1): XIST (1.00)
- **XD_noXIC**, genes selected in >= 50% of outer folds (12): AKAP17A (1.00), ASMTL (1.00), CD99 (1.00), DHRSX (1.00), SLC25A6 (1.00), IL3RA (1.00), PUDP (1.00), CSF2RA (0.96), P2RY8 (0.80), KDM6A (0.80), SMC1A (0.68), EIF1AX (0.64)
- **EN_noXIC**, genes selected in >= 50% of outer folds (10): ASMTL (1.00), HDAC5 (0.84), PPM1G (0.84), RASA3 (0.76), TEF (0.68), UBE2O (0.60), CDC25B (0.56), SLC25A6 (0.52), TAPBP (0.52), ZG16B (0.52)

- SHAP (held-out, fold-wise) **XDOSENET** top 10: XIST [XIST], JPX [escape], ASMTL [PAR], SLC25A6 [PAR], PUDP [escape], DHRSX [PAR], IL3RA [PAR], AKAP17A [PAR], CSF2RA [PAR], CD99 [PAR]
  - share of attribution by category: PAR 0.53, escape 0.33, XIST 0.13
- SHAP (held-out, fold-wise) **XD_noXIC** top 10: AKAP17A [PAR], ASMTL [PAR], IL3RA [PAR], SLC25A6 [PAR], CD99 [PAR], PUDP [escape], DHRSX [PAR], CSF2RA [PAR], KDM6A [escape], SMC1A [escape]
  - share of attribution by category: PAR 0.61, escape 0.32, autosomal 0.06, variable 0.01, subject 0.01
- SHAP (held-out, fold-wise) **EN_noXIC** top 10: ASMTL [PAR], HDAC5 [autosomal], PPM1G [autosomal], VPS54 [autosomal], RASA3 [autosomal], TAPBP [autosomal], MAP7D1 [autosomal], TEF [autosomal], WRNIP1 [autosomal], SUN2 [autosomal]
  - share of attribution by category: autosomal 0.88, PAR 0.10, subject 0.02, escape 0.01, unresolved_X 0.00, other 0.00, variable 0.00
- SHAP (held-out, fold-wise) **RF** top 10: PSMA1 [autosomal], TSIX [unresolved_X], ASMTL [PAR], XIST [XIST], GALNT1 [autosomal], SLC25A6 [PAR], RBIS [autosomal], HDAC5 [autosomal], SUGT1 [autosomal], SDAD1 [autosomal]
  - share of attribution by category: autosomal 0.78, PAR 0.09, unresolved_X 0.05, XIST 0.05, escape 0.02, subject 0.01, variable 0.00
- All-sample RF SHAP as in the paper (descriptive only): top 5 224590_at, 215936_s_at, 224588_at, 219033_at, 36553_at (paper: 235446_at, 227671_at, 215936_s_at, 36553_at, 221728_x_at).

| model | genes_with_attribution | spearman_rank_correlation | overlap_top20_with_DE_top20 | median_DE_rank_of_SHAP_top20 |
|---|---|---|---|---|
| XDOSENET | 28 | 0.863 | 5 | 278.000 |
| EN | 23 | 0.462 | 6 | 115.500 |
| LASSO | 25 | 0.412 | 8 | 30.000 |
| RFE | 419 | 0.359 | 10 | 18.500 |
| LR | 440 | 0.477 | 12 | 15.000 |
| RF | 335 | 0.585 | 12 | 15.500 |
| XGB | 607 | 0.185 | 11 | 15.500 |
| XD_noXIC | 73 | -0.110 | 4 | 462.000 |
| EN_noXIC | 497 | 0.444 | 7 | 33.000 |

## 8. Biological interpretation

- Universe: 19963 genes measurable on GPL570. Lists: {'stable_XDOSENET': 13, 'stable_EN': 1, 'stable_LASSO': 1, 'stable_XD_noXIC': 12, 'stable_EN_noXIC': 10, 'stable_XD_noDosageGenes': 7, 'DE_up_in_TS': 659, 'DE_down_in_TS': 478}.
- Over-representation, terms with FDR < 0.05: {'DE_down_in_TS / GO_CC': 3, 'DE_down_in_TS / KEGG': 1, 'DE_up_in_TS / GO_BP': 18, 'DE_up_in_TS / GO_MF': 8, 'DE_up_in_TS / KEGG': 61, 'DE_up_in_TS / Reactome': 26, 'stable_EN_noXIC / GO_MF': 16, 'stable_EN_noXIC / KEGG': 2, 'stable_XDOSENET / GO_CC': 2, 'stable_XDOSENET / GO_MF': 2, 'stable_XDOSENET / KEGG': 1, 'stable_XDOSENET / Reactome': 3, 'stable_XD_noDosageGenes / GO_BP': 67, 'stable_XD_noDosageGenes / GO_CC': 2, 'stable_XD_noDosageGenes / GO_MF': 10, 'stable_XD_noDosageGenes / Reactome': 115, 'stable_XD_noXIC / GO_CC': 2, 'stable_XD_noXIC / GO_MF': 8, 'stable_XD_noXIC / KEGG': 1, 'stable_XD_noXIC / Reactome': 3}.
- Pre-ranked GSEA (limma t), sets with FDR < 0.05: {'GO_CC': 14, 'KEGG': 29, 'Reactome': 129}.
- STRING network: {'nodes': 41, 'edges': 9, 'min_score': 700, 'hubs': ['SLC25A6', 'ASMTL', 'CSF2RA', 'PXN', 'AKAP17A', 'CD99', 'DHRSX', 'FLNA', 'IL3RA', 'JAK3']}.
- Context datasets (cultured non-blood cells, direction only): {'stable_XDOSENET | GSE264742:female_donor_45X_vs_46XX': '11/12', 'stable_EN | GSE264742:female_donor_45X_vs_46XX': '1/1', 'stable_LASSO | GSE264742:female_donor_45X_vs_46XX': '1/1', 'stable_XD_noXIC | GSE264742:female_donor_45X_vs_46XX': '9/11', 'stable_EN_noXIC | GSE264742:female_donor_45X_vs_46XX': '7/9', 'stable_XD_noDosageGenes | GSE264742:female_donor_45X_vs_46XX': '4/6', 'stable_XDOSENET | GSE264742:male_donor1_45X_vs_46XY': '9/12', 'stable_EN | GSE264742:male_donor1_45X_vs_46XY': '1/1', 'stable_LASSO | GSE264742:male_donor1_45X_vs_46XY': '1/1', 'stable_XD_noXIC | GSE264742:male_donor1_45X_vs_46XY': '8/11', 'stable_EN_noXIC | GSE264742:male_donor1_45X_vs_46XY': '4/9', 'stable_XD_noDosageGenes | GSE264742:male_donor1_45X_vs_46XY': '2/6', 'stable_XDOSENET | GSE264742:male_donor2_45X_vs_46XY': '9/12', 'stable_EN | GSE264742:male_donor2_45X_vs_46XY': '1/1', 'stable_LASSO | GSE264742:male_donor2_45X_vs_46XY': '1/1', 'stable_XD_noXIC | GSE264742:male_donor2_45X_vs_46XY': '7/11', 'stable_EN_noXIC | GSE264742:male_donor2_45X_vs_46XY': '4/9', 'stable_XD_noDosageGenes | GSE264742:male_donor2_45X_vs_46XY': '2/6', 'stable_XDOSENET | GSE271780:iPSC_granulosa_45X_vs_46XX': '9/10', 'stable_EN | GSE271780:iPSC_granulosa_45X_vs_46XX': '0/0', 'stable_LASSO | GSE271780:iPSC_granulosa_45X_vs_46XX': '0/0', 'stable_XD_noXIC | GSE271780:iPSC_granulosa_45X_vs_46XX': '10/11', 'stable_EN_noXIC | GSE271780:iPSC_granulosa_45X_vs_46XX': '5/9', 'stable_XD_noDosageGenes | GSE271780:iPSC_granulosa_45X_vs_46XX': '3/6'}.

| list | library | term | overlap | set_size | fold_enrichment | fdr |
|---|---|---|---|---|---|---|
| DE_up_in_TS | Reactome | Chromatin organization | 32 | 325 | 2.983 | 0.000 |
| DE_up_in_TS | GO_BP | Histone Deacetylation (GO:0016575) | 10 | 35 | 8.655 | 0.000 |
| DE_up_in_TS | GO_BP | Protein Deacetylation (GO:0006476) | 10 | 39 | 7.767 | 0.000 |
| DE_up_in_TS | GO_BP | Regulation Of Autophagy (GO:0010506) | 24 | 229 | 3.175 | 0.000 |
| DE_up_in_TS | Reactome | Differentiation of naive CD4+ T cells to T helper 2 cells (Th2 cells) | 13 | 76 | 5.182 | 0.001 |
| DE_down_in_TS | GO_CC | Mitochondrial Inner Membrane (GO:0005743) | 22 | 354 | 2.595 | 0.010 |
| stable_XD_noDosageGenes | GO_BP | Protein Deacetylation (GO:0006476) | 2 | 39 | 146.249 | 0.008 |
| stable_XD_noXIC | Reactome | Interleukin receptor SHC signaling | 2 | 27 | 123.228 | 0.009 |
| stable_XDOSENET | Reactome | Interleukin receptor SHC signaling | 2 | 27 | 113.749 | 0.008 |
| DE_down_in_TS | GO_CC | Organelle Inner Membrane (GO:0019866) | 22 | 380 | 2.418 | 0.014 |
| stable_XD_noDosageGenes | Reactome | Regulation of RAS by GAPs | 2 | 53 | 107.617 | 0.026 |
| DE_down_in_TS | KEGG | Protein export | 5 | 23 | 9.079 | 0.048 |
| stable_XD_noXIC | Reactome | Interleukin-2 family signaling | 2 | 44 | 75.617 | 0.009 |
| DE_down_in_TS | GO_CC | U12-type Spliceosomal Complex (GO:0005689) | 5 | 26 | 8.031 | 0.023 |
| stable_XDOSENET | Reactome | Interleukin-2 family signaling | 2 | 44 | 69.801 | 0.009 |
| stable_XD_noXIC | Reactome | Interleukin-3, Interleukin-5 and GM-CSF signaling | 2 | 48 | 69.316 | 0.009 |
| stable_XDOSENET | Reactome | Interleukin-3, Interleukin-5 and GM-CSF signaling | 2 | 48 | 63.984 | 0.009 |
| stable_XD_noDosageGenes | Reactome | PTEN Regulation | 2 | 127 | 44.911 | 0.046 |
| stable_XD_noXIC | GO_MF | Cytokine Receptor Activity (GO:0004896) | 2 | 72 | 46.211 | 0.010 |
| stable_XDOSENET | GO_MF | Cytokine Receptor Activity (GO:0004896) | 2 | 72 | 42.656 | 0.011 |
| stable_XD_noXIC | KEGG | Hematopoietic cell lineage | 2 | 94 | 35.395 | 0.037 |
| stable_XDOSENET | KEGG | Hematopoietic cell lineage | 2 | 94 | 32.673 | 0.041 |
| stable_XD_noDosageGenes | Reactome | Signaling by NOTCH | 2 | 190 | 30.020 | 0.046 |
| stable_XD_noDosageGenes | GO_BP | Cilium Organization (GO:0044782) | 2 | 211 | 27.032 | 0.029 |
| stable_EN_noXIC | KEGG | Neutrophil extracellular trap formation | 2 | 151 | 26.441 | 0.040 |
| stable_EN_noXIC | KEGG | MicroRNAs in cancer | 2 | 164 | 24.345 | 0.040 |
| stable_EN_noXIC | GO_MF | ATP Transmembrane Transporter Activity (GO:0005347) | 1 | 10 | 199.630 | 0.042 |
| stable_EN_noXIC | GO_MF | Intracellular Ligand-Gated Monoatomic Ion Channel Activity (GO:0005217) | 1 | 11 | 181.482 | 0.042 |
| stable_EN_noXIC | GO_MF | MHC Class I Protein Binding (GO:0042288) | 1 | 12 | 166.358 | 0.042 |

Top GSEA sets (FDR < 0.05):

| library | term | set_size | nes | fdr |
|---|---|---|---|---|
| GO_CC | Polymeric Cytoskeletal Fiber (GO:0099513) | 254 | 1.720 | 0.044 |
| GO_CC | Actin Cytoskeleton (GO:0015629) | 314 | 1.623 | 0.044 |
| GO_CC | Platelet Alpha Granule (GO:0031091) | 85 | 1.784 | 0.044 |
| GO_CC | Microtubule (GO:0005874) | 174 | 1.548 | 0.044 |
| GO_CC | SWI/SNF Complex (GO:0016514) | 29 | 1.970 | 0.044 |
| GO_CC | Mitochondrial Respiratory Chain Complex I (GO:0005747) | 36 | -2.407 | 0.044 |
| GO_CC | U12-type Spliceosomal Complex (GO:0005689) | 26 | -1.921 | 0.044 |
| GO_CC | Respiratory Chain Complex I (GO:0045271) | 36 | -2.407 | 0.044 |
| GO_CC | Ficolin-1-Rich Granule (GO:0101002) | 174 | -1.786 | 0.044 |
| GO_CC | Ficolin-1-Rich Granule Lumen (GO:1904813) | 115 | -1.845 | 0.044 |
| GO_CC | Cytoplasmic Vesicle Lumen (GO:0060205) | 110 | -1.871 | 0.044 |
| GO_CC | Mitochondrial Matrix (GO:0005759) | 338 | -1.530 | 0.044 |
| GO_CC | Organelle Inner Membrane (GO:0019866) | 380 | -1.920 | 0.044 |
| GO_CC | Mitochondrial Inner Membrane (GO:0005743) | 354 | -1.969 | 0.044 |
| KEGG | Hepatocellular carcinoma | 159 | 1.554 | 0.028 |

## 9. External validation (H4)

Frozen on all of GSE46687; scaled by the pre-declared within-sample rank rule; applied once (4 recorded run(s)). Threshold 0.5.

| model | status | n_features | accuracy | balanced_accuracy | balanced_accuracy_ci_low | balanced_accuracy_ci_high | recall | specificity | roc_auc | pr_auc | mcc | brier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LR | primary | 50 | 0.481 | 0.500 | 0.500 | 0.500 | 1.000 | 0.000 | 0.566 | 0.575 | 0.000 | 0.519 |
| RF | primary | 50 | 0.481 | 0.500 | 0.500 | 0.500 | 1.000 | 0.000 | 0.473 | 0.467 | 0.000 | 0.357 |
| SVM | primary | 50 | 0.481 | 0.500 | 0.500 | 0.500 | 1.000 | 0.000 | 0.346 | 0.404 | 0.000 | 0.274 |
| XGB | primary | 200 | 0.593 | 0.607 | 0.500 | 0.714 | 1.000 | 0.214 | 1.000 | 1.000 | 0.341 | 0.327 |
| LASSO | primary | 7 | 0.481 | 0.500 | 0.500 | 0.500 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.518 |
| RFE | primary | 50 | 0.481 | 0.500 | 0.500 | 0.500 | 1.000 | 0.000 | 0.764 | 0.703 | 0.000 | 0.519 |
| EN | primary | 10 | 0.481 | 0.500 | 0.500 | 0.500 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.517 |
| XDOSENET | primary | 20 | 0.519 | 0.536 | 0.500 | 0.607 | 1.000 | 0.071 | 1.000 | 1.000 | 0.189 | 0.436 |
| EN_noXIC | secondary | 8 | 0.481 | 0.500 | 0.500 | 0.500 | 1.000 | 0.000 | 0.764 | 0.702 | 0.000 | 0.518 |
| XD_noXIC | secondary | 19 | 0.481 | 0.500 | 0.500 | 0.500 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.506 |

**Discrimination versus calibration.** ROC-AUC measures whether TS samples are ranked above controls; it does not depend on the threshold. Balanced accuracy at the pre-declared threshold of 0.5 also needs the probabilities to be calibrated on the new platform. External ROC-AUC: X-DoseNet 1.000, Elastic Net 1.000, X-DoseNet without XIC 1.000, Elastic Net without XIC 0.764; LR / RF / SVM (ANOVA-selected genes) 0.566 / 0.473 / 0.346.

Post-hoc description of the shift (no threshold or model was changed after the test): external z-score SD (training = 1) = 2.66; fraction of external values with |z| > 3 = 0.17; fraction of external genes with TPM = 0 per sample (tied lowest rank) = 0.22. Each gene ranks differently within a sample on the two platforms, and these gene-specific offsets move all external samples toward the training TS side; zeros and ties are not the cause (see external_shift_*.csv). Recalibrating on external labels would be tuning on the test cohort and was not done; a future cohort-level calibration rule would have to be fixed before any further test.

Frozen signature genes changing in the same direction in GSE126712 as their training coefficients imply: EN 6/10, EN_noXIC 4/8, XDOSENET 20/20, XD_noXIC 19/19.

X-DoseNet minus each model on the external cohort (paired bootstrap):

| reference | metric | difference | low | high |
|---|---|---|---|---|
| EN | balanced_accuracy | 0.036 | 0.000 | 0.107 |
| EN | roc_auc | 0.000 | 0.000 | 0.000 |
| EN | mcc | 0.189 | 0.000 | 0.341 |
| EN | brier | -0.081 | -0.139 | -0.043 |
| EN_noXIC | balanced_accuracy | 0.036 | 0.000 | 0.107 |
| EN_noXIC | roc_auc | 0.236 | 0.055 | 0.434 |
| EN_noXIC | mcc | 0.189 | 0.000 | 0.341 |
| EN_noXIC | brier | -0.082 | -0.140 | -0.044 |
| LASSO | balanced_accuracy | 0.036 | 0.000 | 0.107 |
| LASSO | roc_auc | 0.000 | 0.000 | 0.000 |
| LASSO | mcc | 0.189 | 0.000 | 0.341 |
| LASSO | brier | -0.082 | -0.139 | -0.044 |
| LR | balanced_accuracy | 0.036 | 0.000 | 0.107 |
| LR | roc_auc | 0.434 | 0.231 | 0.659 |
| LR | mcc | 0.189 | 0.000 | 0.341 |
| LR | brier | -0.083 | -0.141 | -0.044 |
| RF | balanced_accuracy | 0.036 | 0.000 | 0.107 |
| RF | roc_auc | 0.527 | 0.308 | 0.747 |
| RF | mcc | 0.189 | 0.000 | 0.341 |
| RF | brier | 0.079 | 0.033 | 0.113 |
| RFE | balanced_accuracy | 0.036 | 0.000 | 0.107 |
| RFE | roc_auc | 0.236 | 0.071 | 0.440 |
| RFE | mcc | 0.189 | 0.000 | 0.341 |
| RFE | brier | -0.083 | -0.141 | -0.044 |
| SVM | balanced_accuracy | 0.036 | 0.000 | 0.107 |
| SVM | roc_auc | 0.654 | 0.434 | 0.863 |
| SVM | mcc | 0.189 | 0.000 | 0.341 |
| SVM | brier | 0.162 | 0.105 | 0.201 |
| XD_noXIC | balanced_accuracy | 0.036 | 0.000 | 0.107 |
| XD_noXIC | roc_auc | 0.000 | 0.000 | 0.000 |
| XD_noXIC | mcc | 0.189 | 0.000 | 0.341 |
| XD_noXIC | brier | -0.070 | -0.106 | -0.043 |
| XGB | balanced_accuracy | -0.071 | -0.214 | 0.071 |
| XGB | roc_auc | 0.000 | 0.000 | 0.000 |
| XGB | mcc | -0.152 | -0.515 | 0.189 |
| XGB | brier | 0.108 | -0.004 | 0.225 |

Internal nested CV of the same rank-based pipeline (for comparison with the external numbers):

| model | balanced_accuracy_mean | roc_auc_mean | mcc_mean | mean_size |
|---|---|---|---|---|
| LR | 0.950 | 0.996 | 0.929 | 96.000 |
| RF | 0.950 | 1.000 | 0.929 | 54.000 |
| SVM | 0.950 | 1.000 | 0.929 | 78.000 |
| XGB | 0.929 | 1.000 | 0.888 | 98.000 |
| LASSO | 1.000 | 1.000 | 1.000 | 6.120 |
| RFE | 0.990 | 1.000 | 0.986 | 46.800 |
| EN | 0.947 | 1.000 | 0.919 | 40.040 |
| XDOSENET | 1.000 | 1.000 | 1.000 | 27.120 |
| EN_noXIC | 0.943 | 1.000 | 0.908 | 44.160 |
| XD_noXIC | 1.000 | 1.000 | 1.000 | 30.800 |


## 10. Hypotheses: what the evidence supports

- **H1** (separable): pooled out-of-fold ROC-AUC ranges 0.958-1.000 across models within GSE46687. Supported within the cohort, with the batch caveat in section 3.
- **H2**, XD_noXIC vs EN_noXIC: corrected resampled t-test p < 0.05 for no metric; pooled bootstrap interval excludes zero for ['log_loss', 'brier']. Selection stability 0.67 [0.57, 0.77] vs 0.22 [0.15, 0.29] (intervals do not overlap; repeated folds share people, so the intervals are descriptive).
- **H2**, XDOSENET vs EN: corrected resampled t-test p < 0.05 for no metric; pooled bootstrap interval excludes zero for ['log_loss', 'brier']. Selection stability 0.85 [0.82, 0.89] vs 0.40 [0.31, 0.49] (intervals do not overlap; repeated folds share people, so the intervals are descriptive).
  Against randomly reassigned priors (E7): genome/balanced_accuracy_mean p = 0.032, genome/roc_auc_mean p = 0.032, genome/log_loss_mean p = 0.032, genome/pooled_log_loss p = 0.032, genome/stability p = 0.032, genome/mean_jaccard p = 0.032, chrX/balanced_accuracy_mean p = 0.097, chrX/roc_auc_mean p = 0.129, chrX/log_loss_mean p = 0.032, chrX/pooled_log_loss p = 0.032, chrX/stability p = 0.032, chrX/mean_jaccard p = 0.032. With 30 shuffles the smallest attainable p is 0.032, i.e. the real prior beat every shuffle.
  Reading: the prior's effect on predictive performance is not established at this sample size; an effect is claimed only where the corrected test, the bootstrap interval and the permutation control agree.
- **H3** (SHAP finds meaningful contributors): the held-out SHAP attribution concentrates on PAR (53%), escape (33%), XIST (13%). Genes such as XIST and PAR1 genes are expected from the karyotype itself; this confirms the mechanism, not new biology.
- **H4** (transfer to GSE126712): the ranking transfers for the penalised linear models (ROC-AUC X-DoseNet 1.000, without XIC 1.000; Elastic Net without XIC 0.764); same-direction genes EN 6/10, EN_noXIC 4/8, XDOSENET 20/20, XD_noXIC 19/19. The calibrated decision does not transfer: at the pre-declared threshold, balanced accuracy is 0.536 for X-DoseNet and 0.500 for Elastic Net. H4 is supported for the signature's direction and ranking, not for its use as a fixed-threshold classifier across platforms.

## 11. Limitations and stages that did not run

- GSE46687: 36 samples, one laboratory; control arrays were all scanned before any TS array (section 3).
- XIST is absent in 45,X and present in 46,XX, so any classifier that sees XIST separates the groups almost perfectly; this restates the karyotype rather than discovering biology. Models without XIST/TSIX/JPX are reported for that reason.
- The dosage prior relies on catalogues from other tissues where blood measurements are missing; escape in blood is incompletely mapped (Tomofuji 2024 covers ~500 X genes).
- B_g counts mentions in five independent TS papers; it is a weak, bounded relevance signal.
- E8 crosses platforms (Affymetrix microarray to RNA-seq) and age groups: GSE126712 comes from girls with TS and controls (Zhang et al. 2020, reference [13]); ages are not deposited for GSE46687. Both cohorts are PBMC. GEO lists 13 45,X samples because one participant enrolled as TS had two X chromosomes and was excluded by the original authors.
- SVM attributions were not computed (KernelSHAP on 7-9 held-out rows is unstable).
- Figures: 30 of 30 produced.

## 11b. Analyses added in response to peer review

Added after the first external test. Internal results use the same 25 outer folds as every other model; the external rows are a second, recorded use of GSE126712 (see the lock file and the audit trail).

Internal nested CV (mean over 25 outer folds):

| model | balanced_accuracy_mean | roc_auc_mean | mcc_mean | log_loss_mean | mean_size | stability |
|---|---|---|---|---|---|---|
| XDOSENET | 1.000 | 1.000 | 1.000 | 0.005 | 14.160 | 0.854 |
| EN | 0.978 | 0.971 | 0.941 | 0.263 | 3.080 | 0.399 |
| XD_noXIC | 0.990 | 1.000 | 0.986 | 0.027 | 16.200 | 0.671 |
| EN_noXIC | 0.923 | 0.967 | 0.855 | 0.490 | 60.120 | 0.220 |
| XIST_ONLY | 1.000 | 1.000 | 1.000 | 0.090 | 1.000 | 1.000 |
| PAR1_MEAN | 0.898 | 0.977 | 0.773 | 0.412 | 0.000 |  |
| EN_PARescape | 1.000 | 1.000 | 1.000 | 0.008 | 14.840 | 0.660 |
| XD_PARescape | 1.000 | 1.000 | 1.000 | 0.005 | 15.320 | 0.775 |
| EN_PARescape_noXIC | 1.000 | 1.000 | 1.000 | 0.015 | 15.320 | 0.710 |
| XD_PARescape_noXIC | 1.000 | 1.000 | 1.000 | 0.017 | 15.560 | 0.705 |

Scores with no fitting at all (sign fixed in advance; all GSE46687 samples): XIST ROC-AUC 1.000, PAR1_mean ROC-AUC 0.985.

Soft weighting versus a hard filter (dosage prior minus w = 1 on the same PAR + escape gene set):

| model | reference | metric | fold_mean_difference | corrected_t_p | pooled_difference | boot_low | boot_high |
|---|---|---|---|---|---|---|---|
| XD_PARescape | EN_PARescape | balanced_accuracy | 0.000 |  | 0.000 | 0.000 | 0.000 |
| XD_PARescape | EN_PARescape | roc_auc | 0.000 |  | 0.000 | 0.000 | 0.000 |
| XD_PARescape | EN_PARescape | mcc | 0.000 |  | 0.000 | 0.000 | 0.000 |
| XD_PARescape | EN_PARescape | log_loss | -0.003 | 0.385 | -0.003 | -0.006 | -0.001 |
| XD_PARescape | EN_PARescape | brier | -0.000 | 0.525 | -0.000 | -0.000 | -0.000 |
| XD_PARescape_noXIC | EN_PARescape_noXIC | balanced_accuracy | 0.000 |  | 0.000 | 0.000 | 0.000 |
| XD_PARescape_noXIC | EN_PARescape_noXIC | roc_auc | 0.000 |  | 0.000 | 0.000 | 0.000 |
| XD_PARescape_noXIC | EN_PARescape_noXIC | mcc | 0.000 |  | 0.000 | 0.000 | 0.000 |
| XD_PARescape_noXIC | EN_PARescape_noXIC | log_loss | 0.002 | 0.755 | 0.002 | -0.002 | 0.007 |
| XD_PARescape_noXIC | EN_PARescape_noXIC | brier | 0.001 | 0.656 | 0.001 | -0.000 | 0.002 |

| model | stability_dosage | low_dosage | high_dosage | stability_w1 | low_w1 | high_w1 |
|---|---|---|---|---|---|---|
| XD_PARescape | 0.775 | 0.714 | 0.837 | 0.660 | 0.563 | 0.758 |
| XD_PARescape_noXIC | 0.705 | 0.664 | 0.746 | 0.710 | 0.655 | 0.765 |

E7 with 1,000 shuffles per scheme (fixed alpha=0.5, lambda ratio=0.2, C=10; the real prior evaluated with the same protocol):

| scheme | metric | xdosenet | elastic_net_w1 | null_mean | null_q95 | shuffles_at_least_as_good | empirical_p |
|---|---|---|---|---|---|---|---|
| genome | balanced_accuracy_mean | 1.000 | 0.938 | 0.950 | 0.981 | 5 | 0.006 |
| genome | pooled_roc_auc | 1.000 | 0.962 | 0.967 | 1.000 | 52 | 0.053 |
| genome | pooled_log_loss | 0.005 | 0.499 | 0.328 | 0.062 | 0 | 0.001 |
| genome | stability | 0.912 | 0.423 | 0.573 | 0.693 | 0 | 0.001 |
| genome | mean_jaccard | 0.851 | 0.289 | 0.414 | 0.541 | 0 | 0.001 |
| chrX | balanced_accuracy_mean | 1.000 | 0.938 | 0.978 | 1.000 | 137 | 0.138 |
| chrX | pooled_roc_auc | 1.000 | 0.962 | 0.988 | 1.000 | 488 | 0.489 |
| chrX | pooled_log_loss | 0.005 | 0.499 | 0.121 | 0.013 | 0 | 0.001 |
| chrX | stability | 0.912 | 0.423 | 0.685 | 0.803 | 0 | 0.001 |
| chrX | mean_jaccard | 0.851 | 0.289 | 0.535 | 0.679 | 0 | 0.001 |

Reviewer baselines on GSE126712:

| model | label | n_features | roc_auc | balanced_accuracy | specificity | brier |
|---|---|---|---|---|---|---|
| XIST_ONLY | XIST alone + LR | 1 | 1.000 | 1.000 | 1.000 | 0.011 |
| PAR1_MEAN | Mean PAR1 expression + LR | 1 | 1.000 | 0.643 | 0.286 | 0.179 |
| EN_PARescape | Elastic Net, PAR + escape only, w = 1 | 22 | 1.000 | 0.536 | 0.071 | 0.366 |
| XD_PARescape | X-DoseNet, PAR + escape only | 20 | 1.000 | 0.536 | 0.071 | 0.436 |
| EN_PARescape_noXIC | Elastic Net, PAR + escape without XIC, w = 1 | 20 | 1.000 | 0.536 | 0.071 | 0.430 |
| XD_PARescape_noXIC | X-DoseNet, PAR + escape without XIC | 19 | 1.000 | 0.500 | 0.000 | 0.506 |
| XIST_unfitted | XIST score, no fitting | 1 | 1.000 |  |  |  |
| PAR1_mean_unfitted | PAR1_mean score, no fitting | 20 | 1.000 |  |  |  |

Where each frozen E8 model put its weight (training fit only; no external labels):

| model | importance | n_features | share_XIST_TSIX_JPX | share_PAR_escape | share_autosomal | top_features |
|---|---|---|---|---|---|---|
| LR | abs coefficient | 50 | 0.031 | 0.117 | 0.855 | XIST;ATP1A1;TUFM;TULP4;HDAC5 |
| RF | impurity | 50 | 0.020 | 0.120 | 0.873 | ASMTL;HDAC5;WRNIP1;ATG9A;UBXN1 |
| XGB | gain | 200 | 0.768 | 0.768 | 0.232 | XIST;TAPBP;WDR81;ASMTL;MAP7D1 |
| LASSO | abs coefficient | 7 | 0.176 | 0.433 | 0.567 | XIST;HDAC5;VPS54;ASMTL;WRNIP1 |
| RFE | abs coefficient | 50 | 0.027 | 0.113 | 0.887 | HDAC5;XIST;TUFM;CD81;MAP7D1 |
| EN | abs coefficient | 10 | 0.140 | 0.327 | 0.673 | XIST;VPS54;HDAC5;WRNIP1;SLC25A6 |
| XDOSENET | abs coefficient | 20 | 0.116 | 1.000 | 0.000 | XIST;SLC25A6;PUDP;ASMTL;AKAP17A |
| EN_noXIC | abs coefficient | 8 | 0.000 | 0.105 | 0.895 | VPS54;WRNIP1;HDAC5;TAPBP;PSMA1 |
| XD_noXIC | abs coefficient | 19 | 0.000 | 1.000 | 0.000 | ASMTL;AKAP17A;PUDP;SLC25A6;CD99P1 |


## 12. Audit trail

Each item below is read from a file written by the pipeline or by the test suite. 'PASS' means the recorded evidence meets the requirement; 'NOTE' means it was met with a qualification; 'FAIL' means it was not.

| area | check | status | evidence |
|---|---|---|---|
| Labels | GSE46687: every sample resolved from the GEO karyotype field | PASS | 36 included (TS 26, control 10), 0 excluded by rule, 0 unresolved |
| Labels | GSE46687: labels cross-checked against independent metadata fields | PASS | soft_record: agree 36, title_check: agree 36, description_check: agree 36 |
| Samples | GSE46687: duplicate accessions, identical profiles, r > 0.9999, repeated individuals | PASS | none found |
| Scale | GSE46687: value scale inspected before any transform | PASS | detected linear (max 113942 is far above any log2 intensity); declared linear; log2(x+1) applied once, with a guard that refuses already-logged data |
| Labels | GSE126712: every sample resolved from the GEO karyotype field | PASS | 27 included (control 14, TS 13), 43 excluded by rule, 0 unresolved |
| Labels | GSE126712: exclusions documented with reasons | PASS | 13 × 46,XY male control: not part of the 45,X versus 46,XX comparison; 14 × 47,XXY Klinefelter: not part of the 45,X versus 46,XX comparison; 16 × not an expression sample (requires {'title': 'RNA-Seq'}) |
| Labels | GSE126712: labels cross-checked against independent metadata fields | PASS | soft_record: agree 27, title_check: not informative 27 |
| Samples | GSE126712: duplicate accessions, identical profiles, r > 0.9999, repeated individuals | PASS | none found |
| Scale | GSE126712: value scale inspected before any transform | PASS | detected linear (max 212213 is far above any log2 intensity); declared tpm; no log transform; converted to within-sample rank-normal scores for the frozen E8 pipeline |
| QC | GSE46687: outliers flagged and retained, never dropped | PASS | 5 flagged: GSM1134025 (control, rz_PC2, robust z 3.9), GSM1134026 (TS, rz_PC1, robust z -37.0), GSM1134028 (TS, rz_PC2, robust z 3.5), GSM1134029 (TS, rz_PC2, robust z 4.0), GSM1134043 (TS, rz_PC2, robust z 4.5); all retained (outliers_log2.csv) |
| Mapping | GSE46687: GPL570 probe sets mapped to current HGNC symbols | PASS | 41664 unique, 1701 multi-gene (not used at gene level), 11310 unmapped; 19963 genes |
| Batch | GSE46687: scan batch versus karyotype | NOTE | groups completely confounded with scan date; spike-in-only model AUC 0.92 (section 3). Reported, not corrected (correction is impossible) |
| Solver | nested_cv: Eq. (4) fits reached the KKT tolerance | PASS | 75/75 selected fits converged; max KKT violation 2.0e-05 (relative tolerance 1e-6 x max(1, lambda)) |
| Solver | ablation: Eq. (4) fits reached the KKT tolerance | PASS | 375/375 selected fits converged; max KKT violation 2.8e-05 (relative tolerance 1e-6 x max(1, lambda)) |
| Solver | sensitivity: Eq. (4) fits reached the KKT tolerance | PASS | 125/125 selected fits converged; max KKT violation 3.0e-05 (relative tolerance 1e-6 x max(1, lambda)) |
| Solver | rank_bridge: Eq. (4) fits reached the KKT tolerance | PASS | 125/125 selected fits converged; max KKT violation 2.0e-05 (relative tolerance 1e-6 x max(1, lambda)) |
| Splits | Identical outer folds for every model, sample IDs recorded | PASS | 25 outer folds, 36 samples each, seed 42 (outer_fold_assignments.csv) |
| Annotation | Sources, versions and hashes recorded | PASS | 11 sources with SHA-256 (GRCh38); missing: none |
| Annotation | Prior free of evaluation-cohort information | PASS | excluded: Liang 2026 [24] (derived from GSE46687 and GSE126712 (training and external cohorts)); Zhang 2020 [13] (derived from GSE126712 (external cohort)); Qi 2023 [20] (derived from GSE46687 (training cohort)); Xue 2022 [21] (derived from GSE46687 (training cohort)); Sim 2025 [22] (uses GSE46687) |
| External | GSE126712 scored once with a frozen bundle | NOTE | 4 recorded run(s); first 2026-12-09T07:39:15+00:00; frozen bundle SHA-256 c7b7856f09108f6d… |
| External | Frozen before scoring; same configuration | PASS | frozen 2026-12-09T07:39:15+00:00, scored 2026-12-09T07:39:22+00:00, config 0ca8aab6e8d6 |
| Reproducibility | All model stages ran with one scientific configuration | PASS | config hash(es): ['0ca8aab6e8d6']; package versions in reproducibility_manifest.json |

Automated tests, run 2026-12-15T11:38:26.911139+05:30: 47 passed, 0 failed, 0 skipped of 47.

| safeguard | test | result |
|---|---|---|
| Eq. (4): w = 1 reproduces ordinary Elastic Net | `test_all_weights_one_is_ordinary_elastic_net` (1 case) | PASS |
| Eq. (4): smaller w_j makes a feature cheaper to keep | `test_smaller_penalty_makes_feature_cheaper_to_keep` (1 case) | PASS |
| Eq. (4): KKT optimality conditions hold | `test_kkt_conditions_hold` (1 case) | PASS |
| Test rows cannot change any fitted model (X-DoseNet, EN, LR, RFE) | `test_test_rows_cannot_change_the_fitted_model` (4 cases) | PASS |
| Scaling and imputation use training rows only | `test_scaling_and_imputation_use_training_rows_only` (1 case) | PASS |
| Probe-to-gene choice uses training means only | `test_probe_collapse_uses_training_means` (1 case) | PASS |
| Model code cannot read full-data DE results | `test_differential_expression_is_not_imported_by_models` (1 case) | PASS |
| External roles refused for model development | `test_non_training_roles_are_refused` (1 case) | PASS |
| No sample shared between cohorts | `test_no_sample_overlap_between_cohorts` (1 case) | PASS |
| Second external run blocked by the lock | `test_lock_blocks_a_second_external_run` (1 case) | PASS |
| External scaling is per sample | `test_rank_scaling_is_per_sample` (1 case) | PASS |
| GSE46687 labels agree with GEO records | `test_gse46687_labels_match_geo` (1 case) | PASS |
| GSE126712 labels and exclusions | `test_gse126712_labels` (1 case) | PASS |
| Unresolved karyotypes stop preparation | `test_unknown_karyotype_blocks_preparation` (1 case) | PASS |
| Duplicate samples detected | `test_duplicate_samples_are_found` (1 case) | PASS |
| Unsupported files give clear errors | `test_unsupported_file_type_gives_clear_error` (1 case) | PASS |
| Archive path traversal rejected | `test_archive_traversal_is_rejected` (1 case) | PASS |
| Same seed gives identical results | `test_same_seed_same_results` (1 case) | PASS |
| Annotation sources and versions saved | `test_annotation_sources_and_versions_saved` (1 case) | PASS |

Implementation choices and decisions taken before results were seen: `docs/METHODS_NOTES.md`.

