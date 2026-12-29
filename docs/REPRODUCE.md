# Reproducing the paper

1. Python 3.13 and the exact package versions: `pip install -r requirements-lock.txt` (`requirements.txt` gives the
   minimum versions). R 4.6.2 with limma 4.0.0 is needed only for the descriptive differential expression
   (`Rscript scripts/install_r_packages.R`).
2. Put the GEO files listed in the README in `data/raw/`, then run `python scripts/download_annotations.py`.
3. `python run.py all --dataset GSE46687` runs every internal analysis. Finished stages are resumed after an interruption.
4. `python run.py verify-external --refit` rescores the committed frozen models on GSE126712, compares every metric with the
   committed table, and refits X-DoseNet and the Elastic Net to confirm that the same genes and coefficients come back.
   The primary external test itself is not repeated: `results/models/GSE46687/E8_LOCK_GSE126712.json` records each use of
   the external cohort, its date and its reason.
5. `python scripts/manuscript_figures.py` draws Figures 3 to 6.

After step 3, `git diff --stat results/tables` lists any table that differs from the committed one.

| In the paper | Command | File in `results/tables/` |
|---|---|---|
| Table 1, Figure 4b | `train --models all` | `GSE46687/nested_cv_*.csv` |
| Table 2 | `ablation` | `GSE46687/matched_dosage_comparisons.csv` |
| Table 3, Figure 4a | `ablation` | `GSE46687/ablation_fold_summary.csv` |
| Table 4 | `reviewer`, `robustness` | `GSE46687/reviewer_baselines_*.csv`, `robustness_*.csv` |
| Table 5, Figure 6a,b | `validate`, `reviewer` | `GSE126712/external_metrics.csv`, `external_reviewer_baselines.csv` |
| Section 3.7 diagnostics, Figure 6c,d | `calibration-shift`, `robustness` | `GSE126712/external_shift_*.csv`, `external_rank_score.csv` |
| Section 3.1 batch controls | `differential-expression`, `all` | `GSE46687/batch_diagnostics.csv` |
| Section 3.2, Figure 3 | `differential-expression` | `GSE46687/de_*.csv` |
| E7 | `permutation`, `reviewer` | `GSE46687/permutation_*.csv` |
| Figure 5 | `explain` | `GSE46687/shap/` |
| Section 3.6 | `biology` | `GSE46687/biology/` |
| Tables A1, A2 | `annotate` | `data/annotations/gene_annotation.csv`, `literature_relevance.csv` |

Hyperparameter grids, evidence scores and seeds are in `configs/model.yaml` and `configs/default.yaml`.
