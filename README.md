# X-DoseNet

**A Dosage-Aware Explainable Machine Learning Framework for Identifying Turner Syndrome-Associated Transcriptomic Signatures**

This repository implements the seven-stage X-DoseNet framework and runs it on the
public cohorts GSE46687 (development, PBMC microarray) and GSE126712 (independent test, PBMC RNA-seq from girls with TS and controls; Zhang et al. 2020). It is a
research tool. It is not clinically validated and is not a substitute for karyotyping.

Results: [`results/reports/final_summary_report.md`](results/reports/final_summary_report.md) ·
Setup: [`docs/WINDOWS_SETUP.md`](docs/WINDOWS_SETUP.md) · Implementation choices: [`docs/METHODS_NOTES.md`](docs/METHODS_NOTES.md) ·
Reproducing the paper: [`docs/REPRODUCE.md`](docs/REPRODUCE.md)

## Quick start (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

```powershell
python scripts\download_annotations.py
```

Put the GEO files listed under [Data](#data) in `data\raw`, then run:

```powershell
python run.py all --dataset GSE46687
```

On Linux/macOS use `python3 -m venv .venv` and `source .venv/bin/activate`; the commands are otherwise identical.

## Data

All expression data are public in NCBI GEO and are not stored in this repository. Download these files from
`https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=<accession>` (supplementary files and series matrix) into `data/raw/`:

| Accession | Role | Files |
|---|---|---|
| GSE46687 | model development (PBMC, GPL570 microarray, 26 × 45,X, 10 × 46,XX) | `GSE46687_series_matrix.txt.gz`, `GSE46687_family.soft.gz`, `GSE46687_RAW.tar` (CEL headers for the scan-date audit) |
| GSE126712 | external test, used once (PBMC RNA-seq, 13 × 45,X, 14 × 46,XX) | `GSE126712_RAW.tar`, `GSE126712_family.soft.gz` |
| GSE264742 | context only (direction of change) | `GSE264742_counts.csv.gz`, `GSE264742_DEG.csv.gz`, `GSE264742_family.soft.gz` |
| GSE271780 | context only (direction of change) | `GSE271780_series_matrix.txt.gz`, `GSE271780_condition_*_result.csv.gz` |

Annotation sources (GENCODE, HGNC, XCI catalogues, scLinaX blood escape calls, gene sets, STRING) are fetched by
`scripts/download_annotations.py`; the derived tables `data/annotations/gene_annotation.csv` and
`data/annotations/literature_relevance.csv` (the gene counts behind B_g, with the five source studies and a short
snippet per count) are included. `scripts/build_literature_relevance.py` rebuilds the latter from the source PDFs,
which are not redistributed.

The external cohort is protected by a lock file: `results/models/<train>/E8_LOCK_<external>.json` records every use
with its reason (primary test; simple reference baselines; post-hoc rank score).

## The seven stages

| Stage | Module | What it does |
|---|---|---|
| 1 Preprocessing | `preprocessing/` | GEO series matrix + SOFT ingestion, field-based karyotype labels cross-checked against SOFT records, titles and descriptions; duplicate detection; GPL570 probe-to-HGNC mapping; scale check and guarded log2(x+1); PCA, sample correlation, robust outlier flags (flagged, never dropped); CEL scan-date batch audit |
| 2 Differential expression | `differential_expression/` | Welch + Benjamini–Hochberg (paper baseline) and limma via R; descriptive only, never read by model code |
| 3 Dosage features | `annotation/` | GRCh38 coordinates (GENCODE v47), PAR1/PAR2, XCI status (Tukiainen 2017; Carrel & Willard; Cotton), blood escape (Tomofuji 2024 scLinaX), S_g, B_g, D_g = A_g·S_g·B_g, per-sample D_c(i), full provenance |
| 4 Feature selection | `feature_selection/` | FS-1 LASSO, FS-2 RFE, FS-3 dosage-weighted Elastic Net solving Eq. (4) exactly; stability (Jaccard, Nogueira) |
| 5 Classification | `models/` | LR, SVM (RBF), RF, XGBoost, X-DoseNet (FS-3 + regularised LR) |
| 6 Explainability | `explainability/` | fold-wise SHAP on held-out and training rows, gene rankings, category shares, SHAP vs DE, and the paper's all-sample RF SHAP (labelled descriptive) |
| 7 Biology | `biology/` | GO/KEGG/Reactome over-representation (GPL570 universe), pre-ranked GSEA, XCI-category Fisher tests, STRING v12 network, context-cohort concordance |

Evaluation (`evaluation/`): repeated stratified nested CV with identical outer splits for all models, every learned step
inside the training fold, E1–E8, ablations, prior permutation control, prior-strength sensitivity, a locked one-time
external test, batch negative controls, and a reproduction of the paper's fixed baseline.

## Experiments

| ID | Experiment | Command |
|---|---|---|
| E1–E3, XGBoost | LR, RF, SVM, XGBoost (ANOVA-k inside folds) | `train --models all` |
| FS-1, FS-2 | LASSO + LR, RFE + LR | `train --models all` |
| E4 / E5 | Elastic Net (w = 1) / X-DoseNet | `train --models xdosenet` |
| E6 | ablations: no dosage genes, no PAR, no escape, no variable, no subject, no XIST/TSIX/JPX, autosomal-only, X-only, PAR+escape-only, + D_c scores | `ablation` |
| sensitivity | κ ∈ {0, 0.5, 1, 2, 4} | `ablation` |
| E7 | 30 genome-wide + 30 X-only shuffles of w | `permutation` |
| E8 | frozen models on GSE126712, once | `validate --dataset GSE126712` |
| baseline | fixed probe-level baseline on linear probe sets | `train --models baseline` |
| reference baselines | XIST alone, mean PAR1, Elastic Net on PAR + escape with w = 1; 1,000-shuffle E7 | `reviewer` |
| robustness | B_g = 1 and prior-source variants, learned weights (fwelnet-style), matched-k stability, grouped SHAP, post-hoc rank score on GSE126712 | `robustness` |
| threshold failure | score distributions, zeros and ties, label-free re-standardisation, fold refits | `calibration-shift` |
| external check | rescores the committed frozen models and compares with the committed table | `verify-external --refit` |

## Supported inputs

CSV/TSV/TXT, XLSX/XLS, GEO series matrix, GEO SOFT, GEO RAW tar (RSEM gene results; CEL headers), TAR/TAR.GZ/ZIP/GZ
(safe nested extraction), H5AD, HDF5 (incl. 10x), 10x MTX directories, precomputed DE tables (context only), FASTQ
manifests (validated and refused as expression with quantification instructions). CEL summarisation uses
`scripts/run_rma.R` (needs `affy` and the chip CDF package). Identifier types: Affymetrix probes, HGNC symbols,
Ensembl (including `ENSGR` PAR-Y copies), Entrez, RefSeq. Orientation is detected from identifiers and must be set
explicitly when ambiguous.

## Tests

```powershell
python -m pytest -q
```

Covers Eq. (4) against scikit-learn, the penalty direction, KKT optimality, leakage (corrupted test rows cannot change
any fitted object), training-only scaling/imputation/probe collapse, external isolation and the E8 lock, GEO label
checks, duplicates, unsupported formats, archive safety, reproducibility, resume, cache invalidation and annotation
provenance. Synthetic data appear only in tests and are labelled as such.

## Layout

```
configs/          default.yaml, model.yaml (all scientific settings), datasets.yaml, datasets.d/, label_overrides.csv
data/raw          downloaded inputs          data/processed   prepared datasets
data/annotations  gene_annotation.csv, literature_relevance.csv, provenance JSON, sources/
src/xdosenet/     package (ingestion, preprocessing, annotation, differential_expression, feature_selection,
                  models, evaluation, explainability, biology, visualization, reporting, cli.py)
scripts/          annotation download, literature relevance builder, R scripts
tests/            pytest suite
results/          tables, figures (PNG+PDF), figure_data, models, logs, reports
```

## Citation and licence

If you use this code, please cite the accompanying manuscript (details will be added on publication).
Licence: MIT (see [LICENSE](LICENSE)). Copyright (c) 2026 Dharini KH.
