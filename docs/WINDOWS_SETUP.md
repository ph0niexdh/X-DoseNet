# Windows 11 setup and terminal guide

Everything runs locally from PowerShell. No Kaggle account, cloud service or GPU is needed.

## 1. Python

Python 3.11, 3.12 or 3.13 (64-bit). The development machine used 3.13. Check what is installed:

```powershell
py -0
```

If none of 3.11–3.13 is listed, install one from https://www.python.org/downloads/windows/ (tick "Add python.exe to PATH").

## 2. Virtual environment and packages

From the project folder (`X-DoseNet`):

```powershell
py -3.13 -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the activation script, allow local scripts for your user once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

```powershell
python -m pip install --upgrade pip
```

```powershell
pip install -r requirements.txt
```

All packages install as prebuilt Windows wheels; no compiler is needed. About 1 GB of disk space.

## 3. R and limma (Stage 2 limma workflow)

1. Install R for Windows from CRAN (https://cran.r-project.org/bin/windows/base/). A per-user install needs no admin rights:

```powershell
winget install --id RProject.R --scope user
```

2. Install BiocManager and limma into the project-local library `r_library/`:

```powershell
& "$env:LOCALAPPDATA\Programs\R\R-4.6.2\bin\Rscript.exe" --vanilla scripts\install_r_packages.R
```

The pipeline finds `Rscript.exe` on PATH or under `%LOCALAPPDATA%\Programs\R` and `C:\Program Files\R`. To point it elsewhere, set `rscript:` in `configs/default.yaml`. Without R, the Welch analysis still runs and the report states that limma was not run.

## 4. Data and annotation files

Put downloaded GEO files in `data\raw\` (any sub-folder structure works). Then fetch the public annotation sources (HGNC, GENCODE v47, Tukiainen 2017 and Tomofuji 2024 supplements, STRING v12, GO/KEGG/Reactome gene sets; about 160 MB):

```powershell
python scripts\download_annotations.py
```

`data\annotations\literature_relevance.csv` (used for B_g) is included. To rebuild it from your PDF library:

```powershell
python scripts\build_literature_relevance.py --papers "C:\path\to\X-DoseNet Papers"
```

## 5. Running

```powershell
python run.py --help
```

```powershell
python run.py all --dataset GSE46687
```

Single stages, in order:

```powershell
python run.py inspect --data data/raw
python run.py extract --data data/raw
python run.py prepare --dataset GSE46687
python run.py prepare --dataset GSE126712
python run.py annotate --dataset GSE46687
python run.py differential-expression --dataset GSE46687
python run.py train --dataset GSE46687 --models all
python run.py train --dataset GSE46687 --models xdosenet
python run.py ablation --dataset GSE46687
python run.py permutation --dataset GSE46687
python run.py explain --dataset GSE46687
python run.py biology --dataset GSE46687
python run.py validate --dataset GSE126712
python run.py reviewer --dataset GSE46687 --external GSE126712
python run.py report --dataset GSE46687
```

Useful options (before the command name): `-v` (verbose), `-j 4` (worker processes), `--seed 7`, `--results D:\xdn_results`, `--experiment-id myrun`.

### Speed on laptops

Windows 11 runs background worker processes in "efficiency mode" on hybrid CPUs, which roughly halves their speed.
The pipeline opts its own processes out of this (per process, no administrator rights, no system setting changed).
Expected run times on a 10-core laptop with `-j 8`: nested CV ~4 min, ablation ~25 min, permutation control (1,500 fits)
about 1 hour, biology ~10 min. Keep the laptop on mains power; the results do not depend on `-j`.

## 6. Resuming after a failure

Re-run the same command. Each outer fold of every model is saved as soon as it finishes (`results\models\<dataset>\nested_cv\`), and finished stages are recorded in `results\logs\manifests\`. A rerun skips everything whose data and settings are unchanged. Changing any scientific setting in `configs\model.yaml` changes the fingerprint, so affected folds are recomputed rather than reused. `--force` on `train`, `ablation` and `permutation` discards cached folds.

The external test (`validate`) runs once. A lock file in `results\models\GSE46687\` records it; a repeat needs `--override-lock "reason"`, and the reason is stored.

## 7. Where results go

| Folder | Contents |
|---|---|
| `results\tables\<dataset>\` | every CSV table (sample reports, QC, DE, fold metrics, pooled predictions, stability, comparisons) |
| `results\tables\GSE46687\shap\` | fold-wise SHAP tables |
| `results\tables\GSE46687\biology\` | enrichment, GSEA, XCI-category tests, network files (GraphML) |
| `results\figures\png`, `results\figures\pdf` | figures (300 dpi PNG and vector PDF) |
| `results\figure_data\` | the data behind each figure |
| `results\models\` | fold models, frozen E8 bundle, E8 lock |
| `results\reports\final_summary_report.md` | final report |
| `results\reports\reproducibility_manifest.json` | versions, hashes, seeds, stage records |
| `results\logs\` | timestamped logs, per-stage manifests, extraction logs |

## 8. Adding a new dataset

1. Copy its files to `data\raw\<NAME>\` (or keep the GEO accession in the file names).
2. `python run.py inspect --data data/raw` writes `configs\datasets.d\<NAME>.yaml`.
3. Edit that file: set `role` (`training`, `internal_validation`, `external_validation` or `context`), `expression_file`, `metadata_file`, `id_type`, `orientation` if asked, and the `label` field/value map.
4. `python run.py prepare --dataset <NAME>` and read `results\tables\<NAME>\compatibility.json`.

Nothing is retrained automatically when a dataset is added.

## 9. Kaggle (optional)

The same commands work in a Kaggle notebook (`!python run.py all`), with `-j 4`. Kaggle is never required.

Pre-submission robustness analyses (prior variants, learned weights, matched-k stability, grouped SHAP, post-hoc rank
score on the external cohort):

```powershell
python run.py robustness --dataset GSE46687 --external GSE126712
```
