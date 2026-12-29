# Implementation notes: how the paper's methods are implemented

The paper (the X-DoseNet manuscript, not included in this repository) is the specification. This file records every point where the paper leaves a
choice open, the choice made and who made it. No part of the proposed methodology was replaced.

## Decisions taken with the study owner before results were seen

| Topic | Paper | Implementation |
|---|---|---|
| Feature unit for E1–E7 | baseline uses 54,675 probe sets; Eqs. (2)–(4) are per gene | gene level; each gene is represented by its probe with the highest **training-fold** mean |
| E8 scaling across platforms | "frozen pipeline applied once" | within-sample rank-normal scores over genes measured in both cohorts, then training-fold scaling; every external sample processed alone |
| Annotation downloads, R install | not specified | approved |

## Choices fixed in `configs/model.yaml` before any model was evaluated

- **Equation (4)**: implemented exactly, log-likelihood summed over samples, unpenalised intercept, w_j on the L1 term only.
  Solver: FISTA with restart on an active set, convergence by the full KKT conditions (relative tolerance 1e-6).
  Verified against scikit-learn's SAGA elastic net (w_j = 1) to ~1e-7 (`tests/test_weighted_elastic_net.py`).
- **Penalty**: w_g = max(0.1, 1 / (1 + κ S_g B_g)), κ = 1. Genes without dosage evidence (S_g = 0) get exactly w_g = 1.
  Sensitivity for κ ∈ {0, 0.5, 1, 2, 4} is reported; no κ is chosen from it.
- **S_g** (dosage evidence): XIST (inactive-X-only transcript) and PAR1 = 1.0; catalogue escape with blood Xi-expression
  ratio ≥ 0.10 in Tomofuji 2024 = 1.0; catalogue escape without blood data = 0.75; escape measured low in blood = 0.5;
  variable escape 0.75 / 0.4 / 0.2 by the same rule; PAR2 = 0.4; no catalogue status but blood ratio ≥ 0.10 = 0.4;
  catalogue inactive but blood ratio ≥ 0.10 = 0.25; subject, unresolved, autosomal = 0.
  Catalogue: Tukiainen 2017 Suppl. Table 13 (reported status), with Suppl. Table 1 (Carrel & Willard 2005; Cotton 2013)
  when Table 13 has no call. X genes without a call stay `unresolved_X`, never `subject`.
- **B_g** (literature relevance): 1 + 0.25 × (number of independent Turner-syndrome papers naming the gene, capped at 4).
  Sources: Gravholt 2024 [1], Rajpathak 2014 [14], Byun 2025 [16], Suntharalingham 2025 [17], Just 2025 [18].
  **Excluded** because they analysed GSE46687 or GSE126712: Liang 2026 [24], Zhang 2020 [13], Qi 2023 [20], Xue 2022 [21],
  Sim 2025 [22]. Using them would put evaluation-cohort information into the prior.
- **A_g** in D_g = A_g S_g B_g: |log2 fold change|. D_g is reported descriptively; it is never used for model input,
  because A_g is learned from labels.
- **Eq. (3) D_c(i)**: computed inside each fold with training-fold scaling (`XD_DC` ablation adds them as unpenalised
  inputs to the final logistic regression).
- **Nested CV**: 5×5 repeated stratified outer folds (seed 42, identical for every model), 5-fold inner CV for tuning;
  inner score = class-balanced log loss (AUC saturates with ~8 training controls). Threshold 0.5, not tuned.
- **Grids**: Elastic Net α ∈ {0.2, 0.5, 0.8}, λ = {0.8 … 0.05} × λ_max(fold), final LR C ∈ {0.1, 1, 10};
  LASSO the same with α = 1; RFE sizes {20, 50, 100}; ANOVA-k {50, 100, 200} for LR/SVM/RF/XGBoost.
- **E7**: 30 shuffles of w across all measured genes and 30 across X-linked genes only.
- **E8 secondary models**: Elastic Net and X-DoseNet without XIST/TSIX/JPX, declared before the external test because
  XIST alone nearly determines the karyotype (paper, Discussion).

## Findings about the data that qualify the results

1. **Scan batch is confounded with karyotype in GSE46687.** CEL headers show all 10 controls scanned on 25–27 Oct 2005 and
   all 26 TS arrays on four dates in 2006–2008. Bacterial spike-in probes alone predict karyotype (see
   `results/tables/GSE46687/batch_diagnostics.csv`). Nothing in the methods was changed; the report states this limit.
2. **GSE126712** lists 13 samples with `chromosomes: XO` (the paper says 14) and 14 with `XX` among its RNA-seq records.
   It also contains XY and XXY samples, excluded by an explicit rule.
3. **Deposited GSE46687 values** are linear (max ≈ 114,000), as the paper says. The paper's baseline is reproduced on that
   scale; all new analyses use log2(x + 1), applied once with a guard that refuses already-logged data.
4. **GSE264742 / GSE271780** are cultured iPSC-derived cells (neural crest, granulosa) with few donors. They are used only
   for direction-of-change context of signature genes, never as samples.

## Analyses added in response to peer review (December 2026)

Run with `python run.py reviewer` after the main pipeline.

- Baselines (`evaluation/reviewer.py`, `models/simple_baselines.py`): XIST alone + LR; unweighted mean of the 20 measured
  PAR1 genes + LR; scores with no fitting (−XIST, −mean PAR1); Elastic Net restricted to PAR + escape genes with w = 1,
  matched to X-DoseNet on the same genes, with and without XIST/TSIX/JPX. Same 25 outer folds as every other model.
- E7 with 1,000 shuffles per scheme (`evaluation/permutation_fixed.py`), fixed at X-DoseNet's modal hyperparameters
  (alpha 0.5, lambda 0.2 x lambda_max, C 10), with the real prior evaluated under the same protocol.
- Transfer diagnostics: where each frozen E8 model put its weight (training fit only).
- The baselines were scored on GSE126712 after the primary test. This is a second use of the external cohort, recorded
  in `results/models/GSE46687/E8_LOCK_GSE126712.json` with its reason; the original E8 files are unchanged.
- Corrections: GSE126712 is PBMC RNA-seq from girls with TS and controls (Zhang et al. 2020, PNAS 117:4864); one enrolled
  participant with two X chromosomes was excluded by the original authors, hence 13 XO samples. GSE46687 was deposited by
  Cheng, Zhou and Bondy (NICHD) and re-analysed by Wang et al. 2020 (Front Endocrinol 11:104).

## Pre-submission robustness analyses (`python run.py robustness`)

Added after an internal pre-submission review; all use the same 25 outer folds as the main analysis.

- **B_g = 1**: the prior with S_g only, so no literature count enters (`XD_B1`, `XD_B1_noXIC`). The five B_g studies
  (Gravholt 2024, Rajpathak 2014, Byun 2025, Suntharalingham 2025, Just 2025) analysed neither study cohort; this
  run shows the conclusions do not depend on them.
- **Prior-source variants**: S_g from blood scLinaX calls only (`XD_Sblood`) and from catalogue calls only
  (`XD_Scatalogue`).
- **Learned weights** (`FWEL`, `FWEL_noXIC`): a fwelnet-style feature-weighted Elastic Net. Features of features are
  indicators of PAR, escape, variable, subject and unresolved-X classes plus min(n_sources, 4)/4. For each lambda,
  up to five alternations of (fit beta; one backtracking gradient step on log sum_j w_j(theta)|beta_j|), theta
  warm-started along the path. As in Eq. (4) the weights scale the L1 term only, unlike the original fwelnet.
- **Matched-k stability**: each fold's path at its tuned alpha is followed until k in {5, 10, 15, 20} genes are
  nonzero; the k largest |beta| are kept.
- **Grouped SHAP**: per held-out sample, SHAP values summed within an XCI class, absolute value, averaged over all
  (fold, sample) pairs (a class with no selected gene contributes 0).
- **Within-sample rank score** (post hoc, third recorded use of GSE126712): mean within-sample rank fraction of
  positive-coefficient genes minus that of negative-coefficient genes from the frozen X-DoseNet signature; threshold
  = midpoint of the GSE46687 class means. The first attempt stopped on a coding error after scoring and before any
  output was written; the lock entry records this and the single rerun.

Outputs: `results/tables/GSE46687/robustness_*.csv`, `results/tables/GSE126712/external_rank_score.csv`,
`results/figures/png/robustness_stability.png`.

## Second editorial review (December 2026)

- **XIST is its own reporting class** (`evidence_scoring.with_report_class`). XIST is transcribed only from the inactive X;
  escape genes are expressed from both X chromosomes. Its evidence score (S = 1) and every model are unchanged. Two E6
  ablations separate the two: escape genes removed with XIST kept, and XIST alone removed.
- **Cause of the external threshold failure** (`python run.py calibration-shift`, post hoc, recorded in the lock file).
  This corrects the earlier note, which attributed the shift to RNA-seq zeros. Gene-specific array-to-sequencing offsets
  account for 91% of the variance of the external z-scores; none of the signature genes is zero in an external control;
  tying the lowest 22% of ranks in held-out training samples changes nothing; and standardising each gene with the
  external cohort's own mean and SD, without labels, restores the 0.5 threshold for X-DoseNet but not for the Elastic Net.
- **Solver check**: with unequal w_j on the L1 term, the solver matches SciPy L-BFGS-B on a split-variable form of the same
  objective (`tests/test_weighted_elastic_net.py`), and differs from the glmnet convention that also scales the ridge term.
