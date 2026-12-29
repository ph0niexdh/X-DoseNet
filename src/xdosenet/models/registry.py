"""All experiments by name."""
from __future__ import annotations

import numpy as np

from .base import ModelSpec
from .logistic_regression import LogisticSpec
from .random_forest import RandomForestSpec
from .svm import SVMSpec
from .xdosenet import ElasticNetSpec, RFESpec
from .xgboost_model import XGBoostSpec


# Module-level filters keep the specs picklable for worker processes.
def autosomal_only(names, cat, chrom):
    return cat == "autosomal"


def xlinked_only(names, cat, chrom):
    return chrom == "X"


def par_escape_only(names, cat, chrom):
    return np.isin(cat, ["PAR", "escape"])


def without_par(names, cat, chrom):
    return cat != "PAR"


def without_escape(names, cat, chrom):
    return cat != "escape"


def without_escape_keep_xist(names, cat, chrom):
    """Conventional escape genes removed; XIST, which is made only by the inactive X, is kept."""
    return (cat != "escape") | (names == "XIST")


def without_xist_only(names, cat, chrom):
    return names != "XIST"


def without_variable(names, cat, chrom):
    return cat != "variable"


def without_subject(names, cat, chrom):
    return cat != "subject"


def without_xist(names, cat, chrom):
    return ~np.isin(names, ["XIST", "TSIX", "JPX"])


def without_dosage_genes(names, cat, chrom):
    return ~np.isin(cat, ["PAR", "escape", "variable"])


def core_specs() -> dict[str, ModelSpec]:
    """E1-E5 plus FS-1, FS-2 and XGBoost."""
    s = [LogisticSpec("LR", "E1 Logistic regression"), RandomForestSpec("RF", "E2 Random forest"),
         SVMSpec("SVM", "E3 SVM (RBF)"), XGBoostSpec("XGB", "XGBoost"),
         ElasticNetSpec("LASSO", "FS-1 LASSO + LR", use_weights=False, lasso=True),
         RFESpec("RFE", "FS-2 RFE + LR"),
         ElasticNetSpec("EN", "E4 Elastic Net + LR", use_weights=False),
         ElasticNetSpec("XDOSENET", "E5 X-DoseNet", use_weights=True)]
    return {m.name: m for m in s}


def ablation_specs() -> dict[str, ModelSpec]:
    """E6 and the feature-set ablations. w=1 is E4 and is referenced from there, not rerun."""
    s = [ElasticNetSpec("XD_DC", "X-DoseNet + category scores", True, category_scores=True),
         ElasticNetSpec("XD_noDosageGenes", "No PAR/escape/variable genes", True, gene_filter=without_dosage_genes),
         ElasticNetSpec("XD_noPAR", "Without PAR", True, gene_filter=without_par),
         ElasticNetSpec("XD_noEscape", "Without escape", True, gene_filter=without_escape),
         ElasticNetSpec("XD_noEscapeKeepXIST", "Without escape genes, XIST kept", True, gene_filter=without_escape_keep_xist),
         ElasticNetSpec("XD_noXIST", "Without XIST only", True, gene_filter=without_xist_only),
         ElasticNetSpec("XD_noVariable", "Without variable", True, gene_filter=without_variable),
         ElasticNetSpec("XD_noSubject", "Without subject", True, gene_filter=without_subject),
         ElasticNetSpec("XD_noXIC", "Without XIST/TSIX/JPX", True, gene_filter=without_xist),
         ElasticNetSpec("EN_noXIC", "Elastic Net without XIST/TSIX/JPX", False, gene_filter=without_xist),
         ElasticNetSpec("EN_autosomal", "Autosomal genes only", False, gene_filter=autosomal_only),
         ElasticNetSpec("XD_Xlinked", "X-linked genes only", True, gene_filter=xlinked_only),
         ElasticNetSpec("XD_PARescape", "PAR + escape genes only", True, gene_filter=par_escape_only)]
    return {m.name: m for m in s}


def par_escape_without_xic(names, cat, chrom):
    return np.isin(cat, ["PAR", "escape"]) & ~np.isin(names, ["XIST", "TSIX", "JPX"])


def reviewer_specs(par1_genes: set[str]) -> dict[str, ModelSpec]:
    """Baselines requested in review: is the model needed at all, and does soft weighting beat a hard filter?"""
    from .simple_baselines import GeneScoreSpec
    s = [GeneScoreSpec("XIST_ONLY", "XIST alone + LR", {"XIST"}, mean=False),
         GeneScoreSpec("PAR1_MEAN", "Mean PAR1 expression + LR", par1_genes, mean=True),
         ElasticNetSpec("EN_PARescape", "Elastic Net, PAR + escape only, w = 1", False, gene_filter=par_escape_only),
         ElasticNetSpec("XD_PARescape", "X-DoseNet, PAR + escape only", True, gene_filter=par_escape_only),
         ElasticNetSpec("EN_PARescape_noXIC", "Elastic Net, PAR + escape without XIC, w = 1", False, gene_filter=par_escape_without_xic),
         ElasticNetSpec("XD_PARescape_noXIC", "X-DoseNet, PAR + escape without XIC", True, gene_filter=par_escape_without_xic)]
    return {m.name: m for m in s}
