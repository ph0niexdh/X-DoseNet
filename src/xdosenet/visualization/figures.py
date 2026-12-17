"""Generate every figure; a missing input is reported, never silently skipped."""
from __future__ import annotations

from ..annotation.annotation_provenance import load_annotation
from ..config import Config
from ..logging_config import get_logger
from . import biology_plots as B, dosage_plots as D, expression_plots as E, model_plots as M, qc_plots as Q
from .style import SkipFigure, setup

log = get_logger("figures")


def make_all(cfg: Config) -> dict[str, str]:
    setup()
    T, out, dpi = cfg.path("results") / "tables", cfg.path("results") / "figures", cfg["figures"]["dpi"]
    ann = load_annotation(cfg)
    jobs = {
        "01 architecture": lambda: Q.fig_architecture(T, out, dpi), "02 samples": lambda: Q.fig_samples(T, out, dpi),
        "03 PCA": lambda: Q.fig_pca(T, out, dpi), "04 correlation": lambda: Q.fig_correlation(T, out, dpi),
        "05 volcano": lambda: E.fig_volcano(T, out, dpi), "06 heatmap": lambda: E.fig_heatmap(T, out, dpi, cfg),
        "07 top genes": lambda: E.fig_top_genes(T, out, dpi, cfg), "08 chromosomes": lambda: E.fig_chromosome(T, out, dpi),
        "09 XCI categories": lambda: D.fig_xci_distribution(T, out, dpi, ann), "10 XCI expression": lambda: D.fig_xci_expression(T, out, dpi),
        "11 dosage scores": lambda: D.fig_dosage_scores(T, out, dpi), "12 model comparison": lambda: M.fig_model_comparison(T, out, dpi),
        "13 ROC": lambda: M.fig_roc(T, out, dpi), "14 PR": lambda: M.fig_pr(T, out, dpi),
        "15 confusion": lambda: M.fig_confusion(T, out, dpi), "16 calibration": lambda: M.fig_calibration(T, out, dpi),
        "17 learning curve": lambda: M.fig_learning(T, out, dpi), "18 X-DoseNet vs EN": lambda: D.fig_xdosenet_vs_en(T, out, dpi),
        "19 ablation": lambda: D.fig_ablation(T, out, dpi), "20 permutation": lambda: D.fig_permutation(T, out, dpi),
        "21 sensitivity": lambda: D.fig_sensitivity(T, out, dpi), "22 SHAP summary": lambda: M.fig_shap_summary(T, out, dpi),
        "22b SHAP summary no-XIC": lambda: M.fig_shap_summary(T, out, dpi, "XD_noXIC"),
        "23 SHAP ranking": lambda: M.fig_shap_ranking(T, out, dpi), "24 stability": lambda: M.fig_stability(T, out, dpi),
        "25 enrichment": lambda: B.fig_enrichment(T, out, dpi), "26 network": lambda: B.fig_network(T, out, dpi),
        "27 external": lambda: M.fig_external(T, out, dpi), "28 batch": lambda: M.fig_batch(T, out, dpi),
        "29 expression distributions": lambda: E.fig_distributions(T, out, dpi, cfg),
    }
    status = {}
    for k, f in jobs.items():
        try:
            f()
            status[k] = "ok"
        except SkipFigure as e:
            status[k] = f"not produced: {e}"
            log.warning("Figure %s not produced: %s", k, e)
        except Exception as e:  # report and continue with the other figures
            status[k] = f"FAILED: {type(e).__name__}: {e}"
            log.exception("Figure %s failed", k)
    log.info("Figures: %d ok of %d", sum(v == "ok" for v in status.values()), len(status))
    return status
