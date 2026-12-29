"""Figures 9-11 and 18-21: XCI categories, dosage scores, X-DoseNet vs EN, ablation, permutation, sensitivity."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .style import CATEGORY_COLOR, GROUP_COLOR, INK2, MODEL_COLOR, MODEL_LABEL, need, save

CATS = ["PAR", "escape", "variable", "subject", "unresolved_X"]


def fig_xci_distribution(T, out, dpi, ann):
    x = ann[ann["chromosome"] == "X"]
    de = pd.read_csv(need(T / "GSE46687" / "de_limma_gene.csv"), index_col=0)
    meas = x[x.index.isin(de.index)]
    D = pd.DataFrame({"annotated X genes": x["category"].value_counts(), "measured on GPL570": meas["category"].value_counts(),
                      "FDR < 0.05": de[de["fdr"] < 0.05]["category"].value_counts()}).reindex(CATS).fillna(0).astype(int)
    E = x.groupby(["category", "tissue_relevance"]).size().unstack(fill_value=0).reindex(CATS).fillna(0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    w = 0.27
    for i, c in enumerate(D.columns):
        a1.bar(np.arange(len(CATS)) + (i - 1) * w, D[c], w, color=["#2a78d6", "#1baf7a", "#e34948"][i], label=c)
    a1.set_xticks(range(len(CATS)), CATS), a1.set_yscale("log"), a1.set_ylabel("Genes (log scale)"), a1.legend()
    a1.set_title("X-chromosome genes by XCI category")
    bottom = np.zeros(len(E))
    for j, c in enumerate(E.columns):
        a2.bar(E.index, E[c], bottom=bottom, color=["#2a78d6", "#eda100", "#c9c8c2", "#6250d6"][j % 4], edgecolor="white", lw=1.5, label=c)
        bottom += E[c].to_numpy()
    a2.set_ylabel("Genes"), a2.legend(fontsize=7), a2.set_title("Evidence available for blood (PBMC)")
    return save(fig, out, "fig09_xci_category_distribution", {"counts": D, "evidence": E}, dpi)


def fig_xci_expression(T, out, dpi):
    de = pd.read_csv(need(T / "GSE46687" / "de_limma_gene.csv"), index_col=0)
    cats = CATS + ["autosomal"]
    data = [de.loc[de["category"] == c, "log2_fold_change"].dropna() for c in cats]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bp = ax.boxplot(data, positions=range(len(cats)), showfliers=False, widths=0.6, patch_artist=True, medianprops=dict(color="#0b0b0b"))
    for p, c in zip(bp["boxes"], cats):
        p.set_facecolor(CATEGORY_COLOR[c]), p.set_alpha(0.75)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(cats)), [f"{c}\n(n={len(v)})" for c, v in zip(cats, data)])
    ax.set_ylabel("log2 FC (TS - control)"), ax.set_title("Expression change by class (XIST, one gene, not shown)")
    rows = pd.DataFrame({"category": cats, "n": [len(v) for v in data], "median_log2fc": [v.median() for v in data],
                         "fraction_down": [(v < 0).mean() for v in data]})
    return save(fig, out, "fig10_xci_category_expression", rows, dpi)


def fig_dosage_scores(T, out, dpi):
    s = pd.read_csv(need(T / "GSE46687" / "dosage_category_scores_descriptive.csv"), index_col=0)
    cats = [c for c in ("PAR", "escape", "variable", "subject", "autosomal") if c in s]
    fig, axes = plt.subplots(1, len(cats), figsize=(2.2 * len(cats), 3.6), sharey=False)
    rng = np.random.default_rng(1)
    for ax, c in zip(axes, cats):
        for i, g in enumerate(("control", "TS")):
            v = s.loc[s["group"] == g, c]
            ax.boxplot(v, positions=[i], widths=0.5, showfliers=False, medianprops=dict(color="#0b0b0b"))
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=12, color=GROUP_COLOR[g], zorder=3, lw=0)
        ax.set_xticks([0, 1], ["control", "TS"]), ax.set_title(c)
    axes[0].set_ylabel("D_c(i): mean z-score")
    fig.suptitle("Per-sample dosage category scores, Eq. (3) (descriptive, all-sample scaling)", fontweight="bold")
    return save(fig, out, "fig11_dosage_category_scores", s, dpi)


def fig_xdosenet_vs_en(T, out, dpi):
    f = pd.read_csv(need(T / "GSE46687" / "nested_cv_folds.csv"))
    st = pd.read_csv(T / "GSE46687" / "nested_cv_stability.csv").set_index("model")
    fa = pd.read_csv(T / "GSE46687" / "ablation_folds.csv") if (T / "GSE46687" / "ablation_folds.csv").exists() else None
    sa = pd.read_csv(T / "GSE46687" / "ablation_stability.csv").set_index("model") if fa is not None else None
    pairs = [("EN", "XDOSENET", f, st)] + ([("EN_noXIC", "XD_noXIC", fa, sa)] if fa is not None else [])
    fig, axes = plt.subplots(len(pairs), 3, figsize=(12, 3.8 * len(pairs)), squeeze=False, layout="constrained")
    rows = []
    for r, (a, b, F, Sx) in enumerate(pairs):
        P = F.pivot(index="outer_fold", columns="model")
        for c, q in enumerate(("balanced_accuracy", "log_loss")):
            ax = axes[r, c]
            for i in P.index:
                ax.plot([0, 1], [P[q][a][i], P[q][b][i]], color="#c9c8c2", lw=1)
            ax.scatter(np.zeros(len(P)), P[q][a], color=MODEL_COLOR["EN"], s=14, zorder=3)
            ax.scatter(np.ones(len(P)), P[q][b], color=MODEL_COLOR["XDOSENET"], s=14, zorder=3)
            ax.set_xticks([0, 1], [MODEL_LABEL[a].replace(" + LR", "").replace(", ", "\n"),
                                   MODEL_LABEL[b].replace(", ", "\n")], fontsize=8)
            ax.set_xlim(-0.3, 1.3), ax.set_ylabel(q.replace("_", " "))
            ax.set_title(f"{q.replace('_', ' ')} per outer fold", fontsize=9.5)
            rows += [{"pair": f"{a} vs {b}", "metric": q, "outer_fold": i, a: P[q][a][i], b: P[q][b][i]} for i in P.index]
        ax = axes[r, 2]
        m = ["mean_size", "mean_jaccard", "stability"]
        ax.bar(np.arange(3) - 0.2, [Sx.loc[a, k] / (Sx.loc[[a, b], "mean_size"].max() if k == "mean_size" else 1) for k in m], 0.38,
               color=MODEL_COLOR["EN"], label=MODEL_LABEL[a])
        ax.bar(np.arange(3) + 0.2, [Sx.loc[b, k] / (Sx.loc[[a, b], "mean_size"].max() if k == "mean_size" else 1) for k in m], 0.38,
               color=MODEL_COLOR["XDOSENET"], label=MODEL_LABEL[b])
        ax.set_xticks(range(3), ["size (rel.)", "Jaccard", "Nogueira"]), ax.legend(fontsize=7), ax.set_title(
            f"Selection: {Sx.loc[a, 'mean_size']:.1f} vs {Sx.loc[b, 'mean_size']:.1f} genes", fontsize=9.5)
    fig.suptitle("X-DoseNet versus ordinary Elastic Net on identical outer folds", fontweight="bold")
    return save(fig, out, "fig18_xdosenet_vs_elastic_net", pd.DataFrame(rows), dpi)


def fig_ablation(T, out, dpi):
    s = pd.read_csv(need(T / "GSE46687" / "ablation_fold_summary.csv"), index_col=0)
    s = s.sort_values("balanced_accuracy_mean")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 0.38 * len(s) + 1.5), sharey=True)
    y = np.arange(len(s))
    col = ["#e34948" if i.startswith("XD") or i == "XDOSENET" else "#6250d6" for i in s.index]
    a1.barh(y, s["balanced_accuracy_mean"], xerr=s["balanced_accuracy_sd"], color=col, error_kw=dict(ecolor=INK2, lw=0.8))
    a1.set_yticks(y, [ABLATION_LABEL.get(i, i) for i in s.index]), a1.set_xlabel("Balanced accuracy (mean ± SD over 25 folds)"), a1.set_xlim(0, 1.05)
    a2.barh(y, s["stability"], color=col)
    a2.set_xlabel("Nogueira selection stability"), a2.set_xlim(0, 1)
    a1.set_title("E6 dosage ablations (red: dosage prior; violet: w = 1)", loc="left")
    return save(fig, out, "fig19_dosage_ablation", s, dpi)


ABLATION_LABEL = {
    "XDOSENET": "X-DoseNet, all genes", "XD_DC": "X-DoseNet + category scores D_c", "XD_noSubject": "X-DoseNet without subject",
    "XD_noVariable": "X-DoseNet without variable escape", "XD_noEscape": "X-DoseNet without escape and XIST",
    "XD_noEscapeKeepXIST": "X-DoseNet without escape, XIST kept", "XD_noXIST": "X-DoseNet without XIST", "XD_noPAR": "X-DoseNet without PAR",
    "XD_noXIC": "X-DoseNet without XIST/TSIX/JPX", "XD_noDosageGenes": "X-DoseNet without PAR/escape/variable/XIST",
    "XD_Xlinked": "X-DoseNet, X-linked genes only", "XD_PARescape": "X-DoseNet, PAR + escape + XIST only", "EN": "Elastic Net, all genes",
    "EN_noXIC": "Elastic Net without XIST/TSIX/JPX", "EN_autosomal": "Elastic Net, autosomal only"}


def fig_permutation(T, out, dpi):
    t = pd.read_csv(need(T / "GSE46687" / "permutation_control.csv"))
    obs = t[t["model"] == "XDOSENET"].iloc[0]
    en = t[t["model"] == "EN"].iloc[0]
    qs = [("balanced_accuracy_mean", "Balanced accuracy"), ("pooled_log_loss", "Pooled log loss"), ("stability", "Nogueira stability"),
          ("mean_size", "Genes selected")]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.2), layout="constrained")
    for r, sch in enumerate(("genome", "chrX")):
        null = t[t["scheme"] == sch]
        for c, (q, lab) in enumerate(qs):
            ax = axes[r, c]
            ax.hist(null[q], bins=12, color="#c9c8c2", edgecolor="white")
            ax.axvline(obs[q], color=MODEL_COLOR["XDOSENET"], lw=2, label="X-DoseNet")
            ax.axvline(en[q], color=MODEL_COLOR["EN"], lw=2, ls="--", label="Elastic Net (w=1)")
            ax.set_title(f"{lab} ({sch} shuffle)", fontsize=9)
    axes[0, 0].legend(fontsize=7), axes[0, 0].set_ylabel("Shuffled priors"), axes[1, 0].set_ylabel("Shuffled priors")
    fig.suptitle("E7: X-DoseNet against randomly reassigned dosage priors", fontweight="bold")
    return save(fig, out, "fig20_prior_permutation", t, dpi)


def fig_sensitivity(T, out, dpi):
    s = pd.read_csv(need(T / "GSE46687" / "sensitivity_summary.csv"), index_col=0).sort_values("kappa")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, (q, lab) in zip(axes, (("balanced_accuracy_mean", "Balanced accuracy"), ("log_loss_mean", "Log loss"), ("stability", "Nogueira stability"))):
        ax.plot(s["kappa"], s[q], marker="o", color=MODEL_COLOR["XDOSENET"])
        ax.axvline(1.0, color=INK2, lw=0.8, ls=":")
        ax.set_xlabel("prior strength κ (0 = ordinary Elastic Net)"), ax.set_ylabel(lab), ax.set_title(lab, fontsize=9.5)
    axes[2].text(1.05, axes[2].get_ylim()[0] + 0.03, "κ = 1 fixed in advance", fontsize=7.5, color=INK2)
    fig.suptitle("Dosage-prior strength sensitivity (all values reported; none selected)", fontweight="bold")
    return save(fig, out, "fig21_dosage_weight_sensitivity", s, dpi)
