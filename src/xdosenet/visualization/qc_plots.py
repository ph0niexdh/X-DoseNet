"""Figures 1-4: architecture, sample distribution, PCA, correlation."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from .style import GROUP_COLOR, INK, INK2, SEQ, need, save


def fig_architecture(T, out, dpi):
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.set_axis_off()
    ax.set_xlim(0, 12), ax.set_ylim(-0.1, 5.6)
    W, H = 2.0, 1.25
    boxes = [(0.2, 3.7, "Inputs", "GSE46687\n26 TS / 10 control\nPBMC, GPL570", False),
             (0.2, 1.75, "Prior knowledge", "PAR (GRCh38)\nTukiainen 2017,\nTomofuji 2024, TS literature", False),
             (0.2, 0.0, "Held-out cohort", "GSE126712 (RNA-seq)\n13 TS / 14 control", True),
             (2.6, 3.7, "1. Preprocessing", "label checks, GPL570 map\nQC, PCA, outlier flags", False),
             (2.6, 1.75, "2. Differential expr.", "Welch / limma, BH-FDR\ndescriptive only", False),
             (5.1, 3.7, "3. Dosage features", "PAR, escape, variable,\nsubject; D_g, D_c(i)", False),
             (5.1, 1.75, "4. Feature selection", "FS-1 LASSO, FS-2 RFE\nFS-3 weighted EN (w_j)", False),
             (7.5, 3.7, "5. Classification", "LR, SVM, RF, XGBoost\nX-DoseNet = FS-3 + LR", False),
             (7.5, 1.75, "6. Explainability", "fold-wise SHAP\nselection stability", False),
             (9.9, 2.72, "7. Biology", "GO, KEGG, Reactome\nGSEA, STRING PPI", False),
             (5.1, 0.0, "External test (E8)", "frozen pipeline,\nrank scaling, applied once", True)]
    for x, y, t, sub, dashed in boxes:
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.03,rounding_size=0.08", fc="#f7f6f3", ec=INK2, lw=1.2,
                                    ls="--" if dashed else "-"))
        ax.text(x + 0.1, y + H - 0.15, t, fontsize=9, fontweight="bold", va="top", color=INK)
        ax.text(x + 0.1, y + H - 0.48, sub, fontsize=7.6, va="top", color=INK2, linespacing=1.35)
    ax.add_patch(FancyBboxPatch((4.95, 1.6), 4.7, 3.55, boxstyle="round,pad=0.02", fc="none", ec="#e34948", lw=1.3, ls=":"))
    ax.text(5.0, 5.22, "nested cross-validation: everything here is fitted on training folds only", color="#e34948", fontsize=8)
    arrow = dict(arrowstyle="->", color=INK2, lw=1)
    for a_, b_ in [((2.2, 4.3), (2.6, 4.3)), ((3.6, 3.7), (3.6, 3.0)), ((4.6, 4.3), (5.1, 4.3)), ((6.1, 3.7), (6.1, 3.0)),
                   ((7.1, 2.4), (7.5, 4.0)), ((8.5, 3.7), (8.5, 3.0)), ((9.5, 2.4), (9.9, 3.1)), ((2.2, 0.6), (5.1, 0.6)),
                   ((8.5, 1.75), (7.1, 0.9))]:
        ax.annotate("", b_, a_, arrowprops=arrow)
    # prior knowledge enters the dosage stage through the gap between rows
    ax.plot([2.2, 2.4, 2.4, 4.85], [2.6, 2.6, 3.35, 3.35], color=INK2, lw=1)
    ax.annotate("", (5.1, 3.9), (4.85, 3.35), arrowprops=arrow)
    ax.set_title("X-DoseNet: seven-stage framework (dashed boxes are held out until the pipeline is frozen)", loc="left")
    return save(fig, out, "fig01_architecture", None, dpi)


def fig_samples(T, out, dpi):
    rows = []
    for ds in ("GSE46687", "GSE126712"):
        p = T / ds / "sample_report.csv"
        if p.exists():
            r = pd.read_csv(p)
            why = np.where(r["reason"].astype(str).str.contains("not an expression"), "excluded: methylation record",
                           "excluded: " + r["karyotype"].astype(str))
            r["label"] = np.where(r["status"] == "included", r["group"], why)
            rows.append(r.groupby("label").size().rename(ds))
    if not rows:
        raise need(T / "GSE46687" / "sample_report.csv")
    D = pd.concat(rows, axis=1).fillna(0).astype(int)
    b = pd.read_csv(need(T / "GSE46687" / "batch_by_scan_date.csv"), index_col=0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.2, 1]}, layout="constrained")
    x = np.arange(len(D.columns))
    bottom = np.zeros(len(x))
    colors = {"TS": GROUP_COLOR["TS"], "control": GROUP_COLOR["control"]}
    greys = iter(["#8a8984", "#b3b2ac", "#d9d8d2", "#ecebe6"])
    for lab in D.index:
        c = colors.get(lab) or next(greys, "#c9c8c2")
        a1.bar(x, D.loc[lab], 0.55, bottom=bottom, color=c, edgecolor="white", linewidth=2, label=lab)
        for xi, v, bt in zip(x, D.loc[lab], bottom):
            if v:
                a1.text(xi, bt + v / 2, str(v), ha="center", va="center", fontsize=8, color="white" if lab in colors else INK)
        bottom += D.loc[lab].to_numpy()
    a1.set_xticks(x, D.columns), a1.set_ylabel("Samples"), a1.set_xlim(-0.6, len(x) - 0.4)
    a1.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7.5)
    a1.set_title("Samples per cohort and group")
    for i, g in enumerate(b.index):
        a2.bar(np.arange(len(b.columns)) + (i - 0.5) * 0.38, b.loc[g], 0.36, color=GROUP_COLOR[g], label=g)
    a2.set_xticks(range(len(b.columns)), b.columns, rotation=30, ha="right"), a2.set_ylabel("Arrays")
    a2.set_title("GSE46687 CEL scan date by group"), a2.legend()
    return save(fig, out, "fig02_sample_distribution", {"groups": D, "scan_dates": b}, dpi)


def fig_pca(T, out, dpi):
    s = pd.read_csv(need(T / "GSE46687" / "pca_log2.csv"), index_col=0)
    v = pd.read_csv(T / "GSE46687" / "pca_log2_variance.csv", index_col=0)["explained"]
    o = pd.read_csv(T / "GSE46687" / "outliers_log2.csv", index_col=0)
    sl = pd.read_csv(T / "GSE46687" / "pca_linear.csv", index_col=0)
    vl = pd.read_csv(T / "GSE46687" / "pca_linear_variance.csv", index_col=0)["explained"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, S, V, t in ((axes[0], sl, vl, "linear scale (as in the paper)"), (axes[1], s, v, "log2 scale (analysis scale)")):
        for g in ("control", "TS"):
            k = S["group"] == g
            ax.scatter(S.loc[k, "PC1"], S.loc[k, "PC2"], s=38, color=GROUP_COLOR[g], edgecolor="white", lw=1, label=g, zorder=3)
        ax.set_xlabel(f"PC1 ({100*V.iloc[0]:.1f}%)"), ax.set_ylabel(f"PC2 ({100*V.iloc[1]:.1f}%)"), ax.set_title(f"PCA, {t}")
    for sid in o.index[o["flagged"]]:
        axes[1].annotate(sid[-4:], (s.loc[sid, "PC1"], s.loc[sid, "PC2"]), fontsize=7, color=INK2, xytext=(4, 3), textcoords="offset points")
    axes[0].legend()
    axes[1].text(0.01, 0.01, "labels: flagged (robust z > 3.5), retained", transform=axes[1].transAxes, fontsize=7, color=INK2)
    return save(fig, out, "fig03_pca", {"log2": s, "linear": sl}, dpi)


def fig_correlation(T, out, dpi):
    C = pd.read_csv(need(T / "GSE46687" / "correlation_log2.csv"), index_col=0)
    g = pd.read_csv(T / "GSE46687" / "pca_log2.csv", index_col=0)["group"]
    order = list(g.sort_values().index)
    C = C.loc[order, order]
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(C.to_numpy(), cmap=SEQ, vmin=C.to_numpy().min(), vmax=1)
    n0 = int((g == "TS").sum()) if g.iloc[0] == "TS" else int((g.sort_values() == g.sort_values().iloc[0]).sum())
    ax.axhline(n0 - 0.5, color="white", lw=2), ax.axvline(n0 - 0.5, color="white", lw=2)
    ax.set_xticks(range(len(order)), [o[-4:] for o in order], rotation=90, fontsize=6)
    ax.set_yticks(range(len(order)), [f"{o[-4:]} {g[o]}" for o in order], fontsize=6)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r (log2 expression)")
    ax.set_title("Sample-to-sample correlation, GSE46687 (grouped)")
    return save(fig, out, "fig04_sample_correlation", C, dpi)
