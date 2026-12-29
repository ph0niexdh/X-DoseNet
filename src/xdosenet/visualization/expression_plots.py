"""Figures 5-8: volcano, heatmap, top genes, chromosome distribution."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..evaluation.data import load_training
from .style import CATEGORY_COLOR, DIV, GROUP_COLOR, INK2, need, save


def _de(T):
    return pd.read_csv(need(T / "GSE46687" / "de_limma_gene.csv"), index_col=0)


def fig_volcano(T, out, dpi):
    d = _de(T)
    fig, ax = plt.subplots(figsize=(8, 5.6), layout="constrained")
    sig = d["fdr"] < 0.05
    ax.scatter(d.loc[~sig, "log2_fold_change"], -np.log10(d.loc[~sig, "p_value"]), s=5, color="#dcdbd5", lw=0, label="FDR ≥ 0.05")
    names = {"autosomal": "autosomal", "other": "other", "unresolved_X": "X, no XCI call", "subject": "subject to XCI",
             "variable": "variable escape", "escape": "escape", "PAR": "PAR", "XIST": "XIST"}
    colors = {**CATEGORY_COLOR, "autosomal": "#7d7c76", "other": "#7d7c76", "unresolved_X": "#3d3c38"}
    for c in ("autosomal", "other", "unresolved_X", "subject", "variable", "escape", "PAR", "XIST"):
        k = sig & (d["category"].fillna("other") == c)
        if k.any():
            ax.scatter(d.loc[k, "log2_fold_change"], -np.log10(d.loc[k, "p_value"]), s=10 if c in ("autosomal", "other") else 28,
                       color=colors[c], lw=0.5, edgecolor="white", label=f"FDR < 0.05, {names[c]} ({int(k.sum())})", zorder=3)
    # Label the eight strongest genes. Isolated points are labelled beside the point; points inside a crowded
    # cluster get their labels in a column just outside the cluster, spaced so they cannot overlap.
    top = list(d.index[:8])
    x = d.loc[top, "log2_fold_change"]
    y = -np.log10(d.loc[top, "p_value"])
    gap = 0.05 * y.max()
    for side, crowd, col_x in ((-1, (-2.2, 0), -2.5), (1, (0, 2.0), 2.2)):
        inner = [g for g in top if crowd[0] <= x[g] <= crowd[1]]
        prev = np.inf
        for g in sorted(inner, key=lambda g: y[g], reverse=True):
            ty = min(y[g], prev - gap)
            prev = ty
            ax.annotate(g, (x[g], y[g]), xytext=(col_x, ty), fontsize=8, va="center", ha="left" if side > 0 else "right",
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=1, shrinkB=3))
    for g in top:
        if not (-2.2 <= x[g] <= 2.0):
            ax.annotate(g, (x[g], y[g]), xytext=(6, 0), textcoords="offset points", fontsize=8, va="center", ha="left")
    ax.set_xlim(min(-8.6, x.min() - 0.6), max(4.4, x.max() + 1.2))
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("log2 fold change (TS minus control)"), ax.set_ylabel("−log10 p (limma)")
    ax.set_title(f"Differential expression, gene level ({int(sig.sum())} genes FDR < 0.05)")
    ax.legend(fontsize=7.5, loc="lower left", frameon=True, framealpha=0.9, edgecolor="none")
    return save(fig, out, "fig05_volcano", d[["log2_fold_change", "p_value", "fdr", "category"]], dpi)


def _gene_matrix(cfg, genes):
    ds = load_training(cfg, "GSE46687", "log2")
    v = ds.var[ds.var["gene"].isin(genes)].assign(m=ds.X.mean())
    rep = v.sort_values("m", ascending=False).drop_duplicates("gene")
    X = ds.X[rep.index]
    X.columns = rep["gene"].to_numpy()
    return X[genes], ds.obs["group"]


def fig_heatmap(T, out, dpi, cfg):
    d = _de(T)
    genes = list(d.index[:30])
    X, g = _gene_matrix(cfg, genes)
    order = list(g[g == "control"].index) + list(g[g == "TS"].index)
    Z = ((X - X.mean()) / X.std()).loc[order].T
    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(Z.to_numpy(), cmap=DIV, vmin=-2.5, vmax=2.5, aspect="auto")
    ax.axvline((g == "control").sum() - 0.5, color="white", lw=3)
    ax.set_yticks(range(len(genes)), [f"{x} ({d.loc[x, 'category']})" for x in genes], fontsize=7)
    ax.set_xticks(range(len(order)), [f"{o[-4:]}" for o in order], rotation=90, fontsize=6)
    ax.grid(False)
    ax.set_xlabel("Samples: 10 controls (left) | 26 TS (right)")
    fig.colorbar(im, ax=ax, shrink=0.6, label="z-score of log2 expression")
    ax.set_title("30 genes with the lowest limma FDR (descriptive; all samples)")
    return save(fig, out, "fig06_de_heatmap", Z, dpi)


def fig_top_genes(T, out, dpi, cfg):
    d = _de(T)
    genes = list(d.index[:20])
    X, g = _gene_matrix(cfg, genes)
    fig, axes = plt.subplots(4, 5, figsize=(12, 8.5), sharex=True)
    rng = np.random.default_rng(0)
    for ax, gene in zip(axes.flat, genes):
        for i, grp in enumerate(("control", "TS")):
            v = X.loc[g == grp, gene]
            ax.boxplot(v, positions=[i], widths=0.5, showfliers=False, medianprops=dict(color="#0b0b0b"),
                       boxprops=dict(color=GROUP_COLOR[grp]), whiskerprops=dict(color=GROUP_COLOR[grp]), capprops=dict(color=GROUP_COLOR[grp]))
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=9, color=GROUP_COLOR[grp], zorder=3, lw=0)
        ax.set_title(f"{gene}\nFDR {d.loc[gene, 'fdr']:.1e}", fontsize=8)
        ax.set_xticks([0, 1], ["control", "TS"])
    fig.supylabel("log2 expression")
    fig.suptitle("20 genes with the lowest limma FDR, by group", fontweight="bold")
    long = X.join(g).melt(id_vars="group", var_name="gene", value_name="log2_expression")
    return save(fig, out, "fig07_top_gene_expression", long, dpi)


def fig_distributions(T, out, dpi, cfg):
    """Per-sample expression distributions on both scales and the paper's Fig. 5 histogram of group differences."""
    lin, lg = load_training(cfg, "GSE46687", "linear"), load_training(cfg, "GSE46687", "log2")
    w = pd.read_csv(need(T / "GSE46687" / "de_welch_linear_probe.csv"), index_col=0)
    order = list(lin.obs.index[lin.obs["group"] == "control"]) + list(lin.obs.index[lin.obs["group"] == "TS"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    for ax, ds, t in ((axes[0], lin, "deposited values (linear)"), (axes[1], lg, "log2(x + 1)")):
        data = [ds.X.loc[s].dropna().to_numpy() for s in order]
        bp = ax.boxplot(data, showfliers=False, widths=0.6, patch_artist=True, medianprops=dict(color="#0b0b0b"))
        for p, s in zip(bp["boxes"], order):
            p.set_facecolor(GROUP_COLOR[ds.obs.loc[s, "group"]]), p.set_alpha(0.8)
        ax.set_xticks([]), ax.set_xlabel("Samples (controls left, TS right)"), ax.set_title(f"Per-sample distribution, {t}")
        if ds is lin:
            ax.set_yscale("log")
    axes[0].set_ylabel("Expression")
    d = w["difference"]
    lo, hi = d.quantile(0.001), d.quantile(0.999)
    axes[2].hist(d[(d >= lo) & (d <= hi)], bins=120, color="#2a78d6")
    axes[2].text(0.02, 0.95, f"central 99.8% shown ({int(((d < lo) | (d > hi)).sum())} probe sets outside)", transform=axes[2].transAxes, fontsize=7)
    axes[2].set_yscale("log"), axes[2].set_xlabel("TS mean minus control mean (linear)"), axes[2].set_ylabel("Probe sets")
    axes[2].set_title("Distribution of group differences (paper Fig. 5)")
    q = pd.read_csv(T / "GSE46687" / "sample_distributions.csv", index_col=0)
    return save(fig, out, "fig29_expression_distributions", q, dpi)


def fig_chromosome(T, out, dpi):
    d = _de(T)
    order = [str(i) for i in range(1, 23)] + ["X", "Y"]
    d = d[d["chromosome"].astype(str).isin(order)]
    s = d.groupby(d["chromosome"].astype(str)).agg(genes=("fdr", "size"), significant=("fdr", lambda v: (v < 0.05).sum()),
                                                  mean_abs_lfc=("log2_fold_change", lambda v: v.abs().mean())).reindex(order).dropna()
    s["fraction_significant"] = s["significant"] / s["genes"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    a1.bar(s.index, 100 * s["fraction_significant"], color=["#e34948" if c == "X" else "#2a78d6" for c in s.index])
    a1.set_ylabel("% genes FDR < 0.05"), a1.set_title("Differential expression by chromosome")
    data = [d.loc[d["chromosome"].astype(str) == c, "log2_fold_change"] for c in s.index]
    a2.boxplot(data, positions=range(len(s)), showfliers=False, widths=0.6, medianprops=dict(color="#0b0b0b"))
    a2.axhline(0, color=INK2, lw=0.8)
    a2.set_xticks(range(len(s)), s.index), a2.set_ylabel("log2 FC (TS - control)"), a2.set_xlabel("Chromosome")
    return save(fig, out, "fig08_chromosome_de", s, dpi)
