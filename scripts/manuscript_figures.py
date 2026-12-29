"""Manuscript Figures 3 to 6, drawn at their printed width (6.4 in) so that the text stays readable.

Usage:  python scripts/manuscript_figures.py        (reads results/tables only; writes results/figures/manuscript/)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from xdosenet.visualization.dosage_plots import ABLATION_LABEL  # noqa: E402
from xdosenet.visualization.style import CATEGORY_COLOR, DIV, GROUP_COLOR, INK2, MODEL_COLOR, plt, setup  # noqa: E402

T, X = ROOT / "results/tables/GSE46687", ROOT / "results/tables/GSE126712"
OUT = ROOT / "results/figures/manuscript"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = {"PAR": "PAR", "XIST": "XIST", "escape": "escape", "variable": "variable escape", "subject": "subject to XCI",
         "unresolved_X": "X, no XCI call", "autosomal": "autosomal", "other": "other"}
SHORT = {"LR": "LR", "RF": "RF", "SVM": "SVM", "XGB": "XGBoost", "LASSO": "LASSO", "RFE": "RFE", "EN": "Elastic Net",
         "XDOSENET": "X-DoseNet", "EN_noXIC": "Elastic Net, no XIC", "XD_noXIC": "X-DoseNet, no XIC"}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=400)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def fig3():
    d = pd.read_csv(T / "de_limma_gene.csv", index_col=0)
    d["category"] = d["category"].fillna("other")
    d["y"] = -np.log10(d["p_value"])
    sig = d["fdr"] < 0.05
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.3), gridspec_kw={"width_ratios": [1.15, 1]}, layout="constrained")
    a.scatter(d.loc[~sig, "log2_fold_change"], d.loc[~sig, "y"], s=2, color="#dcdbd5", lw=0)
    for c in ("autosomal", "unresolved_X", "subject", "variable", "escape", "PAR", "XIST"):
        k = sig & (d["category"] == c)
        a.scatter(d.loc[k, "log2_fold_change"], d.loc[k, "y"], s=4 if c == "autosomal" else 16, lw=0.3, edgecolor="white",
                  color={"autosomal": "#8f8e88", "unresolved_X": "#3d3c38"}.get(c, CATEGORY_COLOR[c]), label=NAMES[c], zorder=3)
    for g, dx, dy, ha in (("XIST", 6, 0, "left"), ("TSIX", 6, 0, "left"), ("ASMTL", -6, 2, "right")):
        a.annotate(g, (d.loc[g, "log2_fold_change"], d.loc[g, "y"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, ha=ha, va="center")
    a.set_xlabel("log2 fold change (TS − control)"), a.set_ylabel("−log10 p"), a.set_title("(a)", loc="left")
    a.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.52, 0.98), handletextpad=0.1, labelspacing=0.25)
    cats = ["PAR", "escape", "variable", "subject", "unresolved_X", "autosomal"]
    v = [d.loc[d["category"] == c, "log2_fold_change"] for c in cats]
    bp = b.boxplot(v, positions=range(6), showfliers=False, widths=0.62, patch_artist=True, medianprops={"color": "#0b0b0b"})
    for p, c in zip(bp["boxes"], cats):
        p.set_facecolor(CATEGORY_COLOR[c]), p.set_alpha(0.8)
    b.axhline(0, color=INK2, lw=0.8)
    b.set_xticks(range(6), [f"{NAMES[c]} ({len(x):,})" for c, x in zip(cats, v)], rotation=35, ha="right", fontsize=7)
    b.set_ylabel("log2 fold change"), b.set_title("(b)", loc="left")
    save(fig, "figure3")


def fig4():
    s = pd.read_csv(T / "ablation_fold_summary.csv", index_col=0).sort_values("stability")
    f = pd.read_csv(T / "nested_cv_selection_frequency.csv", index_col=0)
    cols = ["LR", "LASSO", "RFE", "EN", "XDOSENET"]
    top = f.sort_values("XDOSENET", ascending=False).index[:13]
    rest = f.drop(top)[cols].max(axis=1).sort_values(ascending=False).index[:9]
    top = list(top) + list(rest)
    fig, ax = plt.subplots(1, 3, figsize=(6.4, 4.1), gridspec_kw={"width_ratios": [0.72, 0.72, 1]}, layout="constrained")
    y, col = np.arange(len(s)), ["#e34948" if i.startswith("XD") else "#6250d6" for i in s.index]
    lab = [ABLATION_LABEL.get(i, i).replace("X-DoseNet, all genes", "X-DoseNet (all genes)").replace("X-DoseNet without", "without")
           .replace("X-DoseNet + category scores D_c", "+ class scores").replace("X-DoseNet, ", "") for i in s.index]
    ax[0].scatter(s["balanced_accuracy_mean"], y, color=col, s=22, zorder=3)
    ax[0].set_yticks(y, lab, fontsize=6.5), ax[0].set_xlim(0.9, 1.008), ax[0].set_ylim(-0.6, len(s) - 0.4), ax[0].set_xlabel("Balanced accuracy"), ax[0].set_title("(a)", loc="left")
    ax[1].barh(y, s["stability"], color=col, height=0.72)
    ax[1].set_yticks(y, []), ax[1].set_xlim(0, 1), ax[1].set_ylim(-0.6, len(s) - 0.4), ax[1].set_xlabel("Nogueira stability")
    im = ax[2].imshow(f.loc[top, cols], cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax[2].set_yticks(range(len(top)), top, fontsize=6.5), ax[2].set_xticks(range(5), [SHORT[c] for c in cols], rotation=40, ha="right", fontsize=7)
    ax[2].grid(False), ax[2].set_title("(b)", loc="left")
    cb = fig.colorbar(im, ax=ax[2], shrink=0.6)
    cb.set_label("Fraction of folds selected", fontsize=7), cb.ax.tick_params(labelsize=6.5)
    save(fig, "figure4")


def fig5():
    r = {m: pd.read_csv(T / f"shap/{m}_gene_ranking.csv", index_col=0).head(15) for m in ("XDOSENET", "XD_noXIC")}
    P = pd.read_csv(T / "shap/XDOSENET_per_sample_held_out.csv")
    fig, ax = plt.subplots(1, 3, figsize=(6.4, 3.7), gridspec_kw={"width_ratios": [1.35, 1, 1]}, layout="constrained")
    rng, top = np.random.default_rng(2), list(r["XDOSENET"].index)[::-1]
    for i, g in enumerate(top):
        q = P[P["gene"] == g]
        sc = ax[0].scatter(q["shap"], i + rng.uniform(-0.25, 0.25, len(q)), c=q["value"].clip(-2.5, 2.5), cmap=DIV, vmin=-2.5, vmax=2.5, s=4, lw=0)
    ax[0].axvline(0, color=INK2, lw=0.8), ax[0].set_yticks(range(15), top, fontsize=7)
    ax[0].set_xlabel("SHAP (log-odds of TS)"), ax[0].set_title("(a)", loc="left")
    cb = fig.colorbar(sc, ax=ax[0], location="bottom", shrink=0.8, aspect=25)
    cb.set_label("Standardized expression", fontsize=7), cb.ax.tick_params(labelsize=6.5)
    for k, m in ((1, "XDOSENET"), (2, "XD_noXIC")):
        q = r[m][::-1]
        ax[k].barh(range(15), q["held_out"], color=[CATEGORY_COLOR.get(c, "#b8b7b0") for c in q["category"]], height=0.72)
        ax[k].set_yticks(range(15), q.index, fontsize=7), ax[k].set_xlabel("mean |SHAP|")
        ax[k].set_title("(b) all genes" if k == 1 else "without XIC", loc="left", fontsize=9.5 if k == 1 else 8.5)
    from matplotlib.patches import Patch
    ax[2].legend(handles=[Patch(color=CATEGORY_COLOR[c], label=NAMES[c]) for c in ("PAR", "escape", "XIST")], fontsize=6.5, loc="lower right")
    save(fig, "figure5")


def fig6():
    p, m = pd.read_csv(X / "external_predictions.csv"), pd.read_csv(X / "external_metrics.csv").set_index("model")
    s, c = pd.read_csv(X / "external_shift_sample_logits.csv"), pd.read_csv(X / "external_shift_contributions.csv")
    fig, ax = plt.subplots(2, 2, figsize=(6.4, 6.0), layout="constrained")
    a = ax[0, 0]
    show = ["XDOSENET", "XD_noXIC", "EN", "EN_noXIC", "LR", "RF", "SVM"]
    for i, k in enumerate(show):
        q = p[p["model"] == k]
        fpr, tpr, _ = roc_curve(q["y"], q["p"])
        base = k.replace("XD_noXIC", "XDOSENET").replace("EN_noXIC", "EN")
        a.plot(fpr, tpr, color=MODEL_COLOR[base], ls="--" if "noXIC" in k else "-", lw=3.4 if k == "EN" else 1.6,
               alpha=0.55 if k == "EN" else 1, label=f"{SHORT[k]} ({m.loc[k, 'roc_auc']:.2f})")
    a.plot([0, 1], [0, 1], color="#b8b7b0", lw=0.8, ls=":")
    a.set_xlabel("False positive rate"), a.set_ylabel("True positive rate"), a.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, columnspacing=0.8), a.set_title("(a)", loc="left")
    b = ax[0, 1]
    o = ["XDOSENET", "XD_noXIC", "EN", "EN_noXIC", "LASSO", "RFE", "XGB", "LR", "RF", "SVM"][::-1]
    v = m.loc[o]
    b.errorbar(v["balanced_accuracy"], range(10), xerr=[v["balanced_accuracy"] - v["balanced_accuracy_ci_low"],
               v["balanced_accuracy_ci_high"] - v["balanced_accuracy"]], fmt="o", color="#0b0b0b", ms=4, lw=1.2, capsize=2)
    b.axvline(0.5, color=INK2, lw=0.8, ls="--"), b.set_xlim(0.4, 1.02), b.set_yticks(range(10), [SHORT[k] for k in o], fontsize=7)
    b.set_xlabel("Balanced accuracy at threshold 0.5"), b.set_title("(b)", loc="left")
    d, rng = ax[1, 0], np.random.default_rng(0)
    s = s[s["model"] == "XDOSENET"]
    for i, k in enumerate(["training", "external", "external, re-centred"]):
        for yv, off, lab in ((0, -0.17, "control"), (1, 0.17, "TS")):
            z = s[(s["set"] == k) & (s["y"] == yv)]["logit"]
            d.scatter(i + off + rng.uniform(-0.07, 0.07, len(z)), z, s=13, color=GROUP_COLOR[lab], lw=0.3, edgecolor="white", label=lab if i == 0 else None, zorder=3)
    d.axhline(0, color=INK2, lw=1, ls="--"), d.set_ylabel("X-DoseNet score (log-odds)"), d.legend(fontsize=7, loc="upper left")
    d.set_xticks(range(3), ["GSE46687\n(training)", "GSE126712\n(frozen)", "GSE126712\n(re-centered)"], fontsize=7), d.set_title("(c)", loc="left")
    e = ax[1, 1]
    g = c[(c["model"] == "XDOSENET") & c["item"].str.startswith("gene ")].sort_values("mean")
    e.barh(range(len(g)), g["mean"], color=["#e34948" if x > 0 else "#2a78d6" for x in g["mean"]], height=0.72)
    e.set_yticks(range(len(g)), g["item"].str[5:], fontsize=6.5), e.axvline(0, color=INK2, lw=0.8)
    e.set_xlabel("Shift of the control score (log-odds)"), e.set_title("(d)", loc="left")
    save(fig, "figure6")


if __name__ == "__main__":
    setup()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "savefig.bbox": None})
    for fn in (fig3, fig4, fig5, fig6):
        fn()
    print("wrote", OUT)
