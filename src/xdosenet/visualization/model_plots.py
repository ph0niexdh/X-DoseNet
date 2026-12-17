"""Figures 12-17, 22-24, 27: model comparison, curves, calibration, SHAP, stability, external test."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from .style import DIV, GROUP_COLOR, INK2, MODEL_COLOR, MODEL_LABEL, SEQ, need, save

CONV = ["LR", "RF", "SVM", "XGB"]
STYLE_W, STYLE_LS, STYLE_MK = [4.2, 3.0, 2.0, 1.2], ["-", "--", "-.", ":"], ["o", "s", "^", "D"]
FS = ["LASSO", "RFE", "EN", "XDOSENET"]


def fig_model_comparison(T, out, dpi):
    s = pd.read_csv(need(T / "GSE46687" / "nested_cv_fold_summary.csv"), index_col=0)
    b = pd.read_csv(need(T / "GSE46687" / "baseline_linear_summary.csv"), index_col=0)
    qs = ["accuracy", "balanced_accuracy", "f1", "roc_auc", "pr_auc", "mcc"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, S, models, t in ((a1, b, CONV, "Paper baseline reproduction (probe sets, linear, top-100 ANOVA)"),
                             (a2, s, CONV + FS, "Nested CV (gene level, log2, inner-fold tuning)")):
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            ax.bar(np.arange(len(qs)) + (i - len(models) / 2 + 0.5) * w, [S.loc[m, f"{q}_mean"] for q in qs], w,
                   color=MODEL_COLOR[m], label=MODEL_LABEL[m])
        ax.set_xticks(range(len(qs)), [q.replace("_", "\n") for q in qs]), ax.set_title(t, fontsize=9)
        ax.set_ylim(0, 1.05)
    a1.set_ylabel("Mean over 25 outer test folds"), a2.legend(fontsize=7, ncol=2, loc="lower left")
    return save(fig, out, "fig12_model_comparison", {"baseline": b, "nested": s}, dpi)


def _pooled(T):
    return pd.read_csv(need(T / "GSE46687" / "nested_cv_pooled_probabilities.csv"))


def _curves(T, out, dpi, kind):
    P = _pooled(T)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    rows = []
    for ax, models, t in ((axes[0], CONV, "Conventional classifiers"), (axes[1], FS, "Feature-selection pipelines")):
        for m in models:
            g = P[P["model"] == m]
            if kind == "roc":
                x, y, _ = roc_curve(g["y"], g["p"])
                from sklearn.metrics import roc_auc_score
                val = roc_auc_score(g["y"], g["p"])
            else:
                y, x, _ = precision_recall_curve(g["y"], g["p"])
                from sklearn.metrics import average_precision_score
                val = average_precision_score(g["y"], g["p"])
            k = models.index(m)  # wider and solid first, thinner and dashed later: identical curves stay visible
            ax.step(x, y, where="post", color=MODEL_COLOR[m], lw=STYLE_W[k], ls=STYLE_LS[k], alpha=0.95,
                    label=f"{MODEL_LABEL[m]} ({'AUC' if kind == 'roc' else 'AP'} {val:.3f})")
            rows += [{"model": m, "x": a, "y": b} for a, b in zip(x, y)]
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color="#c9c8c2", lw=1, ls="--")
            ax.set_xlabel("False positive rate (1 - specificity)")
        else:
            ax.axhline(P["y"].mean(), color="#c9c8c2", lw=1, ls="--")
            ax.set_xlabel("Recall (TS)")
        ax.legend(fontsize=7, loc="lower right" if kind == "roc" else "lower left"), ax.set_title(t)
    axes[0].set_ylabel("True positive rate" if kind == "roc" else "Precision")
    fig.suptitle(("ROC" if kind == "roc" else "Precision-recall") + " curves: out-of-fold probabilities averaged over 5 repeats",
                 fontweight="bold")
    return save(fig, out, "fig13_roc_curves" if kind == "roc" else "fig14_pr_curves", pd.DataFrame(rows), dpi)


def fig_roc(T, out, dpi):
    return _curves(T, out, dpi, "roc")


def fig_pr(T, out, dpi):
    return _curves(T, out, dpi, "pr")


def fig_confusion(T, out, dpi):
    P = _pooled(T)
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
    rows = []
    for ax, m in zip(axes.flat, CONV + FS):
        g = P[P["model"] == m]
        C = confusion_matrix(g["y"], (g["p"] >= 0.5).astype(int), labels=[0, 1])
        ax.imshow(C, cmap=SEQ, vmin=0, vmax=26)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, C[i, j], ha="center", va="center", fontsize=12, color="white" if C[i, j] > 13 else "#0b0b0b")
        ax.set_xticks([0, 1], ["control", "TS"]), ax.set_yticks([0, 1], ["control", "TS"]), ax.grid(False)
        ax.set_title(MODEL_LABEL[m], fontsize=9)
        rows.append({"model": m, "tn": C[0, 0], "fp": C[0, 1], "fn": C[1, 0], "tp": C[1, 1]})
    fig.supxlabel("Predicted"), fig.supylabel("True")
    fig.suptitle("Confusion matrices (pooled out-of-fold probability, threshold 0.5)", fontweight="bold")
    return save(fig, out, "fig15_confusion_matrices", pd.DataFrame(rows), dpi)


def fig_calibration(T, out, dpi):
    c = pd.read_csv(need(T / "GSE46687" / "nested_cv_calibration.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, models in ((axes[0], CONV), (axes[1], FS)):
        ax.plot([0, 1], [0, 1], color="#c9c8c2", ls="--", lw=1)
        for m in models:
            g = c[c["model"] == m]
            k = models.index(m)
            ax.plot(g["mean_predicted"], g["observed_fraction"], marker=STYLE_MK[k], ms=6, color=MODEL_COLOR[m], lw=STYLE_W[k] * 0.7,
                    ls=STYLE_LS[k], label=MODEL_LABEL[m])
        ax.set_xlabel("Mean predicted P(TS)"), ax.legend(fontsize=7)
    axes[0].set_ylabel("Observed TS fraction")
    fig.suptitle("Calibration, five quantile bins of pooled out-of-fold probabilities", fontweight="bold")
    return save(fig, out, "fig16_calibration", c, dpi)


def fig_learning(T, out, dpi):
    l = pd.read_csv(need(T / "GSE46687" / "learning_curve_rf.csv"))
    fig, ax = plt.subplots(figsize=(6, 4))
    for col, lab, c in (("train", "training", "#2a78d6"), ("validation", "validation", "#eb6834")):
        ax.plot(l["n_train"], l[f"{col}_mean"], marker="o", color=c, label=lab)
        ax.fill_between(l["n_train"], l[f"{col}_mean"] - l[f"{col}_sd"], l[f"{col}_mean"] + l[f"{col}_sd"], color=c, alpha=0.15, lw=0)
    ax.set_xlabel("Training samples"), ax.set_ylabel("Balanced accuracy"), ax.set_ylim(0, 1.05), ax.legend()
    ax.set_title("Learning curve, random-forest baseline pipeline")
    return save(fig, out, "fig17_learning_curve", l, dpi)


def fig_shap_summary(T, out, dpi, model="XDOSENET"):
    p = need(T / "GSE46687" / "shap" / f"{model}_per_sample_held_out.csv")
    P = pd.read_csv(p)
    r = pd.read_csv(T / "GSE46687" / "shap" / f"{model}_gene_ranking.csv", index_col=0)
    top = list(r.index[:20])[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    rng = np.random.default_rng(2)
    for i, g in enumerate(top):
        q = P[P["gene"] == g]
        v = q["value"].clip(-2.5, 2.5)
        sc = ax.scatter(q["shap"], i + rng.uniform(-0.25, 0.25, len(q)), c=v, cmap=DIV, vmin=-2.5, vmax=2.5, s=10, lw=0)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(top)), [f"{g} ({r.loc[g, 'category']})" for g in top], fontsize=7.5)
    ax.set_xlabel("SHAP value on held-out samples (log-odds of TS)")
    fig.colorbar(sc, ax=ax, shrink=0.6, label="standardised expression (training-fold scaling)")
    ax.set_title(f"SHAP summary, {MODEL_LABEL.get(model, model)}: 25 outer test folds")
    return save(fig, out, "fig22_shap_summary" if model == "XDOSENET" else f"fig22b_shap_summary_{model}", P[P["gene"].isin(top)], dpi)


def fig_shap_ranking(T, out, dpi):
    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    data = {}
    for ax, m in zip(axes, ("XDOSENET", "XD_noXIC")):
        r = pd.read_csv(need(T / "GSE46687" / "shap" / f"{m}_gene_ranking.csv"), index_col=0).head(20)[::-1]
        from .style import CATEGORY_COLOR
        ax.barh(range(len(r)), r["held_out"], color=[CATEGORY_COLOR.get(c, "#b8b7b0") for c in r["category"].fillna("other")])
        ax.set_yticks(range(len(r)), r.index, fontsize=7.5), ax.set_xlabel("mean |SHAP| on held-out samples (averaged over folds)")
        ax.set_title(MODEL_LABEL.get(m, m))
        data[m] = r
    from matplotlib.patches import Patch
    from .style import CATEGORY_COLOR
    axes[1].legend(handles=[Patch(color=v, label=k) for k, v in CATEGORY_COLOR.items() if k != "other"], fontsize=7, loc="lower right")
    fig.suptitle("Gene-level SHAP importance ranking (fold-wise, held-out)", fontweight="bold")
    return save(fig, out, "fig23_shap_importance", data, dpi)


def fig_stability(T, out, dpi):
    f = pd.read_csv(need(T / "GSE46687" / "nested_cv_selection_frequency.csv"), index_col=0)
    st = pd.read_csv(T / "GSE46687" / "nested_cv_stability.csv").set_index("model")
    cols = [c for c in ("LASSO", "RFE", "EN", "XDOSENET", "LR") if c in f]
    top = f[cols].max(axis=1).sort_values(ascending=False).index[:30]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 6.5), gridspec_kw={"width_ratios": [1.3, 1]})
    im = a1.imshow(f.loc[top, cols].to_numpy(), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    a1.set_yticks(range(len(top)), top, fontsize=7), a1.set_xticks(range(len(cols)), [MODEL_LABEL[c] for c in cols], rotation=30, ha="right")
    a1.grid(False), fig.colorbar(im, ax=a1, shrink=0.6, label="fraction of 25 outer folds selected")
    a1.set_title("Selection frequency, top 30 genes")
    a2.bar(range(len(cols)), st.loc[cols, "stability"], color=[MODEL_COLOR[c] for c in cols])
    for i, c in enumerate(cols):
        a2.text(i, st.loc[c, "stability"] + 0.02, f"{st.loc[c, 'mean_size']:.0f} genes", ha="center", fontsize=7)
    a2.set_xticks(range(len(cols)), [MODEL_LABEL[c] for c in cols], rotation=30, ha="right"), a2.set_ylim(0, 1.05)
    a2.set_ylabel("Nogueira stability"), a2.set_title("Feature-selection stability")
    return save(fig, out, "fig24_selection_stability", f.loc[top, cols], dpi)


def fig_external(T, out, dpi):
    m = pd.read_csv(need(T / "GSE126712" / "external_metrics.csv"))
    p = pd.read_csv(T / "GSE126712" / "external_predictions.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained", gridspec_kw={"width_ratios": [1, 1.1]})
    for mod in ("LR", "RF", "SVM", "XGB", "LASSO", "RFE", "EN", "XDOSENET"):
        g = p[p["model"] == mod]
        x, y, _ = roc_curve(g["y"], g["p"])
        a1.step(x, y, where="post", color=MODEL_COLOR[mod], label=f"{MODEL_LABEL[mod]} ({m.set_index('model').loc[mod, 'roc_auc']:.2f})")
    a1.plot([0, 1], [0, 1], color="#c9c8c2", ls="--", lw=1)
    a1.set_xlabel("False positive rate"), a1.set_ylabel("True positive rate"), a1.legend(fontsize=7), a1.set_title("ROC, frozen models on GSE126712")
    mm = m.set_index("model")
    y = np.arange(len(mm))
    a2.errorbar(mm["balanced_accuracy"], y, xerr=[mm["balanced_accuracy"] - mm["balanced_accuracy_ci_low"],
                                                  mm["balanced_accuracy_ci_high"] - mm["balanced_accuracy"]],
                fmt="o", color="#0b0b0b", ecolor=INK2, capsize=3)
    a2.set_yticks(y, [MODEL_LABEL.get(i, i) for i in mm.index]), a2.axvline(0.5, color="#c9c8c2", ls="--")
    a2.set_xlabel("Balanced accuracy (95% bootstrap interval over people)"), a2.set_xlim(0, 1.05)
    a2.set_title(f"External test once: {int(p.drop_duplicates('sample')['y'].sum())} TS, {int((1 - p.drop_duplicates('sample')['y']).sum())} controls")
    return save(fig, out, "fig27_external_validation", m, dpi)


def fig_batch(T, out, dpi):
    b = pd.read_csv(need(T / "GSE46687" / "batch_diagnostics.csv"))
    fig, ax = plt.subplots(figsize=(8, 2.8))
    y = np.arange(len(b))
    ax.barh(y, b["roc_auc"], color=["#e34948", "#eda100", "#2a78d6"][: len(b)])
    for i, v in enumerate(b["roc_auc"]):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8)
    ax.axvline(0.5, color=INK2, ls="--", lw=1)
    ax.set_yticks(y, b["test"], fontsize=7.5), ax.set_xlim(0, 1.1), ax.set_xlabel("Cross-validated ROC-AUC")
    ax.set_title("Batch negative controls, GSE46687 (controls scanned 2005, TS 2006-2008)")
    return save(fig, out, "fig28_batch_diagnostics", b, dpi)
