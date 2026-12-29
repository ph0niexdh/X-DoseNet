"""Robustness figure: stability under prior variants and learned weights, and at matched selection size."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .style import INK2, MODEL_COLOR, need, plt, save, setup

VARIANTS = [("EN", "Elastic Net, w = 1"), ("XD_B1", "Prior, B = 1 (S only)"), ("XD_Scatalogue", "Prior, catalogue S only"),
            ("XD_Sblood", "Prior, blood S only"), ("FWEL", "Learned weights (fwelnet-style)"), ("XDOSENET", "X-DoseNet (fixed prior)")]


def robustness_figure(cfg, name: str = "GSE46687"):
    setup()
    tdir = cfg.path("results") / "tables" / name
    st = pd.read_csv(need(tdir / "robustness_stability.csv")).set_index("model")
    mk = pd.read_csv(need(tdir / "robustness_matched_k_stability.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.9), gridspec_kw={"width_ratios": [1.35, 1]})
    y = np.arange(len(VARIANTS))
    rows = []
    for off, suf, mk_ in ((-0.17, "", "o"), (0.17, "_noXIC", "s")):
        for i, (m, lab) in enumerate(VARIANTS):
            key = "EN_noXIC" if m == "EN" and suf else ("XD_noXIC" if m == "XDOSENET" and suf else m + suf)
            r = st.loc[key]
            c = MODEL_COLOR["EN"] if m == "EN" else MODEL_COLOR["XDOSENET"]
            ax[0].errorbar(r["stability"], i + off, xerr=[[r["stability"] - r["low"]], [r["high"] - r["stability"]]], fmt=mk_,
                           color=c, mfc=c if not suf else "white", ms=6, capsize=2, lw=1.2)
            rows.append({"panel": "a", "model": key, "label": lab, "genes": suf == "", "stability": r["stability"],
                         "low": r["low"], "high": r["high"], "mean_size": r["mean_size"]})
    ax[0].set_yticks(y, [v[1] for v in VARIANTS])
    ax[0].invert_yaxis()
    ax[0].set_xlim(0, 1)
    ax[0].set_xlabel("Nogueira selection stability (95% interval, descriptive)")
    ax[0].set_title("(a) Prior variants and learned weights", loc="left")
    ax[0].plot([], [], "o", color=INK2, label="all genes")
    ax[0].plot([], [], "s", color=INK2, mfc="white", label="without XIST/TSIX/JPX")
    ax[0].legend(loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=2)
    for m, ls in (("XDOSENET", "-"), ("EN", "-"), ("XD_noXIC", "--"), ("EN_noXIC", "--")):
        g = mk[mk["model"] == m]
        c = MODEL_COLOR["EN"] if m.startswith("EN") else MODEL_COLOR["XDOSENET"]
        lab = {"XDOSENET": "X-DoseNet", "EN": "Elastic Net", "XD_noXIC": "X-DoseNet, no XIST/TSIX/JPX",
               "EN_noXIC": "Elastic Net, no XIST/TSIX/JPX"}[m]
        ax[1].errorbar(g["k"], g["stability"], yerr=[g["stability"] - g["low"], g["high"] - g["stability"]], color=c, ls=ls,
                       marker="o" if ls == "-" else "s", mfc=c if ls == "-" else "white", ms=5, capsize=2, lw=1.6, label=lab)
    ax[1].set_xticks([5, 10, 15, 20])
    ax[1].set_ylim(0, 1)
    ax[1].set_xlabel("Genes kept per fold (k)")
    ax[1].set_ylabel("Nogueira stability")
    ax[1].set_title("(b) Stability at matched selection size", loc="left")
    ax[1].legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    data = pd.concat([pd.DataFrame(rows), mk.assign(panel="b").drop(columns="note")], ignore_index=True)
    return save(fig, cfg.path("results") / "figures", "robustness_stability", data, cfg["figures"]["dpi"] if "figures" in cfg.raw else 300)


def shift_figure(cfg, external: str = "GSE126712"):
    """External threshold failure: X-DoseNet scores before and after label-free re-centring, and the genes behind it."""
    from .style import CATEGORY_COLOR, GROUP_COLOR
    setup()
    tdir = cfg.path("results") / "tables" / external
    s = pd.read_csv(need(tdir / "external_shift_sample_logits.csv"))
    c = pd.read_csv(need(tdir / "external_shift_contributions.csv"))
    s = s[s["model"] == "XDOSENET"]
    g = c[(c["model"] == "XDOSENET") & c["item"].str.startswith("gene ")].copy()
    g["gene"] = g["item"].str[5:]
    g = g.sort_values("mean")
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.9), gridspec_kw={"width_ratios": [1.1, 1]})
    rng = np.random.default_rng(0)
    sets = ["training", "external", "external, re-centred"]
    for i, k in enumerate(sets):
        for y, off, lab in ((0, -0.17, "control"), (1, 0.17, "TS")):
            v = s[(s["set"] == k) & (s["y"] == y)]["logit"]
            ax[0].scatter(i + off + rng.uniform(-0.07, 0.07, len(v)), v, s=20, color=GROUP_COLOR[lab], lw=0.4, edgecolor="white",
                          label=lab if i == 0 else None, zorder=3)
    ax[0].axhline(0, color=INK2, lw=1, ls="--")
    ax[0].text(2.45, 0.35, "threshold 0.5", ha="right", fontsize=8, color=INK2)
    ax[0].set_xticks(range(3), ["GSE46687\n(training)", "GSE126712\n(as frozen)", "GSE126712\n(re-centred,\nno labels)"])
    ax[0].set_ylabel("X-DoseNet score (log-odds of TS)")
    ax[0].set_title("(a) Scores", loc="left")
    ax[0].legend(loc="upper left")
    ax[1].barh(range(len(g)), g["mean"], color=["#e34948" if v > 0 else "#2a78d6" for v in g["mean"]])
    ax[1].set_yticks(range(len(g)), g["gene"], fontsize=7.5)
    ax[1].axvline(0, color=INK2, lw=0.8)
    ax[1].set_xlabel("Shift in control score (log-odds)")
    ax[1].set_title("(b) Gene contributions", loc="left")
    fig.tight_layout()
    data = pd.concat([s.assign(panel="a"), g.assign(panel="b")], ignore_index=True)
    return save(fig, cfg.path("results") / "figures", "external_shift", data, 300)
