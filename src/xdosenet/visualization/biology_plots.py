"""Figures 25-26: enrichment bubble plot and PPI network."""
from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from .style import CATEGORY_COLOR, INK2, SEQ, need, save


LIST_LABEL = {"DE_up_in_TS": "Higher in TS", "DE_down_in_TS": "Lower in TS", "stable_XDOSENET": "X-DoseNet stable",
              "stable_XD_noXIC": "X-DoseNet, no XIC", "stable_EN_noXIC": "Elastic Net, no XIC"}


def fig_enrichment(T, out, dpi):
    o = pd.read_csv(need(T / "GSE46687" / "biology" / "ora_all.csv"))
    g = pd.read_csv(need(T / "GSE46687" / "biology" / "gsea_preranked_limma_t.csv"))
    o = o[o["list"].isin(LIST_LABEL) & (o["fdr"] < 0.05)].sort_values("p_value")
    top = o.groupby("list", sort=False).head(5)
    top = top.assign(list_label=top["list"].map(LIST_LABEL))
    order = [LIST_LABEL[k] for k in LIST_LABEL if LIST_LABEL[k] in set(top["list_label"])]
    top["label"] = top["term"].str.replace(r" \(GO:\d+\)", "", regex=True).str.slice(0, 58) + "  [" + top["library"] + "]"
    labs = list(dict.fromkeys(top.sort_values(["list_label", "p_value"], key=lambda c: c.map({v: i for i, v in enumerate(order)}) if c.name == "list_label" else c)["label"]))
    fig = plt.figure(figsize=(13, 12), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1])
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    x = top["list_label"].map({l: i for i, l in enumerate(order)})
    y = top["label"].map({l: i for i, l in enumerate(labs)})
    sc = a1.scatter(x, y, s=40 + top["overlap"] * 22, c=-np.log10(top["fdr"]), cmap=SEQ, vmin=1, edgecolor=INK2, lw=0.5)
    a1.set_xticks(range(len(order)), order), a1.set_yticks(range(len(labs)), labs, fontsize=8)
    a1.set_xlim(-0.5, len(order) - 0.5), a1.set_ylim(len(labs) - 0.5, -0.5)
    fig.colorbar(sc, ax=a1, shrink=0.5, label="−log10 FDR")
    for n in (2, 10, 30):
        a1.scatter([], [], s=40 + n * 22, color="white", edgecolor=INK2, label=f"{n} genes")
    a1.legend(loc="upper left", bbox_to_anchor=(1.12, 0.35), labelspacing=1.3, title="overlap", fontsize=8)
    a1.set_title("A. Over-representation, top five terms per gene list (FDR < 0.05; universe = GPL570 genes)", loc="left")
    t = g[g["fdr"] < 0.05].sort_values("p_value")
    t = pd.concat([t[t["nes"] > 0].head(10), t[t["nes"] < 0].head(10)]).sort_values("nes")
    lab = t["term"].str.replace(r" \(GO:\d+\)", "", regex=True).str.slice(0, 62) + "  [" + t["library"] + "]"
    a2.barh(range(len(t)), t["nes"], color=np.where(t["nes"] > 0, "#e34948", "#2a78d6"))
    a2.set_yticks(range(len(t)), lab, fontsize=8), a2.axvline(0, color=INK2, lw=0.8)
    a2.set_xlabel("Normalised enrichment score (red: higher in TS; blue: lower in TS)")
    a2.set_title("B. Pre-ranked GSEA on the limma t-statistic, ten strongest sets each way (FDR < 0.05)", loc="left")
    return save(fig, out, "fig25_pathway_enrichment", {"ora": top, "gsea": t}, dpi)


def fig_network(T, out, dpi):
    n = pd.read_csv(need(T / "GSE46687" / "biology" / "ppi_nodes.csv"))
    e = pd.read_csv(T / "GSE46687" / "biology" / "ppi_edges.csv")
    G = nx.Graph()
    G.add_nodes_from(n["gene"])
    G.add_edges_from(zip(e["gene_a"], e["gene_b"]))
    G.remove_nodes_from([x for x in list(G) if G.degree(x) == 0])
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    ax.set_axis_off()
    if G.number_of_nodes():
        pos = nx.spring_layout(G, seed=3, k=0.9)
        info = n.set_index("gene")
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#c9c8c2", width=0.8)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=[80 + 40 * G.degree(x) for x in G],
                               node_color=[CATEGORY_COLOR.get(info.loc[x, "category"], "#b8b7b0") for x in G],
                               edgecolors=["#0b0b0b" if info.loc[x, "in_signature"] else "white" for x in G], linewidths=1.2)
        nx.draw_networkx_labels(G, {k: (v[0], v[1] - 0.09) for k, v in pos.items()}, ax=ax, font_size=8.5, verticalalignment="top")
        xs, ys = zip(*pos.values())
        ax.set_xlim(min(xs) - 0.25, max(xs) + 0.25), ax.set_ylim(min(ys) - 0.3, max(ys) + 0.2)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=v, label=k) for k, v in CATEGORY_COLOR.items() if k != "other"], fontsize=7, loc="lower left")
    ax.set_title(f"STRING v12 interactions (score >= 700) among signature and top DE genes; isolated nodes hidden\n"
                 f"black outline = stable signature gene; {G.number_of_nodes()} connected nodes, {G.number_of_edges()} edges", fontsize=9)
    return save(fig, out, "fig26_protein_network", n, dpi)
