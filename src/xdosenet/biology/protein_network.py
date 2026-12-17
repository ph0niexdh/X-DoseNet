"""STRING v12 protein interaction network for a gene list."""
from __future__ import annotations

import gzip
from pathlib import Path

import networkx as nx
import pandas as pd


def load_string(links: Path, info: Path, genes: set[str], min_score: int) -> nx.Graph:
    """Induced subgraph of `genes` (by STRING preferred name) at combined score >= min_score."""
    inf = pd.read_csv(info, sep="\t", usecols=[0, 1])
    inf.columns = ["protein", "symbol"]
    pid = dict(zip(inf["protein"], inf["symbol"]))
    wanted = {p for p, s in pid.items() if s in genes}
    G = nx.Graph()
    G.add_nodes_from(sorted(g for g in genes if g in set(pid.values())))
    with gzip.open(links, "rt") as fh:
        next(fh)
        for line in fh:
            a, b, sc = line.split()
            if a in wanted and b in wanted and int(sc) >= min_score:
                G.add_edge(pid[a], pid[b], score=int(sc))
    return G


def network_tables(G: nx.Graph) -> tuple[pd.DataFrame, pd.DataFrame]:
    bc = nx.betweenness_centrality(G) if G.number_of_edges() else {n: 0.0 for n in G}
    comp = {n: i for i, c in enumerate(sorted(nx.connected_components(G), key=len, reverse=True)) for n in c}
    nodes = pd.DataFrame({"gene": list(G.nodes), "degree": [G.degree(n) for n in G], "betweenness": [bc[n] for n in G],
                          "component": [comp[n] for n in G]}).sort_values(["degree", "betweenness"], ascending=False)
    edges = pd.DataFrame([{"gene_a": a, "gene_b": b, "combined_score": d["score"]} for a, b, d in G.edges(data=True)],
                         columns=["gene_a", "gene_b", "combined_score"])
    return nodes, edges
