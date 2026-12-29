"""Stage 7 driver: enrichment, GSEA, XCI-category tests, PPI network and cross-cohort context."""
from __future__ import annotations

import networkx as nx
import pandas as pd

from ..annotation.annotation_provenance import load_annotation, source_path
from ..annotation.evidence_scoring import with_report_class
from ..config import Config, write_manifest
from ..ingestion.dataset_adapter import ExpressionDataset
from ..logging_config import get_logger
from .enrichment import category_enrichment, ora
from .gene_sets import load_libraries
from .gsea import prerank_gsea
from .protein_network import load_string, network_tables

log = get_logger("biology")

STABLE = 0.5  # gene selected in at least half of the 25 outer training folds


def gene_lists(cfg: Config, name: str) -> dict[str, set[str]]:
    t = cfg.path("results") / "tables" / name
    out: dict[str, set[str]] = {}
    for f, cols in (("nested_cv_selection_frequency.csv", ("XDOSENET", "EN", "LASSO")),
                    ("ablation_selection_frequency.csv", ("XD_noXIC", "EN_noXIC", "XD_noDosageGenes"))):
        if (t / f).exists():
            fr = pd.read_csv(t / f, index_col=0)
            for c in cols:
                if c in fr:
                    out[f"stable_{c}"] = set(fr.index[fr[c] >= STABLE])
    de = t / "de_limma_gene.csv"
    if de.exists():
        d = pd.read_csv(de, index_col=0)
        sig = d[d["fdr"] < cfg["differential_expression"]["fdr"]]
        out["DE_up_in_TS"], out["DE_down_in_TS"] = set(sig.index[sig["log2_fold_change"] > 0]), set(sig.index[sig["log2_fold_change"] < 0])
    return {k: v for k, v in out.items() if v}


def run_biology(cfg: Config, name: str) -> dict:
    bdir = cfg.out("tables", name, "biology", "x").parent
    ann = with_report_class(load_annotation(cfg))
    ds = ExpressionDataset.load(cfg.path("processed"), name)
    universe = set(ds.var["gene"]) - {""}
    lists = gene_lists(cfg, name)
    if not lists:
        raise RuntimeError("No gene lists: run differential-expression and train first.")
    libs, missing = load_libraries(cfg)
    e = cfg["enrichment"]
    summary: dict = {"universe": len(universe), "lists": {k: len(v) for k, v in lists.items()}, "missing_libraries": missing}
    pd.DataFrame([{"list": k, "n": len(v), "genes": ";".join(sorted(v)) if len(v) <= 300 else f"{len(v)} genes"} for k, v in lists.items()]
                 ).to_csv(bdir / "gene_lists.csv", index=False)
    ora_all = []
    for ln, genes in lists.items():
        for lib, sets in libs.items():
            r = ora(genes, universe, sets, e["min_set"], e["max_set"]).assign(list=ln, library=lib)
            ora_all.append(r)
        category_enrichment(genes, universe, ann["category"]).assign(list=ln).to_csv(bdir / f"xci_category_enrichment_{ln}.csv", index=False)
    O = pd.concat(ora_all) if ora_all else pd.DataFrame()
    O.to_csv(bdir / "ora_all.csv", index=False)
    sig = O[O["fdr"] < e["fdr"]].groupby(["list", "library"]).size() if len(O) else pd.Series(dtype=int)
    summary["ora_significant"] = {f"{a} / {b}": int(n) for (a, b), n in sig.items()}
    de = cfg.path("results") / "tables" / name / "de_limma_gene.csv"
    if de.exists():
        t = pd.read_csv(de, index_col=0)["t"]
        G = []
        for lib, sets in libs.items():
            log.info("GSEA %s (%d sets)", lib, len(sets))
            G.append(prerank_gsea(t, sets, 15, e["max_set"], e["gsea_permutations"], cfg.seed).assign(library=lib))
        G = pd.concat(G)
        G.to_csv(bdir / "gsea_preranked_limma_t.csv", index=False)
        summary["gsea_significant"] = {k: int(v) for k, v in G[G["fdr"] < e["fdr"]].groupby("library").size().items()}
    summary["network"] = _network(cfg, name, lists, bdir)
    summary["context"] = _context(cfg, name, lists, bdir)
    write_manifest(cfg, "biology", name, sorted(bdir.glob("*.csv")), {"summary": summary})
    return summary


def _network(cfg: Config, name: str, lists: dict, bdir) -> dict:
    links, info = source_path(cfg, "string_links"), source_path(cfg, "string_info")
    if not (links.exists() and info.exists()):
        log.error("STRING files missing: network not built (python scripts/download_annotations.py)")
        return {"status": "not run: STRING files missing"}
    seeds = set().union(*(v for k, v in lists.items() if k.startswith("stable_")))
    de = cfg.path("results") / "tables" / name / "de_limma_gene.csv"
    n_max = cfg["network"]["max_seed_genes"]
    if de.exists() and len(seeds) < n_max:
        d = pd.read_csv(de, index_col=0)
        seeds |= set(d[d["fdr"] < 0.05].sort_values("p_value").index[: n_max - len(seeds)])
    G = load_string(links, info, seeds, cfg["network"]["string_min_score"])
    nodes, edges = network_tables(G)
    ann = with_report_class(load_annotation(cfg))
    nodes = nodes.join(ann[["chromosome", "category"]], on="gene")
    nodes["in_signature"] = nodes["gene"].isin(set().union(*(v for k, v in lists.items() if k.startswith("stable_"))))
    nodes.to_csv(bdir / "ppi_nodes.csv", index=False)
    edges.to_csv(bdir / "ppi_edges.csv", index=False)
    nx.write_graphml(G, bdir / "ppi_network.graphml")
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "min_score": cfg["network"]["string_min_score"],
            "hubs": list(nodes["gene"][:10])}


def _context(cfg: Config, name: str, lists: dict, bdir) -> dict:
    """Direction of each stable gene list in the context datasets (cultured non-blood cells; descriptive only)."""
    de = cfg.path("results") / "tables" / name / "de_limma_gene.csv"
    if not de.exists():
        return {}
    d = pd.read_csv(de, index_col=0)
    rows, summary = [], []
    for ctx, st in cfg.datasets.items():
        p = cfg.path("results") / "tables" / ctx / "context_de.csv"
        if st.get("role") != "context" or not p.exists():
            continue
        c = pd.read_csv(p)
        for contrast, g in c.groupby("contrast"):
            g = g.set_index("gene")
            for ln, genes in lists.items():
                if not ln.startswith("stable_"):
                    continue
                common = sorted(genes & set(g.index) & set(d.index))
                same = [(d.loc[x, "log2_fold_change"] > 0) == (g.loc[x, "log2_fold_change"] > 0) for x in common]
                rows += [{"list": ln, "dataset": ctx, "contrast": contrast, "gene": x, "lfc_training": d.loc[x, "log2_fold_change"],
                          "lfc_context": g.loc[x, "log2_fold_change"], "padj_context": g.loc[x, "padj"], "same_direction": s_}
                         for x, s_ in zip(common, same)]
                summary.append({"list": ln, "list_size": len(genes), "dataset": ctx, "contrast": contrast,
                                "genes_measured": len(common), "same_direction": int(sum(same))})
    pd.DataFrame(rows).to_csv(bdir / "context_concordance.csv", index=False)
    sm = pd.DataFrame(summary)
    sm.to_csv(bdir / "context_concordance_summary.csv", index=False)
    return {f"{r.list} | {r.dataset}:{r.contrast}": f"{r.same_direction}/{r.genes_measured}" for r in sm.itertuples()}
