"""Gene coordinates from a GENCODE GTF and identifiers from HGNC."""
from __future__ import annotations

import gzip
import re
from pathlib import Path

import pandas as pd

from ..preprocessing.gene_mapping import HgncMapper

_ATTR = re.compile(r'(\w+) "([^"]*)"')


def read_gencode_genes(gtf: Path) -> pd.DataFrame:
    """One row per gene record (GRCh38, 1-based closed coordinates)."""
    rows = []
    with gzip.open(gtf, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if f[2] != "gene":
                continue
            a = dict(_ATTR.findall(f[8]))
            rows.append((a["gene_id"], a.get("gene_name", ""), f[0].removeprefix("chr"), int(f[3]), int(f[4]),
                         f[6], a.get("gene_type", ""), "PAR" in f[8]))
    return pd.DataFrame(rows, columns=["ensembl_version", "gene_name", "chromosome", "start", "end", "strand",
                                       "biotype", "par_tag"])


def build_gene_table(gtf: Path, mapper: HgncMapper) -> pd.DataFrame:
    """Coordinates indexed by approved HGNC symbol; X copy is kept for PAR genes."""
    g = read_gencode_genes(gtf)
    g["ensembl_id"] = g["ensembl_version"].str.split(".").str[0].str.replace("_PAR_Y", "", regex=False)
    sym = [mapper.ensembl.get(e) or mapper.symbol(n)[0] or "" for e, n in zip(g["ensembl_id"], g["gene_name"])]
    g["symbol"] = sym
    g = g[g["symbol"] != ""]
    g["order"] = g["chromosome"].map({"X": 0}).fillna(1) + g["biotype"].ne("protein_coding") * 0.1
    g = g.sort_values("order", kind="stable").drop_duplicates("symbol").set_index("symbol")
    g["entrez_id"] = [mapper.table["entrez_id"].get(s, "") for s in g.index]
    g["coordinate_source"] = "GENCODE v47 basic"
    # Genes absent from the basic set keep their HGNC cytogenetic location, without coordinates.
    missing = [s for s in mapper.approved if s not in g.index]
    loc = mapper.table.loc[missing, "location"]
    extra = pd.DataFrame(index=missing)
    extra["chromosome"] = loc.str.extract(r"^(\d{1,2}|X|Y|mitochondria)", expand=False).replace({"mitochondria": "M"})
    extra["ensembl_id"] = mapper.table.loc[missing, "ensembl_gene_id"]
    extra["entrez_id"] = mapper.table.loc[missing, "entrez_id"]
    extra["biotype"] = mapper.table.loc[missing, "locus_type"]
    extra["coordinate_source"] = "HGNC cytoband only"
    cols = ["ensembl_id", "entrez_id", "chromosome", "start", "end", "strand", "biotype", "coordinate_source"]
    out = pd.concat([g[cols], extra.reindex(columns=cols)])
    out["assembly"] = "GRCh38"
    out["chromosome"] = out["chromosome"].fillna("unknown")
    out.index.name = "symbol"
    return out
