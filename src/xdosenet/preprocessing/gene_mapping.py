"""Feature identifiers to current HGNC symbols, with ambiguity reporting."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


class HgncMapper:
    """Resolve symbols, aliases, previous symbols, Entrez and Ensembl IDs to approved symbols."""

    def __init__(self, hgnc_tsv: Path):
        if not Path(hgnc_tsv).exists():
            raise FileNotFoundError(f"HGNC table missing: {hgnc_tsv}. Run: python scripts/download_annotations.py")
        h = pd.read_csv(hgnc_tsv, sep="\t", dtype=str, keep_default_na=False, low_memory=False)
        h = h[h["status"] == "Approved"]
        self.table = h.set_index("symbol")
        self.approved = set(h["symbol"])
        self.entrez = dict(zip(h["entrez_id"], h["symbol"]))
        self.ensembl = dict(zip(h["ensembl_gene_id"], h["symbol"]))
        self.alt: dict[str, set[str]] = {}
        for col in ("prev_symbol", "alias_symbol"):
            for sym, v in zip(h["symbol"], h[col]):
                for a in filter(None, v.split("|")):
                    self.alt.setdefault(a, set()).add(sym)
        self.refseq: dict[str, str] = {}
        for sym, v in zip(h["symbol"], h["refseq_accession"]):
            for a in filter(None, v.split("|")):
                self.refseq[a.split(".")[0]] = sym
        for d in (self.entrez, self.ensembl):
            d.pop("", None)

    def symbol(self, name: str) -> tuple[str | None, str]:
        if name in self.approved:
            return name, "approved"
        c = self.alt.get(name, set())
        if len(c) == 1:
            return next(iter(c)), "previous_or_alias"
        return None, "ambiguous_alias" if len(c) > 1 else "unknown"

    def resolve(self, value: str, id_type: str) -> tuple[str | None, str]:
        v = str(value).strip()
        if id_type == "ensembl_gene":
            base, _, tail = v.partition("_")
            s = self.ensembl.get(base.split(".")[0].replace("ENSGR", "ENSG0"))  # ENSGR = PAR copy on Y
            if s:
                return s, "ensembl"
            return self.symbol(tail) if tail else (None, "unknown")
        if id_type in ("entrez", "refseq"):
            s = self.entrez.get(v) if id_type == "entrez" else self.refseq.get(v.split(".")[0])
            return s, id_type if s else "unknown"
        return self.symbol(v)


def map_gpl570(table: pd.DataFrame, mapper: HgncMapper) -> pd.DataFrame:
    """Probe set to gene via GPL570 Entrez IDs, falling back to symbols. Multi-gene probes are not mapped."""
    rows = []
    for pid, sym, ent in zip(table["ID"], table["Gene Symbol"], table["ENTREZ_GENE_ID"]):
        ents = [e.strip() for e in ent.split("///") if e.strip()]
        syms = [s.strip() for s in sym.split("///") if s.strip()]
        genes = {g for g in (mapper.entrez.get(e) for e in ents) if g}
        how = "entrez"
        if not genes:
            genes = {g for g, _ in (mapper.symbol(s) for s in syms) if g}
            how = "symbol"
        if len(genes) == 1:
            rows.append((pid, next(iter(genes)), "unique", how, sym, ent))
        elif len(genes) > 1:
            rows.append((pid, "", "ambiguous_multi_gene", how, ";".join(sorted(genes)), ent))
        else:
            rows.append((pid, "", "unmapped", "", sym, ent))
    return pd.DataFrame(rows, columns=["feature", "gene", "map_status", "map_source",
                                       "platform_symbol", "platform_entrez"]).set_index("feature")


def map_generic(ids: pd.Index, id_type: str, mapper: HgncMapper) -> pd.DataFrame:
    rows = []
    for i in ids:
        g, how = mapper.resolve(i, id_type)
        rows.append((i, g or "", "unique" if g else how, id_type))
    return pd.DataFrame(rows, columns=["feature", "gene", "map_status", "map_source"]).set_index("feature")


def mapping_report(var: pd.DataFrame) -> pd.DataFrame:
    n = var["map_status"].value_counts().rename("n_features").rename_axis("item").reset_index()
    mapped = var.loc[var["map_status"] == "unique", "gene"]
    extra = pd.DataFrame({"item": ["distinct genes", "genes with more than one feature"],
                          "n_features": [mapped.nunique(), int((mapped.value_counts() > 1).sum())]})
    return pd.concat([n, extra], ignore_index=True)
