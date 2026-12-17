"""Assemble the annotation table and record where every value came from."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from ..config import Config, sha256_file
from ..logging_config import get_logger
from ..preprocessing.gene_mapping import HgncMapper
from .evidence_scoring import score
from .genome_annotation import build_gene_table
from .par_annotation import SOURCE as PAR_SOURCE, annotate_par
from .xci_catalogue import TOMOFUJI_DOI, TUKIAINEN_DOI, load_tomofuji_blood, load_tukiainen

log = get_logger("annotation")

SOURCES = {
    "hgnc": ("hgnc_complete_set.txt", "HGNC complete set", "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"),
    "gencode": ("gencode.v47.basic.annotation.gtf.gz", "GENCODE v47 basic (GRCh38)", "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_47/gencode.v47.basic.annotation.gtf.gz"),
    "tukiainen": ("tukiainen2017_MOESM3.zip", f"Tukiainen et al. 2017, doi:{TUKIAINEN_DOI}", "https://static-content.springer.com/esm/art%3A10.1038%2Fnature24265/MediaObjects/41586_2017_BFnature24265_MOESM3_ESM.zip"),
    "tomofuji": ("tomofuji2024_PMC11406184_suppl.zip", f"Tomofuji et al. 2024, doi:{TOMOFUJI_DOI}", "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11406184/supplementaryFiles"),
    "string_links": ("9606.protein.links.v12.0.txt.gz", "STRING v12.0", "https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz"),
    "string_info": ("9606.protein.info.v12.0.txt.gz", "STRING v12.0", "https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz"),
    "reactome": ("ReactomePathways.gmt.zip", "Reactome (current release at download)", "https://reactome.org/download/current/ReactomePathways.gmt.zip"),
    "go_bp": ("GO_Biological_Process_2023.gmt", "GO BP 2023 (Enrichr library)", "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GO_Biological_Process_2023"),
    "go_cc": ("GO_Cellular_Component_2023.gmt", "GO CC 2023 (Enrichr library)", "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GO_Cellular_Component_2023"),
    "go_mf": ("GO_Molecular_Function_2023.gmt", "GO MF 2023 (Enrichr library)", "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GO_Molecular_Function_2023"),
    "kegg": ("KEGG_2021_Human.gmt", "KEGG 2021 Human (Enrichr library)", "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=KEGG_2021_Human"),
}

EXCLUDED_FROM_PRIOR = {
    "Liang 2026 [24]": "derived from GSE46687 and GSE126712 (training and external cohorts)",
    "Zhang 2020 [13]": "derived from GSE126712 (external cohort)",
    "Qi 2023 [20]": "derived from GSE46687 (training cohort)",
    "Xue 2022 [21]": "derived from GSE46687 (training cohort)",
    "Sim 2025 [22]": "uses GSE46687",
}


def source_path(cfg: Config, key: str) -> Path:
    return cfg.path("annotation_sources") / SOURCES[key][0]


def get_mapper(cfg: Config) -> HgncMapper:
    return HgncMapper(source_path(cfg, "hgnc"))


def source_manifest(cfg: Config) -> list[dict]:
    out = []
    for k, (fn, desc, url) in SOURCES.items():
        p = cfg.path("annotation_sources") / fn
        out.append({"key": k, "file": fn, "source": desc, "url": url, "present": p.exists(),
                    "sha256": sha256_file(p) if p.exists() else None,
                    "downloaded": str(date.fromtimestamp(p.stat().st_mtime)) if p.exists() else None})
    return out


def build_annotation(cfg: Config) -> pd.DataFrame:
    """Build data/annotations/gene_annotation.csv and its provenance JSON."""
    need = [k for k in ("hgnc", "gencode", "tukiainen", "tomofuji") if not source_path(cfg, k).exists()]
    if need:
        raise FileNotFoundError(f"Annotation sources missing: {need}. Run: python scripts/download_annotations.py")
    mapper = get_mapper(cfg)
    log.info("Reading GENCODE coordinates")
    t = build_gene_table(source_path(cfg, "gencode"), mapper)
    t["par"] = annotate_par(t)
    t = t.join(load_tukiainen(source_path(cfg, "tukiainen"), mapper)).join(load_tomofuji_blood(source_path(cfg, "tomofuji"), mapper))
    lit_path = cfg.path("annotations") / "literature_relevance.csv"
    if lit_path.exists():
        lit = pd.read_csv(lit_path, dtype=str, keep_default_na=False)
    else:
        log.warning("literature_relevance.csv is missing: B_g = 1 for every gene.")
        lit = pd.DataFrame(columns=["symbol", "source"])
    t = score(t, lit, cfg["dosage"])
    evid, doi = [], []
    srcs = lit.groupby("symbol")["source"].agg("; ".join) if len(lit) else pd.Series(dtype=str)
    for s, r in t.iterrows():
        e, d = [r["coordinate_source"]], []
        if r["par"]:
            e.append(PAR_SOURCE)
        if isinstance(r.get("xci_source"), str):
            e.append(r["xci_source"]); d.append(TUKIAINEN_DOI)
        if pd.notna(r.get("blood_xi_ratio")):
            e.append("Tomofuji 2024 Tables S4/S5 (scLinaX)"); d.append(TOMOFUJI_DOI)
        if s in srcs.index:
            e.append("TS literature: " + srcs[s])
        evid.append(" | ".join(e)); doi.append("; ".join(d))
    t["evidence_source"], t["doi"], t["annotation_date"] = evid, doi, date.today().isoformat()
    out = cfg.path("annotations") / "gene_annotation.csv"
    t.to_csv(out, encoding="utf-8")
    prov = {"built": date.today().isoformat(), "assembly": "GRCh38", "sources": source_manifest(cfg),
            "dosage_settings": cfg["dosage"], "excluded_from_prior": EXCLUDED_FROM_PRIOR,
            "annotation_sha256": sha256_file(out), "n_genes": len(t)}
    (cfg.path("annotations") / "annotation_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    log.info("Annotated %d genes; chrX categories: %s", len(t), t.loc[t["chromosome"] == "X", "category"].value_counts().to_dict())
    return t


def load_annotation(cfg: Config) -> pd.DataFrame:
    p = cfg.path("annotations") / "gene_annotation.csv"
    if not p.exists():
        raise FileNotFoundError("Gene annotation is missing. Run: python run.py annotate --dataset GSE46687")
    return pd.read_csv(p, index_col=0, low_memory=False, dtype={"chromosome": str, "entrez_id": str})
