"""Labels against GEO metadata; annotation provenance (uses the real GEO files when present)."""
import json

import pandas as pd
import pytest

from conftest import real_data_available
from xdosenet.ingestion.dataset_adapter import DataValidationError
from xdosenet.preprocessing.metadata_parser import assign_groups
from xdosenet.preprocessing.sample_validation import require_resolved


def test_unknown_karyotype_blocks_preparation():
    meta = pd.DataFrame({"char_karyotype": ["46XX", "45Xm", "45,X/46,XX"], "title": ["", "", ""]}, index=["G1", "G2", "G3"])
    rep = assign_groups(meta, {"field": "karyotype", "map": {"46XX": "control", "45Xm": "TS"}}, "SYN")
    assert rep.loc["G3", "status"] == "unresolved"
    with pytest.raises(DataValidationError, match="unresolved"):
        require_resolved(rep, pd.DataFrame(), "SYN")


def test_gse46687_labels_match_geo(cfg):
    p = cfg.path("raw") / "GSE46687_series_matrix.txt.gz"
    if not p.exists():
        pytest.skip("GSE46687 not present")
    from xdosenet.ingestion.geo_loader import read_series_matrix, read_soft
    from xdosenet.preprocessing.sample_validation import cross_check_labels
    _, meta, _ = read_series_matrix(p)
    st = cfg.dataset("GSE46687")
    rep = assign_groups(meta, st["label"], "GSE46687")
    assert rep["group"].value_counts().to_dict() == {"TS": 26, "control": 10}
    soft = read_soft(cfg.path("raw") / "GSE46687_family.soft.gz")["samples"]
    chk = cross_check_labels(rep, meta, st["label"], soft)
    assert (chk["soft_record"] == "agree").all() and (chk["title_check"] == "agree").all()
    assert (chk["description_check"] == "agree").all()


def test_gse126712_labels(cfg):
    if not (cfg.path("raw") / "GSE126712_family.soft.gz").exists():
        pytest.skip("GSE126712 metadata not present")
    from xdosenet.ingestion.geo_loader import read_soft
    meta = read_soft(cfg.path("raw") / "GSE126712_family.soft.gz")["samples"]
    rep = assign_groups(meta, cfg.dataset("GSE126712")["label"], "GSE126712")
    inc = rep[rep["status"] == "included"]
    assert inc["group"].value_counts().to_dict() == {"control": 14, "TS": 13}
    assert set(rep.loc[rep["karyotype"].isin(["XY", "XXY"]), "status"]) == {"excluded"}


def test_annotation_sources_and_versions_saved(cfg):
    p = cfg.path("annotations") / "annotation_provenance.json"
    if not p.exists():
        pytest.skip("annotation not built")
    prov = json.loads(p.read_text(encoding="utf-8"))
    assert prov["assembly"] == "GRCh38"
    used = {s["key"]: s for s in prov["sources"]}
    for k in ("hgnc", "gencode", "tukiainen", "tomofuji"):
        assert used[k]["present"] and len(used[k]["sha256"]) == 64
    assert "Liang 2026 [24]" in prov["excluded_from_prior"]


def test_annotation_categories(cfg):
    p = cfg.path("annotations") / "gene_annotation.csv"
    if not p.exists():
        pytest.skip("annotation not built")
    a = pd.read_csv(p, index_col=0, low_memory=False, dtype={"chromosome": str})
    assert a.loc["XIST", "category"] == "escape" and a.loc["CD99", "par"] == "PAR1"
    assert a.loc["VAMP7", "par"] == "PAR2" and a.loc["GAPDH", "category"] == "autosomal"
    x = a[a["chromosome"] == "X"]
    assert (x["category"] == "unresolved_X").sum() > 0          # unannotated genes are not called subject
    assert (a.loc[a["category"] == "autosomal", "S"] == 0).all()
    for col in ("ensembl_id", "start", "end", "assembly", "evidence_source", "confidence", "annotation_date", "tissue_relevance", "doi"):
        assert col in a.columns
