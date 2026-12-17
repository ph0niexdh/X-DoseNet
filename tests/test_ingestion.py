"""Loaders, format detection, archive safety (SYNTHETIC files)."""
import gzip
import io
import tarfile
import zipfile

import numpy as np
import pandas as pd
import pytest

from xdosenet.ingestion.archive_handler import UnsafeArchiveError, extract_archive
from xdosenet.ingestion.format_detection import (AmbiguousOrientationError, UnsupportedFormatError, detect_format,
                                                 detect_id_type, detect_orientation, detect_scale)
from xdosenet.ingestion.matrix_loader import load_matrix


def test_unsupported_file_type_gives_clear_error(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"\x00\x01\x02binary")
    with pytest.raises(UnsupportedFormatError, match="unsupported|unrecognised"):
        detect_format(p)
    q = tmp_path / "empty.csv"
    q.write_text("")
    with pytest.raises(UnsupportedFormatError, match="empty"):
        detect_format(q)


def test_fastq_is_not_an_expression_matrix(tmp_path):
    p = tmp_path / "r1.fastq.gz"
    with gzip.open(p, "wt") as f:
        f.write("@r1\nACGT\n+\nIIII\n")
    assert detect_format(p) == "fastq"
    with pytest.raises(UnsupportedFormatError, match="FASTQ"):
        load_matrix(p)


def test_orientation_and_ids(tmp_path):
    genes = [f"ENSG{str(i).zfill(11)}" for i in range(30)]
    df = pd.DataFrame(np.random.default_rng(0).random((30, 4)), index=genes, columns=["s1", "s2", "s3", "s4"])
    assert detect_orientation(df) == "genes_by_samples"
    assert detect_orientation(df.T) == "samples_by_genes"
    p = tmp_path / "m.tsv"
    df.to_csv(p, sep="\t")
    out = load_matrix(p)
    assert out.shape == (4, 30)
    assert detect_id_type(["1007_s_at", "1053_at", "AFFX-BioB-5_at"])[0] == "affy_probe"
    assert detect_id_type(["ENSGR0000002586.17_CD99"])[0] == "ensembl_gene"
    amb = pd.DataFrame(np.ones((3, 3)), index=["a", "b", "c"], columns=["d", "e", "f"])
    with pytest.raises(AmbiguousOrientationError):
        detect_orientation(amb)


def test_xlsx_and_annotation_columns(tmp_path):
    df = pd.DataFrame({"gene": [f"ENSG{str(i).zfill(11)}" for i in range(5)], "desc": list("abcde"), "s1": range(5), "s2": range(5)})
    p = tmp_path / "m.xlsx"
    df.to_excel(p, index=False)
    with pytest.raises(Exception, match="non-numeric"):
        load_matrix(p)
    assert load_matrix(p, drop_columns=["desc"]).shape == (2, 5)


def test_scale_detection():
    assert detect_scale(np.array([[100.5, 5000.2, 20000.7]]))["scale"] == "linear"
    assert detect_scale(np.array([[2.0, 8.0, 14.0]]))["scale"] == "log2"
    assert detect_scale(np.array([[0.0, 10.0, 3000.0]]))["scale"] == "raw_counts"


def test_log_transform_refuses_log_data():
    from xdosenet.ingestion.dataset_adapter import DataValidationError
    from xdosenet.preprocessing.transformation import log2p1
    with pytest.raises(DataValidationError):
        log2p1(pd.DataFrame([[2.0, 8.0, 14.0]]))


def _tar(path, members):
    with tarfile.open(path, "w") as tf:
        for name, data in members:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


def test_archive_traversal_is_rejected(tmp_path):
    p = tmp_path / "bad.tar"
    _tar(p, [("../evil.txt", b"x")])
    with pytest.raises(UnsafeArchiveError):
        extract_archive(p, tmp_path / "out")


def test_nested_archives_no_overwrite_and_duplicates(tmp_path):
    inner = tmp_path / "inner.zip"
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("a.txt", "same")
    outer = tmp_path / "outer.tar"
    _tar(outer, [("inner.zip", inner.read_bytes()), ("b.txt", b"same")])
    out = tmp_path / "out"
    recs = extract_archive(outer, out)
    names = {r.member: r for r in recs}
    assert names["a.txt"].action == "extracted"
    assert "duplicate content" in names["a.txt"].note
    (out / "outer" / "b.txt").write_text("changed")
    recs2 = extract_archive(outer, out)
    assert any(r.action == "conflict_not_overwritten" for r in recs2)
    assert (out / "outer" / "b.txt").read_text() == "changed"


def test_duplicate_samples_are_found():
    from xdosenet.preprocessing.sample_validation import find_duplicates
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(4, 50)), index=["a", "b", "c", "d"])
    X.loc["d"] = X.loc["a"]
    obs = pd.DataFrame({"char_individual": ["1", "2", "2", "3"]}, index=X.index)
    d = find_duplicates(X, obs)
    assert {"identical expression", "same individual"} <= set(d["kind"])


def test_orientation_uses_known_symbols_when_given():
    """Sample names such as S1 look like gene symbols; the HGNC list resolves the orientation."""
    genes = ["TP53", "XIST", "GAPDH", "CD99", "KDM6A", "ZFX"]
    df = pd.DataFrame(np.ones((6, 3)), index=genes, columns=["S1", "S2", "S3"])
    with pytest.raises(AmbiguousOrientationError):
        detect_orientation(df)
    assert detect_orientation(df, set(genes)) == "genes_by_samples"
    assert detect_orientation(df.T, set(genes)) == "samples_by_genes"


def test_compatibility_without_reference_is_not_training_for_other_roles():
    from xdosenet.ingestion.compatibility import compatibility_report
    from xdosenet.ingestion.dataset_adapter import ExpressionDataset
    X = pd.DataFrame(np.ones((2, 2)), index=["a", "b"], columns=["G1", "G2"])
    obs = pd.DataFrame({"group": ["TS", "control"], "status": ["included"] * 2}, index=X.index)
    var = pd.DataFrame({"gene": ["G1", "G2"]}, index=X.columns)
    ds = ExpressionDataset("NEW", X, obs, var, role="external_validation")
    rep = compatibility_report(ds, None, {"organism": "Homo sapiens", "tissue": "blood"})
    assert rep["permitted_roles"] == ["context"] and not rep["role_is_permitted"]
