"""Content-first file format, gene-identifier, orientation and scale detection."""
from __future__ import annotations

import gzip
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


class UnsupportedFormatError(ValueError):
    """File type is not handled by any adapter."""


class AmbiguousOrientationError(ValueError):
    """Cannot tell genes x samples from samples x genes."""


TEXT_EXT = {".csv", ".tsv", ".txt", ".tab"}


def _head(path: Path, n: int = 65536) -> bytes:
    with open(path, "rb") as fh:
        magic = fh.read(2)
    if magic == b"\x1f\x8b":
        with gzip.open(path, "rb") as fh:
            return fh.read(n)
    with open(path, "rb") as fh:
        return fh.read(n)


def detect_format(path: Path) -> str:
    """Return a format label; raise UnsupportedFormatError when nothing matches."""
    path = Path(path)
    if path.is_dir():
        names = {p.name.lower().removesuffix(".gz") for p in path.iterdir()}
        if "matrix.mtx" in names:
            return "10x_mtx"
        raise UnsupportedFormatError(f"{path} is a directory without a 10x matrix.mtx.")
    name = path.name.lower()
    core = name.removesuffix(".gz")
    with open(path, "rb") as fh:
        raw = fh.read(600)
    if not raw:
        raise UnsupportedFormatError(f"{path.name} is empty.")
    if name.endswith((".tar", ".tar.gz", ".tgz")) or raw[257:262] == b"ustar":
        return "tar"
    if raw[:4] == b"PK\x03\x04":
        if name.endswith(".xlsx"):
            return "xlsx"
        try:
            with zipfile.ZipFile(path) as z:
                return "xlsx" if "xl/workbook.xml" in z.namelist() else "zip"
        except zipfile.BadZipFile as e:
            raise UnsupportedFormatError(f"{path.name}: corrupt ZIP ({e}).") from e
    if raw[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        return "xls"
    if raw[:8] == b"\x89HDF\r\n\x1a\n":
        return "h5ad" if name.endswith(".h5ad") else "hdf5"
    try:
        head = _head(path)
    except (OSError, EOFError) as e:
        raise UnsupportedFormatError(f"{path.name}: unreadable or corrupt gzip ({e}).") from e
    if core.endswith(".cel") or head[:5] == b"[CEL]":
        return "cel"
    if core.endswith(".chp"):
        return "chp"
    if core.endswith((".fastq", ".fq")):
        return "fastq"
    if head[:14] == b"%%MatrixMarket":
        return "mtx"
    if core.endswith(".gmt"):
        return "gmt"
    if core.endswith((".gtf", ".gff", ".gff3")):
        return "gtf"
    if b"\x00" in head[:4096]:
        raise UnsupportedFormatError(f"{path.name}: unrecognised binary file.")
    text = head.decode("utf-8", errors="replace")
    if text.startswith("^DATABASE") or text.startswith("^SERIES") or "\n^SAMPLE" in text:
        return "geo_soft"
    if text.startswith("!Series_"):
        return "geo_series_matrix"
    first = text.splitlines()[0] if text else ""
    low = first.lower()
    if "expected_count" in low and "tpm" in low:
        return "rsem_genes"
    if "log2foldchange" in low or ("padj" in low and "pvalue" in low):
        return "de_result_table"
    if name.endswith("tags.tsv.gz") or "methylation_ratio" in name:
        return "non_expression_table"
    if Path(core).suffix in TEXT_EXT:
        if re.search(r"fastq|fq\.gz", text[:5000], re.I):
            return "fastq_manifest"
        return "delimited_matrix"
    raise UnsupportedFormatError(
        f"{path.name}: unsupported file type. Supported: CSV/TSV/TXT, XLSX/XLS, GEO series matrix/SOFT, TAR/GZ/ZIP, "
        "CEL, RSEM, H5AD, HDF5, 10x MTX, FASTQ manifests.")


ID_PATTERNS = {
    "ensembl_gene": re.compile(r"^ENSG(R\d{10}|\d{11})(\.\d+)?(_.+)?$"),
    "affy_probe": re.compile(r"^(AFFX-.+|\d{3,}(_[a-z])?(_[a-z])?_at)$"),
    "refseq": re.compile(r"^(NM|NR|XM|XR|NP)_\d+(\.\d+)?$"),
    "entrez": re.compile(r"^\d{1,9}$"),
    "hgnc_symbol": re.compile(r"^[A-Z][A-Z0-9orf\-\.]{1,20}$"),
}


def detect_id_type(ids, min_fraction: float = 0.6) -> tuple[str, float]:
    """Most likely identifier type with the fraction of identifiers that match it."""
    s = [str(i) for i in list(ids)[:5000]]
    if not s:
        return "unknown", 0.0
    for kind, pat in ID_PATTERNS.items():  # most specific first
        f = sum(bool(pat.match(i)) for i in s) / len(s)
        if f >= min_fraction:
            return kind, f
    return "unknown", 0.0


def detect_orientation(df: pd.DataFrame, known_symbols: set[str] | None = None) -> str:
    """'genes_by_samples' or 'samples_by_genes'; identifiers decide, shape never decides alone.

    With `known_symbols` (approved HGNC symbols), labels that merely look like symbols (e.g. S1, P12) are not counted.
    """
    if known_symbols:
        fr = np.mean([str(i) in known_symbols for i in list(df.index)[:5000]]) if len(df.index) else 0
        fc = np.mean([str(i) in known_symbols for i in list(df.columns)[:5000]]) if len(df.columns) else 0
        if fr >= 0.5 and fc <= 0.1:
            return "genes_by_samples"
        if fc >= 0.5 and fr <= 0.1:
            return "samples_by_genes"
    r, rf = detect_id_type(df.index)
    c, cf = detect_id_type(df.columns)
    strong = {"ensembl_gene", "affy_probe", "refseq"}
    if r in strong and c not in strong:
        return "genes_by_samples"
    if c in strong and r not in strong:
        return "samples_by_genes"
    if r == "hgnc_symbol" and c != "hgnc_symbol" and len(df) > 500:
        return "genes_by_samples"
    if c == "hgnc_symbol" and r != "hgnc_symbol" and df.shape[1] > 500:
        return "samples_by_genes"
    raise AmbiguousOrientationError(
        f"Orientation is ambiguous (rows look like {r} [{rf:.0%}], columns like {c} [{cf:.0%}], shape {df.shape}). "
        "Set 'orientation: genes_by_samples' or 'samples_by_genes' for this dataset in its stanza.")


def detect_scale(X: np.ndarray) -> dict:
    """Describe the value scale from the data themselves."""
    v = X[np.isfinite(X)]
    if v.size == 0:
        return {"scale": "unknown", "reason": "no finite values"}
    q = np.quantile(v, [0, .01, .25, .5, .75, .99, 1])
    info = dict(zip(("min", "q01", "q25", "median", "q75", "q99", "max"), map(float, q)))
    integers = bool(np.all(np.abs(v[:200000] - np.round(v[:200000])) < 1e-9))
    if q[0] < 0:
        scale, why = "log_or_standardized", "negative values are present"
    elif integers and q[-1] > 100:
        scale, why = "raw_counts", "all inspected values are non-negative integers"
    elif q[-1] > 50:
        scale, why = "linear", f"max {q[-1]:.0f} is far above any log2 intensity"
    else:
        scale, why = "log2", f"max {q[-1]:.1f} is within the log2 range"
    return {"scale": scale, "reason": why, "integers": integers, **info}
