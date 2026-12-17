"""Generic matrix readers: delimited text, Excel, H5AD, HDF5, 10x MTX."""
from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset_adapter import DataValidationError
from .format_detection import UnsupportedFormatError, detect_format, detect_orientation
from .geo_loader import open_text


def _delimiter(path: Path) -> str:
    with open_text(path) as fh:
        head = "".join(fh.readline() for _ in range(5))
    try:
        return csv.Sniffer().sniff(head, delimiters=",\t;").delimiter
    except csv.Error:
        return "\t" if "\t" in head else ","


def _numeric(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    num = df.apply(pd.to_numeric, errors="coerce")
    lost = int(num.isna().sum().sum() - df.isna().sum().sum())
    if lost:
        bad = [c for c in df if num[c].isna().sum() > df[c].isna().sum()]
        raise DataValidationError(
            f"{path.name}: {lost} non-numeric entries in columns {bad[:5]}. Annotation columns must be listed under "
            "'drop_columns' in the dataset stanza; they are never dropped silently.")
    return num


def load_matrix(path: Path, orientation: str | None = None, drop_columns: list[str] | None = None,
                sheet: str | int = 0, known_symbols: set[str] | None = None) -> pd.DataFrame:
    """Return samples x features. Orientation must be unambiguous or given explicitly."""
    path = Path(path)
    kind = detect_format(path)
    if kind == "delimited_matrix":
        df = pd.read_csv(path, sep=_delimiter(path), index_col=0, low_memory=False)
    elif kind in ("xlsx", "xls"):
        df = pd.read_excel(path, index_col=0, sheet_name=sheet)
    elif kind == "h5ad":
        import anndata
        a = anndata.read_h5ad(path)
        M = a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)
        return pd.DataFrame(M, index=a.obs_names.astype(str), columns=a.var_names.astype(str))
    elif kind == "hdf5":
        return _load_hdf5(path, orientation)
    elif kind == "10x_mtx":
        return load_10x(path)
    elif kind == "de_result_table":
        raise UnsupportedFormatError(f"{path.name} is a differential-expression result table, not sample-level expression.")
    elif kind in ("fastq", "fastq_manifest"):
        raise UnsupportedFormatError(f"{path.name} holds sequencing reads or a manifest; FASTQ is not an expression matrix.")
    else:
        raise UnsupportedFormatError(f"{path.name}: format '{kind}' is not an expression matrix.")
    df = df.drop(columns=drop_columns or [])
    df.index, df.columns = df.index.astype(str), df.columns.astype(str)
    o = orientation or detect_orientation(df, known_symbols)
    df = _numeric(df, path)
    return df.T if o == "genes_by_samples" else df


def _load_hdf5(path: Path, orientation: str | None) -> pd.DataFrame:
    import h5py
    with h5py.File(path, "r") as f:
        if "matrix" in f and "barcodes" in f["matrix"]:  # 10x HDF5
            from scipy.sparse import csc_matrix
            g = f["matrix"]
            M = csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:])).T.toarray()
            return pd.DataFrame(M, index=g["barcodes"][:].astype(str), columns=g["features"]["id"][:].astype(str))
    df = pd.read_hdf(path)
    df.index, df.columns = df.index.astype(str), df.columns.astype(str)
    return df.T if (orientation or detect_orientation(df)) == "genes_by_samples" else df


def load_10x(directory: Path) -> pd.DataFrame:
    """Cells x genes from matrix.mtx, features/genes.tsv and barcodes.tsv (optionally gzipped)."""
    from scipy.io import mmread

    def find(*names: str) -> Path:
        for n in names:
            for q in (directory / n, directory / f"{n}.gz"):
                if q.exists():
                    return q
        raise DataValidationError(f"{directory}: missing {' or '.join(names)}.")

    mp = find("matrix.mtx")
    with (gzip.open(mp, "rb") if mp.suffix == ".gz" else open(mp, "rb")) as fh:
        M = mmread(fh).T.toarray()
    feats = pd.read_csv(find("features.tsv", "genes.tsv"), sep="\t", header=None)[0].astype(str)
    cells = pd.read_csv(find("barcodes.tsv"), sep="\t", header=None)[0].astype(str)
    return pd.DataFrame(M, index=cells.to_numpy(), columns=feats.to_numpy())


def load_de_table(path: Path) -> pd.DataFrame:
    """Read a precomputed differential-expression table (context only)."""
    df = pd.read_csv(path, sep=_delimiter(path))
    if str(df.columns[0]).startswith("Unnamed"):
        df = df.rename(columns={df.columns[0]: "feature"})
    return df
