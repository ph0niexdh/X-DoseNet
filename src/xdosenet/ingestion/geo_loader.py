"""GEO Series Matrix, SOFT family and GEO supplementary (RSEM, CEL header) readers."""
from __future__ import annotations

import csv
import gzip
import io
import re
import tarfile
from pathlib import Path

import pandas as pd

from .dataset_adapter import DataValidationError


def open_text(path: Path):
    with open(path, "rb") as fh:
        gz = fh.read(2) == b"\x1f\x8b"
    return (gzip.open(path, "rt", encoding="utf-8", errors="replace") if gz
            else open(path, encoding="utf-8", errors="replace"))


def _finalise(samples: dict[str, dict[str, list[str]]]) -> pd.DataFrame:
    """Flatten repeated fields; 'key: value' characteristics become char_<key> columns."""
    rows = {}
    for gsm, rec in samples.items():
        row = {k: " | ".join(v) for k, v in rec.items()}
        for c in rec.get("characteristics", []):
            if ":" in c:
                key, val = c.split(":", 1)
                key = "char_" + re.sub(r"\W+", "_", key.strip().lower())
                row[key] = f"{row[key]} | {val.strip()}" if key in row else val.strip()
        rows[gsm] = row
    df = pd.DataFrame.from_dict(rows, orient="index").fillna("")
    df.index.name = "sample"
    return df


def read_series_matrix(path: Path) -> tuple[pd.DataFrame | None, pd.DataFrame, dict[str, list[str]]]:
    """Return (samples x features or None, sample metadata, series-level fields)."""
    series: dict[str, list[str]] = {}
    cols: list[tuple[str, list[str]]] = []
    table: list[str] = []
    in_table = False
    with open_text(path) as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
            elif line.startswith("!series_matrix_table_end"):
                in_table = False
            elif in_table:
                table.append(line)
            elif line.startswith("!Series_"):
                k, *v = next(csv.reader([line], delimiter="\t"))
                series.setdefault(k[8:], []).extend(v)
            elif line.startswith("!Sample_"):
                k, *v = next(csv.reader([line], delimiter="\t"))
                cols.append((k[8:], v))
    ids = next((v for k, v in cols if k == "geo_accession"), None)
    if not ids:
        raise DataValidationError(f"{path}: no !Sample_geo_accession line.")
    samples: dict[str, dict[str, list[str]]] = {i: {} for i in ids}
    for k, vals in cols:
        if len(vals) != len(ids):
            raise DataValidationError(f"{path}: {k} has {len(vals)} values for {len(ids)} samples.")
        for i, v in zip(ids, vals):
            if k.startswith("characteristics_ch"):
                if v:
                    samples[i].setdefault("characteristics", []).append(v)
            else:
                samples[i].setdefault(k, []).append(v)
    X = None
    if len(table) > 1:
        df = pd.read_csv(io.StringIO("\n".join(table)), sep="\t", index_col=0, low_memory=False)
        df.index, df.columns = df.index.astype(str), df.columns.astype(str)
        if list(df.columns) != ids:
            raise DataValidationError(f"{path}: table columns do not match sample accessions.")
        X = df.apply(pd.to_numeric, errors="coerce").T
    return X, _finalise(samples), series


def read_soft(path: Path, want_tables: bool = False) -> dict:
    """Parse a SOFT family file: series, samples, platform table and optional sample tables."""
    out: dict = {"series": {}, "platforms": {}, "platform_tables": {}, "sample_tables": {}}
    samples: dict[str, dict[str, list[str]]] = {}
    kind = cur = None
    buf: list[str] | None = None
    with open_text(path) as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            if line.startswith("^"):
                k, _, v = line[1:].partition(" = ")
                kind, cur = k.strip(), v.strip()
                if kind == "SAMPLE":
                    samples[cur] = {}
                elif kind == "PLATFORM":
                    out["platforms"][cur] = {}
            elif line.startswith("!") and line.endswith("table_begin"):
                buf = [] if (kind == "PLATFORM" or (kind == "SAMPLE" and want_tables)) else None
            elif line.startswith("!") and line.endswith("table_end"):
                if buf:
                    t = pd.read_csv(io.StringIO("\n".join(buf)), sep="\t", dtype=str, keep_default_na=False,
                                    quoting=csv.QUOTE_NONE, low_memory=False)
                    out["platform_tables" if kind == "PLATFORM" else "sample_tables"][cur] = t
                buf = None
            elif line.startswith("!"):
                k, _, v = line[1:].partition(" = ")
                k = k.strip().split("_", 1)[-1]
                if kind == "SAMPLE":
                    samples[cur].setdefault("characteristics" if k.startswith("characteristics_ch") else k, []).append(v)
                elif kind == "SERIES":
                    out["series"].setdefault(k, []).append(v)
                elif kind == "PLATFORM":
                    out["platforms"][cur].setdefault(k, []).append(v)
            elif buf is not None and line and not line.startswith("#"):
                buf.append(line)
    out["samples"] = _finalise(samples)
    return out


_DATE = re.compile(rb"(\d\d)[/-](\d\d)[/-](\d\d) (\d\d):(\d\d):(\d\d)")


def cel_scan_dates(tar_path: Path) -> pd.Series:
    """Scan timestamps from CEL headers inside a GEO RAW tar, keyed by GSM accession."""
    out = {}
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if not m.isfile() or not re.search(r"\.CEL(\.gz)?$", m.name, re.I):
                continue
            fh = tf.extractfile(m)
            raw = (gzip.open(fh) if m.name.lower().endswith(".gz") else fh).read(200_000)
            hit = _DATE.search(raw.replace(b"\0", b""))
            gsm = re.search(r"GSM\d+", m.name)
            if gsm:
                if hit:
                    mo, da, yr, hh, mi, ss = (int(x) for x in hit.groups())
                    out[gsm.group()] = pd.Timestamp(2000 + yr if yr < 80 else 1900 + yr, mo, da, hh, mi, ss)
                else:
                    out[gsm.group()] = pd.NaT
    return pd.Series(out, name="scan_date", dtype="datetime64[ns]")


def read_rsem_tar(tar_path: Path, value: str = "TPM", pattern: str = r"genes\.results") -> pd.DataFrame:
    """samples x genes matrix from RSEM *.genes.results members of a GEO RAW tar."""
    cols: dict = {}
    ref = None
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if not m.isfile() or not re.search(pattern, m.name):
                continue
            fh = tf.extractfile(m)
            df = pd.read_csv(gzip.open(fh) if m.name.endswith(".gz") else fh, sep="\t", usecols=["gene_id", value])
            if ref is None:
                ref = df["gene_id"]
            elif not ref.equals(df["gene_id"]):
                raise DataValidationError(f"{m.name}: gene order differs between RSEM files.")
            cols[re.search(r"GSM\d+", m.name).group()] = df[value].to_numpy()
    if not cols:
        raise DataValidationError(f"{tar_path.name}: no RSEM gene results matched {pattern!r}.")
    return pd.DataFrame(cols, index=ref.astype(str).to_numpy()).T
