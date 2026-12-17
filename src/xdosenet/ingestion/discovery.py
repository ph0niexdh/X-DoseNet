"""Recursive dataset discovery and stanza templates for new datasets."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import yaml

from ..config import Config, sha256_file
from ..logging_config import get_logger
from .format_detection import UnsupportedFormatError, detect_format

log = get_logger("discovery")
_GSE = re.compile(r"(GSE\d+)", re.I)

ROLE_HINT = {
    "de_result_table": "precomputed statistics; biological context only, never samples",
    "non_expression_table": "methylation/Hi-C or other non-expression data; not used",
    "chp": "Affymetrix CHP result; not parsed (series matrix carries the same summary)",
    "cel": "raw array; scan date is audited, summarisation needs the R/RMA adapter",
    "fastq": "raw reads, not an expression matrix; see the sequencing adapter",
    "fastq_manifest": "read manifest, not an expression matrix; see the sequencing adapter",
}


def discover(root: Path, hash_files: bool = True) -> pd.DataFrame:
    """One row per file: format, dataset guess, size and hash."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Data directory not found: {root}")
    rows = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        try:
            kind = detect_format(p)
            note = ROLE_HINT.get(kind, "")
        except UnsupportedFormatError as e:
            kind, note = "unsupported", str(e)
        rel = p.relative_to(root)
        m = _GSE.search(rel.as_posix())
        ds = m.group(1).upper() if m else (rel.parts[0] if len(rel.parts) > 1 else p.name.split(".")[0])
        rows.append({"dataset": ds, "file": rel.as_posix(), "format": kind, "bytes": p.stat().st_size,
                     "sha256": sha256_file(p) if hash_files else "", "note": note})
    df = pd.DataFrame(rows, columns=["dataset", "file", "format", "bytes", "sha256", "note"])
    if hash_files and len(df):
        dup = df.duplicated("sha256", keep=False)
        df.loc[dup, "note"] = df.loc[dup, "note"] + " [duplicate content]"
    return df


def write_stanza_templates(cfg: Config, found: pd.DataFrame) -> list[Path]:
    """Write configs/datasets.d/<NAME>.yaml for datasets that have no stanza yet."""
    out = []
    pref = {f: i for i, f in enumerate(["geo_series_matrix", "h5ad", "delimited_matrix", "xlsx", "xls", "hdf5", "geo_soft"])}
    for name, g in found.groupby("dataset"):
        if name in cfg.datasets or (g["format"] == "unsupported").all():
            continue
        g2 = g.assign(r=g["format"].map(pref)).dropna(subset=["r"]).sort_values("r")
        stanza = {"datasets": {name: {
            "role": "unassigned", "organism": "unknown", "tissue": "unknown", "platform": "unknown",
            "adapter": "auto", "expression_file": g2["file"].iloc[0] if len(g2) else None,
            "metadata_file": None, "orientation": None, "id_type": None, "drop_columns": [],
            "label": {"field": "karyotype", "map": {}},
        }}}
        path = cfg.config_dir / "datasets.d" / f"{name}.yaml"
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            path.write_text("# Template written by 'inspect'. Set role and label rules before 'prepare'.\n"
                            "# role: training | internal_validation | external_validation | context\n"
                            + yaml.safe_dump(stanza, sort_keys=False), encoding="utf-8")
            out.append(path)
            log.warning("New dataset %s: wrote template %s. Choose its role there.", name, path)
    return out
