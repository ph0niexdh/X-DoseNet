"""Small helpers for reading result tables into the reports."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def read(path: Path, **kw) -> pd.DataFrame | None:
    return pd.read_csv(path, **kw) if path.exists() else None


def md_table(df: pd.DataFrame, digits: int = 3, index: bool = True) -> str:
    """GitHub markdown table without extra dependencies."""
    d = df.copy()
    if index:
        d = d.reset_index()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(lines)
