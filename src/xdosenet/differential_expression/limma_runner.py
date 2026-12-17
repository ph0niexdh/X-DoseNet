"""limma moderated t-statistics through R."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, Config


class LimmaUnavailableError(RuntimeError):
    """R or limma is not installed."""


def find_rscript(cfg: Config) -> Path:
    if cfg.get("rscript"):
        return Path(cfg["rscript"])
    w = shutil.which("Rscript")
    if w:
        return Path(w)
    roots = [Path(os.environ.get(k, "")) for k in ("LOCALAPPDATA", "ProgramFiles")]
    hits = [p for r in roots if str(r) != "." for sub in ("Programs/R", "R") for p in (r / sub).glob("R-*/bin/Rscript.exe")]
    if not hits:
        raise LimmaUnavailableError("Rscript not found. Install R and run scripts/install_r_packages.R (see docs/WINDOWS_SETUP.md).")
    return sorted(hits)[-1]


def run_limma(cfg: Config, X: pd.DataFrame, y: np.ndarray, workdir: Path, trend: bool = True) -> pd.DataFrame:
    """Two-group limma on log2 values; returns logFC (TS minus control), t, p and FDR."""
    rscript = find_rscript(cfg)
    workdir.mkdir(parents=True, exist_ok=True)
    e, g, o = workdir / "limma_expr.csv", workdir / "limma_groups.csv", workdir / "limma_out.csv"
    X.T.to_csv(e)
    pd.DataFrame({"sample": X.index, "TS": y}).to_csv(g, index=False)
    r = subprocess.run([str(rscript), "--vanilla", str(PROJECT_ROOT / "scripts" / "run_limma.R"), str(e), str(g), str(o),
                        "TRUE" if trend else "FALSE"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise LimmaUnavailableError(f"limma failed: {r.stderr[-1500:]}")
    df = pd.read_csv(o, index_col=0)
    df.attrs["versions"] = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    for f in (e, g, o):
        f.unlink(missing_ok=True)
    df.index.name = "feature"
    return df
