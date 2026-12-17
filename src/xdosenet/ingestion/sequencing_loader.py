"""Adapters for raw data that are not expression matrices (FASTQ, CEL)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

from ..config import PROJECT_ROOT
from .dataset_adapter import DataValidationError

FASTQ_HELP = (
    "FASTQ files hold reads, not expression. Quantify them first, for example:\n"
    "  salmon quant -i <GRCh38 index> -l A -1 R1.fastq.gz -2 R2.fastq.gz -o quant/<sample>\n"
    "  (or: rsem-calculate-expression --star --paired-end ...)\n"
    "then place the gene-level matrix in data/raw/<DATASET>/ and run 'inspect' again.")


def read_fastq_manifest(path: Path) -> pd.DataFrame:
    """Validate a manifest with columns sample, fastq_1[, fastq_2]; never treated as expression."""
    df = pd.read_csv(path, sep=None, engine="python", dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = {"sample", "fastq_1"} - set(df.columns)
    if missing:
        raise DataValidationError(f"{path.name}: manifest lacks columns {sorted(missing)}.")
    df["missing_files"] = [
        ";".join(f for f in (r.get("fastq_1"), r.get("fastq_2")) if isinstance(f, str) and not (path.parent / f).exists())
        for _, r in df.iterrows()]
    return df


def run_rma(rscript: Path, cel_dir: Path, out_csv: Path) -> Path:
    """Summarise CEL files with affy::justRMA through R (needs affy and the chip CDF package)."""
    script = PROJECT_ROOT / "scripts" / "run_rma.R"
    r = subprocess.run([str(rscript), "--vanilla", str(script), str(cel_dir), str(out_csv)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"RMA failed:\n{r.stderr[-2000:]}")
    return out_csv
