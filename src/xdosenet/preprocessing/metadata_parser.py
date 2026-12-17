"""Field-based sample labelling from GEO metadata (never free keyword search)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..ingestion.dataset_adapter import DataValidationError

REPORT_COLUMNS = ["gsm", "title", "characteristics", "karyotype", "group", "tissue", "platform", "status", "reason"]


def _col(meta: pd.DataFrame, name: str) -> pd.Series:
    return meta[name].astype(str) if name in meta else pd.Series("", index=meta.index)


def assign_groups(meta: pd.DataFrame, rule: dict, dataset: str, overrides: Path | None = None) -> pd.DataFrame:
    """Build the sample report. Field values must match the rule's map exactly."""
    col = "char_" + rule["field"] if "char_" + rule["field"] in meta else rule["field"]
    if col not in meta:
        raise DataValidationError(f"{dataset}: label field '{rule['field']}' is absent. Available: {sorted(meta.columns)}")
    mapping = {str(k): v for k, v in (rule.get("map") or {}).items()}
    excl = {str(k): v for k, v in (rule.get("exclude") or {}).items()}
    out = pd.DataFrame(index=meta.index)
    out["gsm"] = meta.index
    out["title"], out["characteristics"] = _col(meta, "title"), _col(meta, "characteristics")
    out["karyotype"] = meta[col].str.strip()
    tissue = _col(meta, "char_tissue")
    for alt in ("tissue", "source_name_ch1"):
        tissue = tissue.where(tissue.str.len() > 0, _col(meta, alt))
    out["tissue"] = tissue
    if "char_cell_type" in meta:
        out["tissue"] = out["tissue"] + " / " + meta["char_cell_type"]
    out["platform"] = _col(meta, "platform_id")
    for gsm, k in out["karyotype"].items():
        req = rule.get("require") or {}
        if not all(str(v) in str(meta.loc[gsm].get(f, "")) for f, v in req.items()):
            g, s, r = "", "excluded", f"not an expression sample (requires {req})"
        elif k in mapping:
            g, s, r = mapping[k], "included", ""
        elif k in excl:
            g, s, r = "", "excluded", excl[k]
        else:
            g, s, r = "", "unresolved", f"karyotype value {k!r} has no rule"
        out.loc[gsm, ["group", "status", "reason"]] = [g, s, r]
    if overrides and Path(overrides).exists():
        ov = pd.read_csv(overrides, dtype=str, keep_default_na=False)
        for _, r in ov[ov["dataset"] == dataset].iterrows():
            if r["gsm"] in out.index:
                out.loc[r["gsm"], ["group", "status", "reason"]] = [r["group"], r["status"], f"manual: {r['reason']}"]
    return out[REPORT_COLUMNS]
