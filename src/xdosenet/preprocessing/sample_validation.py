"""Label cross-checks, duplicate detection and manual-confirmation gating."""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

from ..ingestion.dataset_adapter import DataValidationError


def cross_check_labels(report: pd.DataFrame, meta: pd.DataFrame, rule: dict, soft: pd.DataFrame | None) -> pd.DataFrame:
    """Compare the label with independent metadata fields (SOFT record, title, description)."""
    checks = []
    col = "char_" + rule["field"]
    for gsm, r in report[report["status"] == "included"].iterrows():
        row = {"gsm": gsm, "group": r["group"], "karyotype": r["karyotype"]}
        if soft is not None and gsm in soft.index and col in soft:
            row["soft_record"] = "agree" if soft.loc[gsm, col].strip() == r["karyotype"] else "CONFLICT"
        kt = re.match(r"^(45X[mp]?|46XX)\b", str(r["title"]))
        row["title_check"] = "not informative" if not kt else ("agree" if kt.group() == r["karyotype"] else "CONFLICT")
        desc = str(meta.loc[gsm].get("description", "")).lower()
        if desc:
            says = "TS" if "turner" in desc else ("control" if "normal" in desc else "")
            row["description_check"] = "not informative" if not says else ("agree" if says == r["group"] else "CONFLICT")
        checks.append(row)
    return pd.DataFrame(checks)


def require_resolved(report: pd.DataFrame, checks: pd.DataFrame, dataset: str) -> None:
    """Stop when any label is unresolved or contradicted."""
    bad = report[report["status"] == "unresolved"]
    if len(bad):
        raise DataValidationError(
            f"{dataset}: {len(bad)} samples have unresolved labels, e.g. {bad[['gsm', 'karyotype']].head(3).values.tolist()}. "
            "Extend label.map/label.exclude in the dataset stanza or add rows to configs/label_overrides.csv "
            "(dataset,gsm,group,status,reason).")
    if len(checks) and checks.astype(str).eq("CONFLICT").any(axis=None):
        c = checks[checks.astype(str).eq("CONFLICT").any(axis=1)]
        if not report.loc[c["gsm"], "reason"].str.startswith("manual:").all():
            raise DataValidationError(f"{dataset}: metadata conflict for {c['gsm'].tolist()}; manual confirmation is required.")


def find_duplicates(X: pd.DataFrame, obs: pd.DataFrame, r_threshold: float = 0.9999) -> pd.DataFrame:
    """Repeated accessions, identical vectors, near-identical profiles and repeated individuals."""
    rows = []
    for i in X.index[X.index.duplicated()].unique():
        rows.append({"kind": "duplicate accession", "a": i, "b": i, "r": np.nan})
    seen: dict[str, str] = {}
    identical = set()
    for s, v in zip(X.index, X.to_numpy()):
        h = hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
        if h in seen:
            rows.append({"kind": "identical expression", "a": seen[h], "b": s, "r": 1.0})
            identical.add((seen[h], s))
        seen.setdefault(h, s)
    if len(X) > 1:
        C = np.corrcoef(np.nan_to_num(X.to_numpy()))
        for i, j in zip(*np.triu_indices(len(X), 1)):
            if C[i, j] > r_threshold and (X.index[i], X.index[j]) not in identical:
                rows.append({"kind": f"correlation > {r_threshold}", "a": X.index[i], "b": X.index[j], "r": C[i, j]})
    if "char_individual" in obs:
        for ind, g in obs.groupby("char_individual"):
            if ind and len(g) > 1:
                rows.append({"kind": "same individual", "a": g.index[0], "b": ";".join(g.index[1:]), "r": np.nan})
    return pd.DataFrame(rows, columns=["kind", "a", "b", "r"])
