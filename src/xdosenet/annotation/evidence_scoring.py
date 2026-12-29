"""S_g, B_g, the Eq. (4) penalty w_g and the Eq. (2) prioritisation score D_g."""
from __future__ import annotations

import numpy as np
import pandas as pd

XI_SPECIFIC = {"XIST"}  # paper, Introduction: transcripts made only from the inactive X

CATEGORIES = ("PAR", "escape", "variable", "subject", "unresolved_X", "autosomal", "other")


def classify(row: pd.Series, thr: float, min_n: int) -> tuple[str, str, str]:
    """Return (evidence key for S_g, category for reporting, confidence)."""
    sym, chrom, par = row.name, row["chromosome"], row["par"]
    if chrom != "X":
        return ("autosomal", "autosomal", "high") if str(chrom).isdigit() else ("other", "other", "high")
    ratio = row.get("blood_xi_ratio", np.nan)
    measured = pd.notna(ratio) and row.get("blood_n", 0) >= min_n
    supported = measured and ratio >= thr
    st = row.get("xci_reported")
    if sym in XI_SPECIFIC:
        return "xi_specific", "escape", "high"
    if par == "PAR1":
        return "par1", "PAR", "high"
    if par == "PAR2":
        return "par2", "PAR", "low" if st == "inactive" else "moderate"
    if st == "escape":
        if supported:
            return "escape_blood_supported", "escape", "high"
        return ("escape_blood_low", "escape", "low") if measured else ("escape", "escape", "moderate")
    if st == "variable":
        if supported:
            return "variable_blood_supported", "variable", "moderate"
        return ("variable_blood_low", "variable", "low") if measured else ("variable", "variable", "low")
    if st == "inactive":
        return ("subject_blood_conflict", "subject", "low") if supported else ("subject", "subject", "high" if measured else "moderate")
    return ("unresolved_blood_supported", "unresolved_X", "low") if supported else ("unresolved", "unresolved_X", "low")


def with_report_class(annot: pd.DataFrame) -> pd.DataFrame:
    """Annotation for reporting: XIST is its own class, because it is transcribed only from the inactive X, whereas
    escape genes are expressed from both. Penalties and gene filters use the evidence key and are not affected."""
    a = annot.copy()
    a.loc[a["evidence_key"] == "xi_specific", "category"] = "XIST"
    return a


def tissue_relevance(row: pd.Series, min_n: int) -> str:
    if row["chromosome"] != "X":
        return "not applicable"
    if pd.notna(row.get("blood_xi_ratio", np.nan)) and row.get("blood_n", 0) >= min_n:
        return "blood measured"
    if isinstance(row.get("xci_reported"), str) and row["xci_reported"] != "unknown":
        return "other tissues only (fibroblast, LCL, hybrids, GTEx)"
    return "no XCI evidence"


def score(table: pd.DataFrame, literature: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add evidence_key, category, confidence, S, n_sources, B and tissue relevance."""
    thr, mn = cfg["blood_xi_ratio_threshold"], cfg["blood_min_samples"]
    t = table.copy()
    res = [classify(r, thr, mn) for _, r in t.iterrows()]
    t["evidence_key"], t["category"], t["confidence"] = zip(*res)
    t["tissue_relevance"] = [tissue_relevance(r, mn) for _, r in t.iterrows()]
    t["S"] = t["evidence_key"].map(cfg["S"]).astype(float)
    n = literature.groupby("symbol")["source"].nunique() if len(literature) else pd.Series(dtype=int)
    t["n_sources"] = n.reindex(t.index).fillna(0).astype(int)
    t["B"] = 1 + cfg["B"]["per_source"] * t["n_sources"].clip(upper=cfg["B"]["max_sources"])
    return t


def penalty_weights(S: np.ndarray, B: np.ndarray, kappa: float, w_min: float) -> np.ndarray:
    """Eq. (4) w_g. More dosage evidence gives a smaller penalty; no evidence gives exactly 1."""
    if kappa < 0 or not 0 < w_min <= 1:
        raise ValueError("kappa must be >= 0 and 0 < w_min <= 1.")
    return np.maximum(w_min, 1.0 / (1.0 + kappa * np.asarray(S, float) * np.asarray(B, float)))


def prioritisation(A: pd.Series, annot: pd.DataFrame) -> pd.Series:
    """Eq. (2) D_g = A_g * S_g * B_g (descriptive; A_g must be given by the caller)."""
    a = annot.reindex(A.index)
    return (A.abs() * a["S"].fillna(0) * a["B"].fillna(1)).rename("D")
