"""Dataset compatibility report and permitted roles."""
from __future__ import annotations

import pandas as pd

from .dataset_adapter import ExpressionDataset


def compatibility_report(ds: ExpressionDataset, reference: ExpressionDataset | None, stanza: dict) -> dict:
    """What the dataset is, what it can be used for, and what is missing."""
    inc = ds.obs[ds.obs.get("status", "included") == "included"] if "status" in ds.obs else ds.obs
    genes = set(ds.var.get("gene", pd.Series(dtype=str))) - {""}
    rep = {
        "dataset": ds.name, "role": ds.role, "n_samples_total": len(ds.obs), "n_samples_included": len(inc),
        "n_features": ds.X.shape[1], "sample_groups": inc["group"].value_counts().to_dict() if "group" in inc else {},
        "tissue": stanza.get("tissue"), "organism": stanza.get("organism"), "platform": stanza.get("platform"),
        "data_scale": ds.scale, "gene_identifier_type": stanza.get("id_type"),
        "missing_values": int(ds.X.isna().sum().sum()), "distinct_genes": len(genes),
        "genes_with_multiple_features": int((ds.var.loc[ds.var["gene"] != "", "gene"].value_counts() > 1).sum()) if "gene" in ds.var else None,
    }
    issues, advice, allowed = [], [], []  # type: ignore[var-annotated]
    if str(rep["organism"]).lower() not in ("homo sapiens", "human"):
        issues.append("organism is not confirmed as Homo sapiens")
    if not {"TS", "control"} <= set(rep["sample_groups"]):
        issues.append("does not contain both TS and control samples")
    if reference is not None and reference.name != ds.name:
        ref = set(reference.var["gene"]) - {""}
        rep["shared_genes_with_training"] = len(ref & genes)
        rep["fraction_of_training_genes"] = round(len(ref & genes) / max(len(ref), 1), 3)
        if rep["fraction_of_training_genes"] < 0.5:
            issues.append("fewer than half of the training genes are measured")
            advice.append("map identifiers to HGNC symbols or check the id_type setting")
        if ds.scale != reference.scale:
            advice.append(f"value scales differ ({reference.scale} vs {ds.scale}); use within-sample ranks, never direct scaling")
        blood = ("blood", "lympho", "pbmc")
        if not any(b in str(rep["tissue"]).lower() for b in blood):
            issues.append("tissue is not blood; XCI escape is tissue specific")
    is_reference = reference is not None and reference.name == ds.name
    if reference is None and ds.role != "training":
        issues.append("no prepared training cohort to compare with; gene overlap and scale compatibility are unchecked")
        advice.append("prepare the training dataset first, then prepare this dataset again")
        allowed = ["context"]
    elif not issues:
        allowed = ["training"] if is_reference or ds.role == "training" else ["external_validation", "internal_validation", "context"]
        if reference is not None and reference.name != ds.name:
            advice.append("pooling into training needs an explicit batch design and is never automatic")
    elif not allowed:
        allowed = ["context"]
    rep.update(issues=issues, advice=advice, permitted_roles=allowed,
               role_is_permitted=ds.role in allowed or ds.role == "unassigned")
    return rep
