"""Published XCI catalogues: Tukiainen 2017 (with Carrel & Willard, Cotton) and Tomofuji 2024 (blood)."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

from ..preprocessing.gene_mapping import HgncMapper

TUKIAINEN_DOI = "10.1038/nature24265"
TOMOFUJI_DOI = "10.1016/j.xgen.2024.100625"


def _sheet(zip_path: Path, member: str, header: int | list[int]) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith(member) and "__MACOSX" not in n)
        return pd.read_excel(io.BytesIO(z.read(name)), header=header)


def load_tukiainen(zip_path: Path, mapper: HgncMapper) -> pd.DataFrame:
    """Reported status (Suppl. Table 13) with the study-level calls of Suppl. Table 1 as fallback."""
    t13 = _sheet(zip_path, "Suppl.Table.13.xlsx", 0)
    t13 = t13[t13["Gene ID"].astype(str).str.startswith("ENSG")]
    t1 = _sheet(zip_path, "Suppl.Table.1.xlsx", 1)
    t1 = t1[t1["Gene ID"].astype(str).str.startswith("ENSG")]

    def key(name: str, ens: str) -> str:
        return mapper.ensembl.get(str(ens).split(".")[0]) or mapper.symbol(str(name))[0] or ""

    rows: dict[str, dict] = {}
    for _, r in t13.iterrows():
        s = key(r["Gene name"], r["Gene ID"])
        if s:
            rows[s] = {"xci_reported": str(r["Reported XCI status"]).strip().lower(), "tukiainen_region": r["Region"],
                       "gtex_sex_bias": r["Sex-bias in GTEx"], "xci_across_tissues": r["XCI across tissues"],
                       "xci_single_cell": r["XCI in single cells"], "xci_source": "Tukiainen 2017 Suppl. Table 13"}
    for _, r in t1.iterrows():
        s = key(r["Gene name"], r["Gene ID"])
        st = str(r["Combined XCI status"]).strip().lower()
        if s and st not in ("nan", "na", "unknown", "none") and rows.get(s, {}).get("xci_reported", "unknown") in ("unknown", "nan"):
            st = {"variable escape": "variable", "subject": "inactive"}.get(st, st)
            rows.setdefault(s, {}).update({"xci_reported": st, "xci_source": "Tukiainen 2017 Suppl. Table 1 (Carrel & Willard; Cotton)"})
    df = pd.DataFrame.from_dict(rows, orient="index")
    df["xci_reported"] = df["xci_reported"].replace({"nan": "unknown"})
    return df


def load_tomofuji_blood(zip_path: Path, mapper: HgncMapper) -> pd.DataFrame:
    """Inactive-X expression ratio in blood cells (Tables S4 AIDA, S5 Japanese). PBMC pseudo-bulk first."""
    parts = []
    for member, cohort in (("mmc5.xlsx", "AIDA"), ("mmc6.xlsx", "Japanese")):
        d = _sheet(zip_path, member, None).iloc[4:, [0, 1, 2, 3, 10]]
        d.columns = ["gene", "tomofuji_status", "cell_type", "xi_ratio", "n"]
        d = d.dropna(subset=["gene", "xi_ratio"])
        d["cohort"] = cohort
        parts.append(d)
    d = pd.concat(parts)
    d["xi_ratio"], d["n"] = pd.to_numeric(d["xi_ratio"], errors="coerce"), pd.to_numeric(d["n"], errors="coerce")
    d["symbol"] = [mapper.symbol(str(g))[0] or "" for g in d["gene"]]
    d = d[(d["symbol"] != "") & d["xi_ratio"].notna()]
    rows = {}
    for s, g in d.groupby("symbol"):
        pb = g[g["cell_type"] == "PBMC"]
        use = pb if len(pb) else g
        rows[s] = {"blood_xi_ratio": float((use["xi_ratio"] * use["n"]).sum() / use["n"].sum()),
                   "blood_n": int(use["n"].max()),
                   "blood_level": "PBMC" if len(pb) else "cell types: " + ",".join(sorted(g["cell_type"].unique())),
                   "blood_cohorts": ",".join(sorted(use["cohort"].unique()))}
    return pd.DataFrame.from_dict(rows, orient="index")
