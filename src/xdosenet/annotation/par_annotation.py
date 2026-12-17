"""Pseudoautosomal regions from GRCh38 coordinates (Genome Reference Consortium)."""
from __future__ import annotations

import pandas as pd

ASSEMBLY = "GRCh38"
PAR1_X = (10_001, 2_781_479)
PAR2_X = (155_701_383, 156_030_895)
SOURCE = "GRC GRCh38.p14 pseudoautosomal region definitions"


def annotate_par(genes: pd.DataFrame) -> pd.Series:
    """'PAR1', 'PAR2', 'PAR1_boundary' or '' per gene; needs X coordinates."""
    def one(r) -> str:
        if r["chromosome"] != "X" or pd.isna(r["start"]):
            return ""
        for name, (a, b) in (("PAR1", PAR1_X), ("PAR2", PAR2_X)):
            if r["start"] >= a and r["end"] <= b:
                return name
            if r["start"] <= b and r["end"] >= a:
                return f"{name}_boundary"
        return ""
    return genes.apply(one, axis=1)
