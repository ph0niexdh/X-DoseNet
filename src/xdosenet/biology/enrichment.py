"""Over-representation analysis against the measurable-gene universe."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, hypergeom

from ..differential_expression.multiple_testing import benjamini_hochberg


def ora(genes: set[str], universe: set[str], sets: dict[str, set[str]], min_size: int, max_size: int) -> pd.DataFrame:
    """One-sided hypergeometric test per set; sets and query are restricted to the universe first."""
    q = genes & universe
    N, n = len(universe), len(q)
    rows = []
    for name, s in sets.items():
        s = s & universe
        if not min_size <= len(s) <= max_size:
            continue
        k = len(s & q)
        if k == 0:
            continue
        rows.append({"term": name, "set_size": len(s), "overlap": k, "query_size": n, "universe": N,
                     "fold_enrichment": (k / n) / (len(s) / N), "p_value": hypergeom.sf(k - 1, N, len(s), n),
                     "genes": ";".join(sorted(s & q))})
    df = pd.DataFrame(rows, columns=["term", "set_size", "overlap", "query_size", "universe", "fold_enrichment", "p_value", "genes"])
    df["fdr"] = benjamini_hochberg(df["p_value"].to_numpy()) if len(df) else []
    return df.sort_values("p_value")


def category_enrichment(genes: set[str], universe: set[str], category: pd.Series) -> pd.DataFrame:
    """Fisher's exact test of each XCI category among `genes` versus the universe."""
    cat = category.reindex(sorted(universe)).fillna("unannotated")
    q = cat.index.isin(list(genes))
    rows = []
    for c in sorted(cat.unique()):
        inc = (cat == c).to_numpy()
        a, b = int((q & inc).sum()), int((q & ~inc).sum())
        c2, d2 = int((~q & inc).sum()), int((~q & ~inc).sum())
        odds, p = fisher_exact([[a, b], [c2, d2]], alternative="two-sided")
        rows.append({"category": c, "in_signature": a, "signature_size": a + b, "in_universe": a + c2, "universe": len(cat),
                     "odds_ratio": odds, "p_value": p})
    df = pd.DataFrame(rows)
    df["fdr"] = benjamini_hochberg(df["p_value"].to_numpy())
    return df
