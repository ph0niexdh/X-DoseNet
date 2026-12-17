"""Pre-ranked gene set enrichment analysis (Subramanian et al. 2005, weight p = 1), gene-permutation null."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..differential_expression.multiple_testing import benjamini_hochberg


def _es(pos: np.ndarray, w: np.ndarray, N: int) -> np.ndarray:
    """Enrichment score for sorted hit positions (rows = gene sets or permutations)."""
    k = pos.shape[1]
    ph = np.cumsum(w, axis=1) / w.sum(axis=1, keepdims=True)
    miss_before = (pos - np.arange(k)) / (N - k)
    top = ph - miss_before
    bottom = (ph - w / w.sum(axis=1, keepdims=True)) - miss_before
    hi, lo = top.max(axis=1), bottom.min(axis=1)
    return np.where(np.abs(hi) >= np.abs(lo), hi, lo)


def prerank_gsea(stat: pd.Series, sets: dict[str, set[str]], min_size: int, max_size: int, n_perm: int, seed: int) -> pd.DataFrame:
    s = stat.dropna().sort_values(ascending=False)
    genes, r = s.index.to_numpy(), np.abs(s.to_numpy())
    N = len(genes)
    where = {g: i for i, g in enumerate(genes)}
    rng = np.random.default_rng(seed)
    # One set of gene-label permutations; the first k positions of each give a uniform random k-subset.
    perms = np.argsort(rng.random((n_perm, N)), axis=1).astype(np.int32)
    null_cache: dict[int, np.ndarray] = {}
    rows = []
    for name, gs in sets.items():
        pos = np.sort([where[g] for g in gs if g in where])
        k = len(pos)
        if not min_size <= k <= max_size:
            continue
        es = float(_es(pos[None, :], r[pos][None, :], N)[0])
        if k not in null_cache:
            P = np.sort(perms[:, :k], axis=1)
            null_cache[k] = _es(P, r[P], N)
        nul = null_cache[k]
        same = nul[nul >= 0] if es >= 0 else nul[nul < 0]
        p = (1 + (np.abs(same) >= abs(es)).sum()) / (1 + len(same))
        nes = es / np.abs(same).mean() if len(same) else np.nan
        rows.append({"term": name, "set_size": k, "es": es, "nes": nes, "p_value": p,
                     "leading_genes": ";".join(genes[pos][:15]) if es >= 0 else ";".join(genes[pos][-15:])})
    df = pd.DataFrame(rows, columns=["term", "set_size", "es", "nes", "p_value", "leading_genes"])
    df["fdr"] = benjamini_hochberg(df["p_value"].to_numpy()) if len(df) else []
    return df.sort_values("p_value")
