"""Selection frequency and set-stability measures across resampled folds."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm


def selection_matrix(sets: list[list[str]], universe: list[str] | None = None) -> pd.DataFrame:
    u = sorted(set().union(*map(set, sets))) if universe is None else list(universe)
    return pd.DataFrame([[g in s for g in u] for s in map(set, sets)], columns=u, dtype=bool)


def mean_jaccard(sets: list[list[str]]) -> float:
    s = [set(x) for x in sets]
    v = [len(a & b) / len(a | b) if a | b else 1.0 for a, b in combinations(s, 2)]
    return float(np.mean(v)) if v else float("nan")


def nogueira(sets: list[list[str]], n_features: int, level: float = 0.95) -> dict[str, float]:
    """Nogueira, Sechidis & Brown (JMLR 2018) stability with its asymptotic interval.

    It corrects for set size and chance. Repeated folds share samples, so the interval is descriptive.
    """
    Z = selection_matrix(sets).to_numpy(float)
    M, d = len(sets), n_features
    if M < 2 or Z.shape[1] == 0:
        return {"stability": float("nan"), "low": float("nan"), "high": float("nan")}
    Zf = np.hstack([Z, np.zeros((M, max(0, d - Z.shape[1])))])
    pf, k = Zf.mean(0), Zf.sum(1)
    kb = k.mean()
    denom = (kb / d) * (1 - kb / d)
    if denom <= 0:
        return {"stability": float("nan"), "low": float("nan"), "high": float("nan")}
    phi = 1 - (M / (M - 1)) * np.mean(pf * (1 - pf)) / denom
    phi_i = np.array([(1 / denom) * (np.mean(Zf[i] * pf) - k[i] * kb / d**2
                                     + (phi / 2) * (2 * k[i] * kb / d**2 - k[i] / d - kb / d + 1)) for i in range(M)])
    var = 4 / M**2 * np.sum((phi_i - phi_i.mean()) ** 2)
    h = norm.ppf(0.5 + level / 2) * np.sqrt(var)
    return {"stability": float(phi), "low": float(phi - h), "high": float(phi + h)}


def selection_frequency(sets: list[list[str]]) -> pd.Series:
    s = pd.Series([g for x in sets for g in set(x)], dtype=object).value_counts() / max(len(sets), 1)
    return s.rename("selection_frequency")


def stability_summary(sets: list[list[str]], n_features: int) -> dict[str, float]:
    sizes = [len(s) for s in sets]
    f = selection_frequency(sets)
    return {"mean_size": float(np.mean(sizes)), "sd_size": float(np.std(sizes, ddof=1)) if len(sizes) > 1 else 0.0,
            "mean_jaccard": mean_jaccard(sets), **nogueira(sets, n_features),
            "genes_ever_selected": int(len(f)), "genes_in_all_folds": int((f >= 1).sum()),
            "genes_in_80pct_folds": int((f >= 0.8).sum())}
