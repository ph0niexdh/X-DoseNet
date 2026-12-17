"""Benjamini-Hochberg adjustment."""
from __future__ import annotations

import numpy as np


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """BH adjusted p-values; NaN stays NaN and is not counted as a test."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    v = p[ok]
    if v.size:
        o = np.argsort(v)
        adj = v[o] * v.size / np.arange(1, v.size + 1)
        adj = np.minimum(np.minimum.accumulate(adj[::-1])[::-1], 1.0)
        back = np.empty_like(adj)
        back[o] = adj
        out[ok] = back
    return out
