"""FS-1: conventional LASSO (Equation (4) with alpha = 1 and w_j = 1)."""
from __future__ import annotations

import numpy as np

from .dosage_weighted_elastic_net import ENResult, fit_path


def lasso_path(X, y, ratios, tol=1e-6, max_iter=20000) -> list[ENResult]:
    return fit_path(X, y, ratios, 1.0, np.ones(np.shape(X)[1]), tol, max_iter)
