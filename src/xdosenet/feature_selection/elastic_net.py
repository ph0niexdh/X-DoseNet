"""Ordinary Elastic Net: Equation (4) with every w_j = 1."""
from __future__ import annotations

import numpy as np

from .dosage_weighted_elastic_net import ENResult, fit_path


def ordinary_path(X, y, ratios, alpha, tol=1e-6, max_iter=20000) -> list[ENResult]:
    return fit_path(X, y, ratios, alpha, np.ones(np.shape(X)[1]), tol, max_iter)
