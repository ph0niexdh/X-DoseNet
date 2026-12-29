"""Mathematical tests of Equation (4) (SYNTHETIC data)."""
import warnings

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from xdosenet.feature_selection import dosage_weighted_elastic_net as W


def test_all_weights_one_is_ordinary_elastic_net(synthetic):
    """w_j = 1 must reproduce scikit-learn's elastic-net logistic regression (C = 1/lambda, same objective)."""
    X, y = synthetic
    X = (X - X.mean(0)) / X.std(0)
    for alpha in (0.3, 0.7, 1.0):
        lam = 0.3 * W.lambda_max(X, y, alpha)
        ours = W.fit(X, y, lam, alpha, np.ones(X.shape[1]), tol=1e-9)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sk = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=alpha, C=1 / lam, tol=1e-12, max_iter=500000).fit(X, y)
        assert ours.converged
        np.testing.assert_allclose(ours.beta, sk.coef_[0], atol=2e-5)
        assert ours.objective <= W.objective(X, y, sk.coef_[0], sk.intercept_[0], lam, alpha) + 1e-8


def test_default_weights_equal_explicit_ones(synthetic):
    X, y = synthetic
    a = W.fit(X, y, 5.0, 0.5)
    b = W.fit(X, y, 5.0, 0.5, np.ones(X.shape[1]))
    np.testing.assert_array_equal(a.beta, b.beta)


def test_smaller_penalty_makes_feature_cheaper_to_keep():
    """Two identical columns: the one with the smaller w_j receives the coefficient (SYNTHETIC)."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=40)
    y = (x + rng.normal(scale=0.5, size=40) > 0).astype(int)
    X = np.column_stack([x, x, rng.normal(size=(40, 3))])
    res = W.fit(X, y, 3.0, 1.0, np.array([1.0, 0.5, 1, 1, 1]), tol=1e-9)
    assert res.beta[1] != 0 and res.beta[0] == 0


def test_penalty_monotone_in_weight():
    """All else equal, |beta_j| does not shrink when w_j decreases."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 6))
    y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(size=50) > 0).astype(int)
    prev = -1
    for wj in (2.0, 1.0, 0.5, 0.1):
        w = np.ones(6)
        w[0] = wj
        b = abs(W.fit(X, y, 4.0, 0.8, w, tol=1e-9).beta[0])
        assert b >= prev - 1e-8
        prev = b


def test_prior_needs_data_support():
    """A low-penalty feature that is pure noise is still not selected at moderate lambda."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(600, 10))
    y = (X[:, 0] + rng.normal(size=600) > 0).astype(int)
    w = np.ones(10)
    w[5] = 0.5
    r = W.fit(X, y, 0.5 * W.lambda_max(X, y, 1.0, w), 1.0, w)
    assert r.beta[5] == 0 and r.beta[0] != 0


def test_kkt_conditions_hold(synthetic):
    X, y = synthetic
    w = np.random.default_rng(0).uniform(0.2, 1, X.shape[1])
    for alpha in (0.2, 0.5, 0.9):
        r = W.fit(X, y, 0.2 * W.lambda_max(X, y, alpha, w), alpha, w, tol=1e-8)
        assert r.converged
        assert W.kkt_violation(X, y, r.beta, r.intercept, r.lam, alpha, w).max() <= 1e-8 * max(1, r.lam)


def test_lambda_max_gives_zero_solution(synthetic):
    X, y = synthetic
    w = np.linspace(0.3, 1, X.shape[1])
    lm = W.lambda_max(X, y, 0.5, w)
    assert np.all(W.fit(X, y, lm * 1.001, 0.5, w).beta == 0)
    assert np.any(W.fit(X, y, lm * 0.9, 0.5, w).beta != 0)


def test_path_matches_cold_starts(synthetic):
    X, y = synthetic
    path = W.fit_path(X, y, [0.5, 0.2], 0.5)
    for r in path:
        cold = W.fit(X, y, r.lam, 0.5, tol=1e-9)
        np.testing.assert_allclose(r.beta, cold.beta, atol=1e-4)


def test_input_validation():
    X = np.ones((4, 2))
    with pytest.raises(ValueError):
        W.fit(X, np.array([0, 0, 0, 0]), 1.0, 0.5)
    with pytest.raises(ValueError):
        W.fit(np.array([[np.nan, 1], [1, 2]]), np.array([0, 1]), 1.0, 0.5)
    with pytest.raises(ValueError):
        W.fit(np.eye(2), np.array([0, 1]), 1.0, 0.5, np.array([1.0]))


def test_penalty_weights_formula():
    from xdosenet.annotation.evidence_scoring import penalty_weights
    w = penalty_weights(np.array([0, 0.5, 1.0]), np.array([1, 1, 2]), 1.0, 0.1)
    np.testing.assert_allclose(w, [1.0, 1 / 1.5, 1 / 3])
    assert penalty_weights(np.array([1.0]), np.array([2.0]), 100.0, 0.1)[0] == 0.1
    np.testing.assert_array_equal(penalty_weights(np.array([1.0, 0.3]), np.array([1, 1]), 0.0, 0.1), [1, 1])


def _reference(X, y, lam, alpha, w):
    """Independent optimum of Equation (4): beta = u - v with u, v >= 0, solved by SciPy L-BFGS-B (smooth problem)."""
    from scipy.optimize import minimize
    from scipy.special import expit
    p = X.shape[1]

    def f(z):
        b, b0 = z[:p] - z[p:2 * p], z[-1]
        eta = X @ b + b0
        val = np.sum(np.logaddexp(0, eta) - y * eta) + lam * (alpha * w @ (z[:p] + z[p:2 * p]) + (1 - alpha) / 2 * b @ b)
        r = X.T @ (expit(eta) - y) + lam * (1 - alpha) * b
        return val, np.r_[r + lam * alpha * w, -r + lam * alpha * w, np.sum(expit(eta) - y)]

    s = minimize(f, np.zeros(2 * p + 1), jac=True, method="L-BFGS-B", bounds=[(0, None)] * (2 * p) + [(None, None)],
                 options={"maxiter": 50000, "maxfun": 200000, "ftol": 1e-16, "gtol": 1e-10, "maxcor": 50})
    return s.x[:p] - s.x[p:2 * p], float(s.x[-1])


def test_weighted_objective_matches_independent_solver(synthetic):
    """With unequal w_j on the L1 term only, the solver reaches the optimum found by a general-purpose solver."""
    X, y = synthetic
    X = (X - X.mean(0)) / X.std(0)
    w = np.random.default_rng(7).uniform(1 / 3, 1, X.shape[1])
    for alpha in (0.2, 0.5, 0.8):
        lam = 0.2 * W.lambda_max(X, y, alpha, w)
        ours = W.fit(X, y, lam, alpha, w, tol=1e-9)
        b, b0 = _reference(X, y, lam, alpha, w)
        assert ours.converged
        np.testing.assert_allclose(ours.beta, b, atol=1e-4)
        assert abs(ours.objective - W.objective(X, y, b, b0, lam, alpha, w)) < 1e-6
        # Scaling the ridge term as well (the glmnet convention) is a different problem with a different solution.
        s = np.sqrt(w)
        g = W.fit(X / s, y, lam, alpha, s, tol=1e-9).beta / s
        assert np.abs(g - ours.beta).max() > 1e-3
