"""FS-3: dosage-weighted Elastic Net logistic regression, paper Equation (4).

    L(beta) = -loglik(beta) + lambda * [ alpha * sum_j w_j |beta_j| + (1 - alpha)/2 * sum_j beta_j^2 ]

The log-likelihood is the sum over samples, the intercept is not penalised, and w_j multiplies only the L1 term.
Solver: accelerated proximal gradient (FISTA with adaptive restart) on an active set. The full Karush-Kuhn-Tucker
conditions over all features decide convergence, so the active set cannot change the solution.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit


class ConvergenceError(RuntimeError):
    """The solver did not reach the requested KKT tolerance."""


@dataclass
class ENResult:
    beta: np.ndarray
    intercept: float
    lam: float
    alpha: float
    objective: float
    kkt: float
    n_iter: int
    converged: bool

    @property
    def selected(self) -> np.ndarray:
        return np.flatnonzero(self.beta)

    def decision(self, X: np.ndarray) -> np.ndarray:
        s = self.selected
        return X[:, s] @ self.beta[s] + self.intercept


def _validate(X, y, w, lam, alpha):
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("X must be 2-D with one row per label.")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("X and y must be finite; impute inside the training fold first.")
    if set(np.unique(y)) != {0.0, 1.0}:
        raise ValueError("y must contain both classes coded 0 and 1.")
    w = np.ones(X.shape[1]) if w is None else np.asarray(w, float)
    if w.shape != (X.shape[1],) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("w must hold one finite non-negative penalty weight per feature.")
    if lam < 0 or not 0 <= alpha <= 1:
        raise ValueError("lambda must be >= 0 and alpha in [0, 1].")
    return X, y, w


def objective(X, y, beta, intercept, lam, alpha, w=None) -> float:
    """Value of Equation (4)."""
    X, y, w = _validate(X, y, w, lam, alpha)
    eta = X @ beta + intercept
    nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
    return nll + lam * (alpha * float(w @ np.abs(beta)) + 0.5 * (1 - alpha) * float(beta @ beta))


def lambda_max(X, y, alpha, w=None) -> float:
    """Smallest lambda with an all-zero solution (alpha > 0)."""
    X, y, w = _validate(X, y, w, 0.0, alpha)
    if alpha <= 0:
        raise ValueError("lambda_max is only defined for alpha > 0.")
    g = np.abs(X.T @ (y - y.mean()))
    if (w[g > 0] == 0).any():
        raise ValueError("lambda_max is infinite when a feature has w_j = 0.")
    r = np.divide(g, w, out=np.zeros_like(g), where=w > 0)
    return float(r.max() / alpha)


def kkt_violation(X, y, beta, intercept, lam, alpha, w) -> np.ndarray:
    """Distance of each coordinate from stationarity; the last entry is the intercept."""
    r = expit(X @ beta + intercept) - y
    g = X.T @ r + lam * (1 - alpha) * beta
    t = lam * alpha * w
    v = np.where(beta != 0, np.abs(g + t * np.sign(beta)), np.maximum(np.abs(g) - t, 0.0))
    return np.append(v, abs(r.sum()))


def _fista(Xa, y, b, b0, lam, alpha, wa, tol, max_iter):
    """Minimise (4) restricted to the active columns."""
    n, p = Xa.shape
    A = np.hstack([Xa, np.ones((n, 1))])
    L = 0.25 * np.linalg.norm(A, 2) ** 2 + lam * (1 - alpha)
    step = 1.0 / max(L, 1e-12)
    thr = np.append(lam * alpha * wa, 0.0) * step
    rid = np.append(np.full(p, lam * (1 - alpha)), 0.0)
    x = np.append(b, b0)
    z, t = x.copy(), 1.0
    it = 0
    for it in range(1, max_iter + 1):
        g = A.T @ (expit(A @ z) - y) + rid * z
        u = z - step * g
        new = np.sign(u) * np.maximum(np.abs(u) - thr, 0.0)
        d = new - x
        if (z - new) @ d > 0:          # gradient restart
            t, z = 1.0, new.copy()
        else:
            t1 = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
            z = new + ((t - 1) / t1) * d
            t = t1
        x = new
        if it % 25 == 0 or it == max_iter:
            if kkt_violation(Xa, y, x[:-1], x[-1], lam, alpha, wa).max() <= tol:
                break
    return x[:-1], float(x[-1]), it


def _newton_polish(X, y, beta, b0, lam, alpha, w, max_steps=50):
    """Damped Newton on the support of `beta` with its signs held fixed (the objective is smooth there).

    Returns None if a sign would change or the system is singular; the caller accepts the result only after
    the full KKT check over every feature.
    """
    S = np.flatnonzero(beta)
    if len(S) == 0 or len(S) + 1 >= len(y) + 5:
        return None
    A = np.hstack([X[:, S], np.ones((len(y), 1))])
    sgn = np.append(np.sign(beta[S]), 0.0)
    l1 = np.append(lam * alpha * w[S], 0.0)
    ridge = np.append(np.full(len(S), lam * (1 - alpha)), 0.0)
    x = np.append(beta[S], b0)

    def f(x):
        eta = A @ x
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta) + l1 @ (sgn * x) + 0.5 * ridge @ (x * x))

    fx = f(x)
    for _ in range(max_steps):
        p = expit(A @ x)
        g = A.T @ (p - y) + l1 * sgn + ridge * x
        if np.abs(g).max() < 1e-12:
            break
        H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(ridge + 1e-10)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
        t = 1.0
        while t > 1e-10:
            xn = x - t * step
            if np.all(np.sign(xn[:-1]) == sgn[:-1]) and f(xn) <= fx - 1e-4 * t * (g @ step):
                break
            t *= 0.5
        else:
            return None
        x, fx = xn, f(xn)
    out = np.zeros_like(beta)
    out[S] = x[:-1]
    return out, float(x[-1])


def fit(X, y, lam, alpha, w=None, beta0=None, intercept0=None, tol=1e-6, max_iter=20000,
        raise_on_failure=False) -> ENResult:
    """Minimise Equation (4) at one (lambda, alpha). `tol` is relative to max(1, lambda)."""
    X, y, w = _validate(X, y, w, lam, alpha)
    p = X.shape[1]
    beta = np.zeros(p) if beta0 is None else np.array(beta0, float)
    b0 = float(np.log(y.mean() / (1 - y.mean()))) if intercept0 is None else float(intercept0)
    atol = tol * max(1.0, lam)
    active = beta != 0
    total, converged, worst = 0, False, np.inf
    for _ in range(50):
        g = np.abs(X.T @ (expit(X @ beta + b0) - y) + lam * (1 - alpha) * beta)
        if not active.any() or total > 0:
            active |= g > lam * alpha * w + atol * 0.5
        else:
            active |= g > 0.9 * lam * alpha * w
        idx = np.flatnonzero(active)
        ba, b0, it = _fista(X[:, idx], y, beta[idx], b0, lam, alpha, w[idx], atol * 0.5, max_iter)
        total += it
        beta = np.zeros(p)
        beta[idx] = ba
        v = kkt_violation(X, y, beta, b0, lam, alpha, w)
        worst = float(v.max())
        if worst <= atol:
            converged = True
            break
        new = (v[:-1] > atol) & ~active
        if new.any():
            active |= new
            continue
        # The active set is right but the iterate is not yet optimal: polish on the fixed-sign support,
        # otherwise keep running FISTA from the current point within the overall budget.
        pol = _newton_polish(X, y, beta, b0, lam, alpha, w)
        if pol is not None:
            pv = kkt_violation(X, y, pol[0], pol[1], lam, alpha, w)
            if pv.max() <= atol:
                beta, b0, worst, converged = pol[0], pol[1], float(pv.max()), True
                break
        if total >= 10 * max_iter:
            break
    if not converged and raise_on_failure:
        raise ConvergenceError(f"KKT violation {worst:.2e} > {atol:.2e} after {total} iterations.")
    return ENResult(beta, b0, float(lam), float(alpha), objective(X, y, beta, b0, lam, alpha, w), worst, total, converged)


def fit_path(X, y, ratios, alpha, w=None, tol=1e-6, max_iter=20000) -> list[ENResult]:
    """Warm-started solutions at lambda = ratio * lambda_max, returned in the order of `ratios`."""
    lm = lambda_max(X, y, alpha, w)
    out: dict[float, ENResult] = {}
    beta = b0 = None
    for r in sorted(ratios, reverse=True):
        res = fit(X, y, r * lm, alpha, w, beta, b0, tol, max_iter)
        out[r] = res
        beta, b0 = res.beta, res.intercept
    return [out[r] for r in ratios]
