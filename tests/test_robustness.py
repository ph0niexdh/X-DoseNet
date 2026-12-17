"""Robustness helpers: fwelnet-style weights and within-sample rank fractions (synthetic inputs)."""
import numpy as np

from xdosenet.evaluation.robustness import FwelnetSpec, _rank_fraction


def test_fwelnet_weights_start_at_one_and_favour_upweighted_class():
    Z = np.array([[1, 0], [1, 0], [0, 1], [0, 0]], float)
    assert np.allclose(FwelnetSpec._weights(Z, np.zeros(2)), 1.0)
    w = FwelnetSpec._weights(Z, np.array([2.0, 0.0]))
    assert w[0] < 1 and w[2] > 1 and np.isclose(w[0], w[1])


def test_theta_step_lowers_penalty_on_selected_class():
    spec = FwelnetSpec("t", "t", {})
    Z = np.array([[1, 0], [1, 0], [0, 1], [0, 0]], float)
    P = np.array([1.0, 1.0, 0.0, 0.0])
    th = spec._theta_step(Z, np.zeros(2), P)
    assert np.sum(FwelnetSpec._weights(Z, th) * P) < np.sum(P)


def test_rank_fraction_averages_ties():
    r = _rank_fraction(np.array([[0.0, 0.0, 5.0, 1.0]]))
    assert np.allclose(r, [[0.375, 0.375, 1.0, 0.75]])
