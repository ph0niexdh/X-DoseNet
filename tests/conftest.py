"""Shared fixtures. All data created here are SYNTHETIC and used only to test software behaviour."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture
def synthetic():
    """SYNTHETIC two-class data: 30 samples x 200 features, signal in the first 5 columns."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(30, 200))
    y = np.r_[np.ones(20), np.zeros(10)].astype(int)
    X[y == 1, :5] += 1.5
    return X, y


@pytest.fixture
def cfg():
    from xdosenet.config import load_config
    return load_config()


def real_data_available(cfg, name="GSE46687"):
    return (cfg.path("processed") / name / "expression.npz").exists()
