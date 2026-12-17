"""External samples never enter development; the one-time test is locked."""
import json

import numpy as np
import pandas as pd
import pytest

from conftest import real_data_available
from xdosenet.ingestion.dataset_adapter import DataValidationError


def test_non_training_roles_are_refused(cfg):
    from xdosenet.evaluation.data import require_training
    with pytest.raises(DataValidationError):
        require_training(cfg, "GSE126712")
    with pytest.raises(DataValidationError):
        require_training(cfg, "GSE264742")


def test_no_sample_overlap_between_cohorts(cfg):
    if not (real_data_available(cfg) and real_data_available(cfg, "GSE126712")):
        pytest.skip("real datasets not prepared")
    from xdosenet.ingestion.dataset_adapter import ExpressionDataset
    a = ExpressionDataset.load(cfg.path("processed"), "GSE46687")
    b = ExpressionDataset.load(cfg.path("processed"), "GSE126712")
    assert not set(a.X.index) & set(b.X.index)


def test_lock_blocks_a_second_external_run(cfg, tmp_path, monkeypatch):
    from xdosenet.evaluation import external_validation as ev
    monkeypatch.setitem(cfg.raw["paths"], "results", str(tmp_path))
    lock = cfg.out("models", "GSE46687", "E8_LOCK_GSE126712.json")
    lock.write_text(json.dumps({"runs": [{"utc": "2026-01-01T00:00:00+00:00"}]}))
    with pytest.raises(DataValidationError, match="already used"):
        ev.validate(cfg, "GSE126712", "GSE46687")


def test_rank_scaling_is_per_sample():
    from xdosenet.preprocessing.transformation import rank_normal
    rng = np.random.default_rng(0)
    X = rng.lognormal(size=(5, 50))
    one = rank_normal(X[:1])
    np.testing.assert_allclose(one, rank_normal(X)[:1])
    np.testing.assert_allclose(rank_normal(X * 1000 + 3), rank_normal(X))
