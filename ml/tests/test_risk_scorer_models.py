"""Model G and F plumbing (decision 0038): scaling, optional features, history, config checks."""

import json

import numpy as np
import pytest

from sentinel_ml.risk.module import RiskModule  # noqa: F401  (import check of the call path)
from sentinel_ml.risk.scorer import ForecastScorer, ModelScorer, ScorerConfig, build_scorer

SHAPE = (2, 3)


class Stub:
    def __init__(self):
        self.seen = None

    def predict(self, X):
        self.seen = X
        return np.full(len(X), 0.5)


def tick(density=1.0, flow_ok=True):
    ones = np.full(SHAPE, density)
    values = {"density": ones, "density_trend": ones * 0.1, "speed_mean": ones * 2}
    valid = {"density": np.ones(SHAPE, bool), "density_trend": np.ones(SHAPE, bool),
             "speed_mean": np.full(SHAPE, flow_ok)}
    return values, valid


def test_scaled_features_are_divided_and_flow_is_not():
    stub = Stub()
    s = ModelScorer(stub, ["density", "density_trend", "speed_mean"],
                    scaled=["density", "density_trend"], optional=["speed_mean"], critical=5.0)
    risk, _ = s(*tick(density=2.0))
    assert np.allclose(stub.seen[0], [0.4, 0.04, 4.0])
    assert np.allclose(risk, 0.5)


def test_an_optional_feature_missing_does_not_unscore_but_a_required_one_does():
    stub = Stub()
    s = ModelScorer(stub, ["density", "speed_mean"], optional=["speed_mean"])
    risk, _ = s(*tick(flow_ok=False))
    assert np.allclose(risk, 0.5) and np.isnan(stub.seen[:, 1]).all()
    strict = ModelScorer(Stub(), ["density", "speed_mean"])
    risk, _ = strict(*tick(flow_ok=False))
    assert np.isnan(risk).all()


def test_forecaster_builds_lags_neighbours_and_frame_mean():
    stub = Stub()
    f = ForecastScorer(stub, ["density", "density_trend"], scaled=["density", "density_trend"],
                       critical=2.0, lags=2)
    hist = np.stack([np.full(SHAPE, 4.0), np.full(SHAPE, 2.0)])  # oldest first
    hist[1, 0, 0] = 6.0
    risk, _ = f(*tick(), history=hist)
    row = stub.seen[0]
    # newest lag, older lag, trend / critical, then neighbour maximum and frame mean
    assert np.allclose(row, [3.0, 2.0, 0.05, 3.0, np.mean(hist[1]) / 2.0])
    assert np.allclose(risk, 0.5)


def test_forecaster_without_enough_history_is_unscored():
    f = ForecastScorer(Stub(), ["density"], lags=3)
    risk, _ = f(*tick(), history=np.ones((2, *SHAPE)))
    assert np.isnan(risk).all()


def test_config_rejects_bad_names_and_threshold(tmp_path):
    (tmp_path / "w.json").write_text("{}")
    (tmp_path / "o.json").write_text(json.dumps(["density"]))
    with pytest.raises(ValueError, match="not in the feature order"):
        cfg = ScorerConfig(kind="xgb", weights="w.json", feature_order="o.json",
                           optional=("speed_mean",))
        build_scorer(cfg, resolve=lambda p: tmp_path / p)
    with pytest.raises(ValueError, match="threshold"):
        ScorerConfig(kind="rule", threshold=1.5)
