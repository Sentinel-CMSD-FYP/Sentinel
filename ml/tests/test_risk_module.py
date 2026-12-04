"""The rule score and the risk module on synthetic input (CPU)."""

from types import SimpleNamespace

import numpy as np
import pytest

from sentinel_ml.features import FeatureConfig
from sentinel_ml.pipeline import run_clip
from sentinel_ml.pipeline.registry import CONFIGS, NEEDS, OFFLINE_ONLY, available
from sentinel_ml.risk.module import FIELDS, RiskModule
from sentinel_ml.risk.rule import RuleConfig, rule_score, smooth_density

CFG = FeatureConfig(rows=3, cols=4, window_ticks=2)
CAMERA = {"altitude_m": 50, "hfov_deg": 90, "altitude_source": "stated"}   # 400 px: 0.25 m/px
ON, OFF = np.ones((1, 3), bool), np.zeros((1, 3), bool)


def test_rule_is_density_over_critical_and_capped():
    d = np.array([[0.0, 2.5, 12.0]])
    risk, why = rule_score(d, ON, np.ones((1, 3)), ON, RuleConfig())
    assert risk.tolist() == [[0.0, 0.5, 1.0]]
    assert np.array_equal(why["density"], risk) and (why["convergence"] == 0).all()
    risk, _ = rule_score(d, OFF, d, ON, RuleConfig())
    assert (risk == 0).all()


def test_convergence_only_raises_a_score_and_needs_a_reference():
    cfg = RuleConfig(convergence_weight=1.0, convergence_ref=0.5)
    d = np.array([[0.0, 2.0, 2.0]])
    conv = np.array([[1.0, 0.25, -1.0]])
    risk, why = rule_score(d, ON, conv, ON, cfg)
    assert risk[0].tolist() == pytest.approx([0.0, 0.6, 0.4])
    assert why["convergence"][0].tolist() == pytest.approx([0.0, 0.2, 0.0])
    with pytest.raises(ValueError):
        RuleConfig(convergence_weight=0.5)


def test_config_file_holds_the_cited_value():
    rule = RuleConfig.from_yaml(CONFIGS / "risk_score.yaml")
    assert (rule.critical_density, rule.threshold, rule.convergence_weight) == (5.0, 1.0, 0.0)


class Fake:
    """A stand-in for a Tier 1 module that writes known samples."""

    def __init__(self, name, make, every=25, delay=0, **attrs):
        self.name, self.make, self.every, self.delay = name, make, every, delay
        self.samples = {}
        for k, v in attrs.items():
            setattr(self, k, v)

    def process(self, frame_id, frame):
        key = frame_id - self.delay
        if key >= 0 and key % self.every == 0:
            self.samples[str(key)] = self.make(key)

    def layer(self, clip_id):
        return {}


def parts(people_per_zone):
    grid = np.ones((6, 10))
    density = Fake("density", lambda k: {"valid": np.ones((3, 4), int).tolist(),
                                         "density": np.full((3, 4), people_per_zone).tolist()},
                   cfg=SimpleNamespace(max_age_frames=25))
    flow = Fake("flow", lambda k: {"valid": grid.astype(int).tolist(), "u": grid.tolist(),
                                   "v": grid.tolist(), "speed": grid.tolist(),
                                   "speed_var": (grid * 0).tolist()},
                delay=5, units="px_per_frame", cfg=SimpleNamespace(gap=5))
    points = Fake("points", lambda k: [], every=1, cfg=SimpleNamespace(max_age_frames=1))
    tracks = Fake("tracks", lambda k: [], every=1)
    return density, flow, points, tracks


def run(people, frames=130):
    density, flow, points, tracks = parts(people)
    risk = RiskModule(density, flow, points, tracks, CFG, RuleConfig(persist_ticks=2), 25.0, CAMERA)
    blank = np.zeros((300, 400, 3), np.uint8)
    run_clip(((i, blank) for i in range(frames)), [density, flow, points, tracks, risk], "c1")
    return risk.layer("c1")


def test_dense_scene_is_scored_after_the_window_then_flagged():
    # zone 25 m x 25 m = 625 m2; 5 people/m2 needs 3125 people per zone (A counts: total > 200)
    doc = run(3125.0)
    assert list(doc["frames"]) == ["5", "30", "55", "80", "105"]
    first_scored = [np.array(s["valid"]).all() for s in doc["frames"].values()]
    assert first_scored == [False, False, True, True, True]
    assert [int(np.sum(s["flag"])) for s in doc["frames"].values()] == [0, 0, 0, 12, 12]
    last = doc["frames"]["105"]
    assert np.allclose(last["risk"], 1.0) and np.allclose(last["why_density"], 1.0)
    assert doc["units"] == "risk_0_1" and doc["geometry"] == "stated"
    assert doc["fields"] == FIELDS and set(last) == {"valid", *FIELDS}


def test_smoothing_is_a_trailing_mean_of_valid_ticks():
    values = np.array([[[1.0, 9.0]], [[3.0, np.nan]], [[5.0, 2.0]]])  # 3 ticks, 1 x 2 zones
    valid = np.array([[[True, True]], [[True, False]], [[True, True]]])
    mean, ok = smooth_density(values, valid, 2)
    assert np.allclose(mean, [[4.0, 2.0]]) and ok.tolist() == [[True, True]]
    mean, _ = smooth_density(values, valid, 5)  # more than held: all ticks held
    assert np.allclose(mean, [[3.0, 5.5]])
    _, ok = smooth_density(values, ~valid, 2)
    assert ok.tolist() == [[False, False]]
    with pytest.raises(ValueError):
        RuleConfig(smooth_ticks=0)


def test_smoothed_rule_on_a_steady_scene_equals_the_plain_rule():
    density, flow, points, tracks = parts(100.0)
    risk = RiskModule(density, flow, points, tracks, CFG, RuleConfig(smooth_ticks=3), 25.0, CAMERA)
    blank = np.zeros((300, 400, 3), np.uint8)
    run_clip(((i, blank) for i in range(130)), [density, flow, points, tracks, risk], "c1")
    assert np.allclose(risk.layer("c1")["frames"]["105"]["risk"], 0.16 / 5)


def test_calm_scene_is_never_flagged_and_unscored_values_are_zero():
    doc = run(100.0)                                       # 0.16 people/m2
    assert all(np.sum(s["flag"]) == 0 for s in doc["frames"].values())
    assert np.allclose(doc["frames"]["105"]["risk"], 0.16 / 5)
    assert np.allclose(doc["frames"]["5"]["risk"], 0.0)    # unscored, and marked invalid
    assert np.sum(doc["frames"]["5"]["valid"]) == 0


def test_registered_and_runs_live_after_its_inputs():
    assert "risk" in available() and OFFLINE_ONLY == set()
    assert NEEDS["risk"] == ("density", "flow", "points", "tracks")  # offline: the whole chain
