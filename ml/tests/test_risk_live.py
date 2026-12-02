"""The risk module on density and flow only (live site engine), its live wait, the projection
option and the trained scorer slot. Synthetic input, CPU."""

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sentinel_ml.features import FeatureConfig
from sentinel_ml.pipeline import registry, run_clip
from sentinel_ml.risk import ModelScorer, RuleConfig, ScorerConfig, build_scorer, rule_score, scorer
from sentinel_ml.risk.module import RiskModule

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs" / "layers"))
from validate import validate_layer  # noqa: E402

CFG = FeatureConfig(rows=3, cols=4, window_ticks=2)
CAMERA = {"altitude_m": 50, "hfov_deg": 90, "altitude_source": "stated"}  # 25 m x 25 m zones
BLANK = np.zeros((300, 400, 3), np.uint8)
ON, OFF = np.ones((1, 3), bool), np.zeros((1, 3), bool)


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


def density_flow(people_per_zone):
    grid = np.ones((6, 10))
    density = Fake("density", lambda k: {"valid": np.ones((3, 4), int).tolist(),
                                         "density": np.full((3, 4), people_per_zone).tolist()},
                   cfg=SimpleNamespace(max_age_frames=25))
    flow = Fake("flow", lambda k: {"valid": grid.astype(int).tolist(), "u": grid.tolist(),
                                   "v": grid.tolist(), "speed": grid.tolist(),
                                   "speed_var": (grid * 0).tolist()},
                delay=5, units="px_per_frame", cfg=SimpleNamespace(gap=5))
    return density, flow


def run(people, rule=None, scorer=None, frames=130):
    density, flow = density_flow(people)
    risk = RiskModule(density, flow, cfg=CFG, rule=rule or RuleConfig(persist_ticks=2),
                      fps=25.0, camera=CAMERA, scorer=scorer)
    run_clip(((i, BLANK) for i in range(frames)), [density, flow, risk], "c1")
    return risk.layer("c1")


def test_density_and_flow_alone_count_with_a_even_in_a_sparse_scene():
    # 12 zones x 5 people = 60 in all, below the 200 of the dense rule: with B running these
    # counts would come from its points. Without B they come from A and are labelled so.
    doc = run(5.0)
    assert validate_layer(doc) == []  # the layer contract (docs/layers/validate.py)
    assert doc["count_rule"] == "a_only" and doc["stop_go"] is False
    last = doc["frames"]["105"]
    assert np.array(last["valid"]).all() and np.array(last["count_source"]).min() == 1
    assert np.allclose(last["risk"], 5.0 / 625.0 / 5.0)  # 5 people on 625 m2, critical 5
    assert np.array(last["stop_go_valid"]).sum() == 0 and np.array(last["history"]).min() == 2


def test_window_fills_then_a_critical_scene_is_flagged_after_persistence():
    doc = run(3125.0)  # 5 people per m2
    scored = [bool(np.array(s["valid"]).all()) for s in doc["frames"].values()]
    assert scored == [False, False, True, True, True]
    assert [int(np.sum(s["flag"])) for s in doc["frames"].values()] == [0, 0, 0, 12, 12]
    assert doc["scorer"] == "rule" and doc["horizon_s"] == 0.0


def wait_inputs(density, flow, delay_s):
    def later():
        time.sleep(delay_s)
        density.process(0, BLANK)
        flow.process(5, BLANK)

    t = threading.Thread(target=later)
    t.start()
    return t


def test_live_waits_for_a_slower_models_sample_and_scores_it():
    density, flow = density_flow(10.0)
    risk = RiskModule(density, flow, cfg=CFG, fps=25.0, camera=CAMERA, wait_s=3.0)
    risk.live = True
    t = wait_inputs(density, flow, 0.3)
    start = time.monotonic()
    risk.process(5, BLANK)
    t.join()
    assert 0.25 < time.monotonic() - start < 2.0
    assert np.array(risk.samples["5"]["count_source"]).min() == 1  # it saw A's sample


def test_offline_never_waits_and_a_late_model_leaves_zones_unscored_not_low():
    density, flow = density_flow(10.0)
    risk = RiskModule(density, flow, cfg=CFG, fps=25.0, camera=CAMERA, wait_s=3.0)
    start = time.monotonic()
    risk.process(5, BLANK)  # live is False: no waiting
    assert time.monotonic() - start < 0.5
    s = risk.samples["5"]
    assert np.array(s["count_source"]).max() == -1 and np.array(s["valid"]).sum() == 0

    risk2 = RiskModule(*density_flow(10.0), cfg=CFG, fps=25.0, camera=CAMERA, wait_s=0.2)
    risk2.live = True
    start = time.monotonic()
    risk2.process(5, BLANK)  # nothing ever arrives: gives up after wait_s, does not raise
    assert 0.15 < time.monotonic() - start < 1.5
    assert np.array(risk2.samples["5"]["valid"]).sum() == 0


def test_a_lost_tick_is_a_gap_so_the_window_starts_again():
    density, flow = density_flow(3125.0)
    risk = RiskModule(density, flow, cfg=CFG, rule=RuleConfig(persist_ticks=1), fps=25.0,
                      camera=CAMERA)
    for i in range(0, 140):  # density and flow every frame they exist, risk skips tick 55
        density.process(i, BLANK)
        flow.process(i, BLANK)
        if i != 55:
            risk.process(i, BLANK)
    valid = {k: bool(np.array(s["valid"]).all()) for k, s in risk.samples.items()}
    # the gap empties the window and the trend needs two ticks again, so tick 80 has no trend,
    # 105 has one tick of history and only 130 has the two the window asks for
    assert valid == {"5": False, "30": False, "80": False, "105": False, "130": True}
    assert risk.samples["105"]["history"][0][0] == 1


def test_projection_off_is_the_shipped_rule_and_on_scores_a_filling_zone_early():
    d = np.array([[3.0, 3.0, 3.0]])
    trend = np.array([[0.1, 0.0, -0.1]])
    base, _ = rule_score(d, ON, d * 0, OFF, RuleConfig())
    assert base[0].tolist() == pytest.approx([0.6, 0.6, 0.6])
    risk, _ = rule_score(d, ON, d * 0, OFF, RuleConfig(horizon_s=10.0), trend, ON)
    assert risk[0].tolist() == pytest.approx([0.8, 0.6, 0.4])
    risk, _ = rule_score(d, ON, d * 0, OFF, RuleConfig(horizon_s=10.0), trend, OFF)
    assert (risk == 0).all()  # no valid trend: unscored, not low
    with pytest.raises(ValueError, match="needs the density trend"):
        rule_score(d, ON, d, ON, RuleConfig(horizon_s=10.0))
    with pytest.raises(ValueError):
        RuleConfig(horizon_s=-1.0)


class FakeG:
    """predict = density / 10; the whole score is credited to the first column."""

    def predict(self, X):
        return X[:, 0] / 10.0

    def contributions(self, X):
        return np.stack([self.predict(X)] + [0 * X[:, 0]] * (X.shape[1] - 1), axis=1)


def test_a_trained_model_replaces_the_rule_and_explains_per_feature():
    doc = run(3125.0, RuleConfig(threshold=0.4, persist_ticks=2),
              ModelScorer(FakeG(), ["density", "density_trend"], "G"))
    last = doc["frames"]["105"]
    assert doc["scorer"] == "G"
    assert np.allclose(last["risk"], 0.5) and np.allclose(last["why_density"], 0.5)
    assert np.array(last["flag"]).all() and np.allclose(last["why_density_trend"], 0.0)


def test_model_scorer_leaves_zones_with_an_invalid_feature_unscored():
    values = {"density": np.full((2, 2), 5.0)}
    valid = {"density": np.array([[True, False], [True, True]])}
    risk, parts = ModelScorer(FakeG(), ["density"])(values, valid)
    assert np.isnan(risk[0, 1]) and risk[0, 0] == 0.5 and np.isnan(parts["density"][0, 1])
    risk, _ = ModelScorer(FakeG(), ["density", "speed_mean"])(values, valid)
    assert np.isnan(risk).all()  # a feature that was not computed at all: nothing is scored


def _g_files(tmp_path, order):
    (tmp_path / "g.json").write_text("{}")
    (tmp_path / "g_features.json").write_text(json.dumps(order))
    return str(tmp_path / "g.json"), str(tmp_path / "g_features.json")


def test_scorer_config_default_is_the_rule_and_checks_its_fields():
    assert ScorerConfig.from_yaml(registry.CONFIGS / "risk_scorer.yaml").kind == "rule"
    with pytest.raises(ValueError, match="not 'rule'"):
        ScorerConfig(kind="lgbm", weights="w", feature_order="f")
    with pytest.raises(ValueError, match="needs weights"):
        ScorerConfig(kind="xgb")


def test_a_model_trained_on_an_uncomputed_feature_fails_at_build(tmp_path, monkeypatch):
    monkeypatch.setitem(scorer.MODEL_KINDS, "xgb", lambda path: FakeG())
    w, f = _g_files(tmp_path, ["density", "no_such_feature"])
    with pytest.raises(ValueError, match="no_such_feature"):
        build_scorer(ScorerConfig(kind="xgb", weights=w, feature_order=f))
    with pytest.raises(FileNotFoundError):
        build_scorer(ScorerConfig(kind="xgb", weights=w + ".gone", feature_order=f))
    w, f = _g_files(tmp_path, ["density", "speed_mean"])
    built = build_scorer(ScorerConfig(kind="xgb", weights=w, feature_order=f))
    assert built.name == "G" and built.feature_order == ["density", "speed_mean"]
    assert build_scorer(ScorerConfig()) is None


class Dummy:
    def __init__(self, name):
        self.name, self.samples = name, {}
        self.cfg = SimpleNamespace(max_age_frames=1, every=1)

    def process(self, i, f): ...
    def layer(self, c): return {}


def test_registry_offline_builds_the_whole_chain_and_live_only_density_and_flow(monkeypatch):
    for n in ("density", "points"):
        monkeypatch.setitem(registry.BUILDERS, n, lambda device, n=n, **kw: Dummy(n))
    monkeypatch.setitem(registry.BUILDERS, "tracks",
                        lambda device, points, **kw: Dummy("tracks"))
    offline = registry.build_modules(["risk"], fps=25.0)
    assert [m.name for m in offline] == ["density", "flow", "points", "tracks", "risk"]
    assert offline[-1].points is not None and offline[-1].tracks is not None
    assert offline[-1].produced_by["model"].startswith("risk")
    assert offline[-1].default_visible is False

    live = registry.build_modules(["risk"], fps=25.0, live=True)
    assert [m.name for m in live] == ["density", "flow", "risk"]
    assert live[-1].points is None and live[-1].tracks is None

    both = registry.build_modules(["risk", "tracks"], fps=25.0, live=True)  # risk listed first
    assert [m.name for m in both][-1] == "risk" and {"points", "tracks"} <= {m.name for m in both}
    assert both[-1].points is not None and both[-1].tracks is not None


def test_risk_has_no_needs_so_the_live_scheduler_gives_it_its_own_thread():
    risk = RiskModule(*density_flow(1.0), cfg=CFG, fps=25.0)
    assert not hasattr(risk, "needs")
    assert registry.LIVE_NEEDS["risk"] == ("density", "flow")
    assert registry.OFFLINE_ONLY == set()
