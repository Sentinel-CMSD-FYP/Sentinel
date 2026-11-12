"""Window, dwell rule, features and the risk module on synthetic layers (no models needed)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from sentinel_ml.features import FEATURES, WindowBuffer, compute
from sentinel_ml.features.window import resample_nearest
from sentinel_ml.pipeline import run_clip
from sentinel_ml.risk import RiskConfig, RiskModule, RuleConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs" / "layers"))
from validate import validate_layer  # noqa: E402

R, C = 9, 16


def dsample(value, valid=1):
    d = np.full((R, C), float(value)) if np.isscalar(value) else np.asarray(value, float)
    return {"valid": np.full((R, C), valid).tolist() if np.isscalar(valid) else valid,
            "density": d.tolist()}


class Src:
    """A stand-in module holding samples keyed by frame id."""

    def __init__(self, name, samples):
        self.name, self.samples = name, samples


def test_resample_nearest_shapes():
    a = np.arange(60, dtype=float).reshape(6, 10)
    assert resample_nearest(a, 9, 16).shape == (9, 16)
    assert resample_nearest(a, 6, 10).tolist() == a.tolist()


def test_zone_not_ready_until_window_is_full():
    buf = WindowBuffer(R, C, 4, ("density",))
    for t in range(3):
        buf.push(t, {"density": dsample(1)})
        assert not buf.ready().any()
        assert buf.history()[0, 0] == t + 1
    buf.push(3, {"density": dsample(1)})
    assert buf.ready().all()


def test_a_gap_restarts_the_dwell_for_that_zone_only():
    buf = WindowBuffer(R, C, 3, ("density",))
    bad = np.ones((R, C), int)
    bad[2, 3] = 0
    for t in range(3):
        buf.push(t, {"density": dsample(1)})
    assert buf.ready().all()
    buf.push(3, {"density": dsample(1, bad.tolist())})
    assert not buf.ready()[2, 3] and buf.ready().sum() == R * C - 1
    buf.push(4, {"density": dsample(1)})
    buf.push(5, {"density": dsample(1)})
    assert not buf.ready()[2, 3]          # only 2 valid ticks since the gap
    buf.push(6, {"density": dsample(1)})
    assert buf.ready().all()


def test_missing_layer_sample_is_a_gap():
    buf = WindowBuffer(R, C, 2, ("density", "flow"))
    for t in range(3):
        buf.push(t, {"density": dsample(1)})   # flow never arrives
    assert not buf.ready().any()


def test_ticks_must_increase():
    buf = WindowBuffer(R, C, 2, ("density",))
    buf.push(5, {"density": dsample(1)})
    with pytest.raises(ValueError):
        buf.push(5, {"density": dsample(1)})


def test_density_trend_is_the_known_slope():
    buf = WindowBuffer(R, C, 5, ("density",), dt=1.0)
    for t in range(5):
        buf.push(t, {"density": dsample(10 + 2 * t)})
    f = compute(["density_mean", "density_trend", "density_gradient"], buf.view())
    assert np.allclose(f["density_trend"], 2.0)
    assert np.allclose(f["density_mean"], 14.0)
    assert np.allclose(f["density_gradient"], 0.0)     # uniform field has no gradient


def test_density_gradient_sees_a_front():
    d = np.zeros((R, C))
    d[:, 8:] = 10.0
    buf = WindowBuffer(R, C, 2, ("density",))
    for t in range(2):
        buf.push(t, {"density": dsample(d)})
    g = compute(["density_gradient"], buf.view())["density_gradient"]
    assert g[4, 7] > 1 and g[4, 8] > 1 and g[4, 2] == 0


def test_feature_shape_is_checked():
    from sentinel_ml.features.api import Feature
    bad = Feature("bad", ("density",), lambda w: np.zeros((2, 2)))
    buf = WindowBuffer(R, C, 2, ("density",))
    for t in range(2):
        buf.push(t, {"density": dsample(1)})
    with pytest.raises(ValueError):
        bad(buf.view())


def build_module(density_by_tick, window=4, **rule):
    samples = {str(t * 25): s for t, s in enumerate(density_by_tick) if s is not None}
    cfg = RiskConfig(window=window, lag=0, features=("density_mean", "density_trend",
                                                      "density_gradient"),
                     rule=RuleConfig(**rule))
    return RiskModule({"density": Src("density", samples)}, cfg, fps=25.0), cfg


def run(module, n_ticks):
    frames = ((i, np.zeros((1080, 1920, 3), np.uint8)) for i in range(n_ticks * 25))
    return run_clip(frames, [module], "synth")["risk"]


def test_no_score_before_window_full_and_layer_validates():
    m, cfg = build_module([dsample(20)] * 6, window=4)
    layer = run(m, 6)
    assert validate_layer(layer) == []
    assert layer["feature_names"] == ["density_mean", "density_trend", "density_gradient"]
    for t in (0, 25, 50):                       # ticks 0..2: fewer than 4 valid ticks
        s = layer["frames"][str(t)]
        assert sum(map(sum, s["valid"])) == 0 and sum(map(sum, s["risk"])) == 0
    assert all(all(row) for row in layer["frames"]["75"]["valid"])


def test_risk_rises_before_density_is_critical_and_flag_explains():
    # area 100 m2, critical 4/m2 -> 400 people per zone; density climbs 40 -> 280 (< 400)
    ramp = [dsample(40 * (t + 1)) for t in range(7)]
    m, cfg = build_module(ramp, window=4, critical_per_m2=4.0, area_assumed_m2=100.0,
                          horizon_s=10.0, flag_at=0.7)
    layer = run(m, 7)
    last = layer["frames"]["150"]
    peak_density = 280
    assert peak_density < 4.0 * 100.0
    assert last["flag"][0][0] == 1                     # flagged although below critical
    names = layer["feature_names"]
    assert names[last["top1"][0][0]] == "density_trend"  # the filling zone is why
    assert last["risk"][0][0] >= 0.7


def test_flat_calm_zone_is_not_flagged():
    m, _ = build_module([dsample(5)] * 6, window=4)
    layer = run(m, 6)
    s = layer["frames"]["125"]
    assert sum(map(sum, s["flag"])) == 0
    assert all(v == -1 for row in s["top1"] for v in row)


def test_missing_tick_resets_dwell():
    seq = [dsample(5)] * 5 + [None] + [dsample(5)] * 3
    m, _ = build_module(seq, window=4)
    layer = run(m, len(seq))
    after_gap = layer["frames"][str(6 * 25)]            # first tick after the gap
    assert sum(map(sum, after_gap["valid"])) == 0
    assert sum(map(sum, layer["frames"][str(5 * 25)]["valid"])) == 0
    assert sum(map(sum, layer["frames"][str(4 * 25)]["valid"])) == R * C


def test_unregistered_feature_is_skipped_but_none_left_raises():
    cfg = RiskConfig(features=("density_mean", "no_such_feature"), lag=0)
    m = RiskModule({"density": Src("density", {})}, cfg)
    assert m.feature_names == ["density_mean"]
    with pytest.raises(ValueError):
        RiskModule({"density": Src("density", {})}, RiskConfig(features=("nope",), lag=0))


def test_features_registered_by_ahmar():
    assert {"density_mean", "density_trend", "density_gradient"} <= set(FEATURES)


def test_registry_builds_risk_with_its_sources(monkeypatch):
    from sentinel_ml.pipeline import registry

    class Dummy:
        name = "density"
        samples: dict = {}

        def process(self, i, f): ...
        def layer(self, c): return {}

    monkeypatch.setitem(registry.BUILDERS, "density", lambda device, **kw: Dummy())
    mods = registry.build_modules(["risk"], fps=25.0)
    assert [m.name for m in mods] == ["density", "risk"]
    assert mods[1].produced_by["model"].startswith("risk")
    assert mods[1].default_visible is False
    assert "risk" in registry.available()


class FakeG:
    """predict = mean density / 100; contributions split 70/30 between the first two columns."""

    def predict(self, X):
        return X[:, 0] / 100.0

    def contributions(self, X):
        p = self.predict(X)
        return np.stack([0.7 * p, 0.3 * p, 0 * p], axis=1)


def test_model_scorer_replaces_the_rule_and_explains():
    from sentinel_ml.risk import ModelScorer

    scorer = ModelScorer(FakeG(), ["density_mean", "density_trend", "density_gradient"], "G")
    m, _ = build_module([dsample(90)] * 6, window=4, flag_at=0.7)
    m.scorer, m.scorer_name = scorer, "G"
    layer = run(m, 6)
    s = layer["frames"]["125"]
    assert layer["scorer"] == "G" and s["flag"][0][0] == 1 and abs(s["risk"][0][0] - 0.9) < 1e-3
    assert layer["feature_names"][s["top1"][0][0]] == "density_mean"


def test_model_scorer_refuses_a_wrong_feature_order():
    from sentinel_ml.risk import ModelScorer

    scorer = ModelScorer(FakeG(), ["density_mean", "convergence"], "G")
    with pytest.raises(ValueError, match="convergence"):
        scorer({"density_mean": np.zeros((R, C))}, None)


def test_model_scorer_leaves_nan_features_unscored():
    from sentinel_ml.risk import ModelScorer

    f = {"density_mean": np.full((R, C), 50.0)}
    f["density_mean"][0, 0] = np.nan
    risk, parts = ModelScorer(FakeG(), ["density_mean"])(f, None)
    assert np.isnan(risk[0, 0]) and risk[1, 1] == 0.5 and np.isnan(parts["density_mean"][0, 0])


def test_scorer_config_default_is_the_rule_and_checks_its_fields():
    from sentinel_ml.risk import ScorerConfig

    assert RiskConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs" / "risk.yaml"
                                ).scorer.kind == "rule"
    with pytest.raises(ValueError, match="not 'rule'"):
        ScorerConfig(kind="lgbm", weights="w", feature_order="f")
    with pytest.raises(ValueError, match="needs weights"):
        ScorerConfig(kind="xgb")


def _g_files(tmp_path, order):
    (tmp_path / "g.json").write_text("{}")
    (tmp_path / "g_features.json").write_text(__import__("json").dumps(order))
    return str(tmp_path / "g.json"), str(tmp_path / "g_features.json")


def test_registry_builds_risk_with_the_configured_model(tmp_path, monkeypatch):
    from sentinel_ml.pipeline import registry
    from sentinel_ml.risk import ScorerConfig, scorer

    monkeypatch.setitem(scorer.MODEL_KINDS, "xgb", lambda path: FakeG())
    w, f = _g_files(tmp_path, ["density_mean", "density_trend", "density_gradient"])
    m = registry.build_module("risk", sources={"density": Src("density", {})}, fps=25.0,
                              camera=None,
                              scorer=ScorerConfig(kind="xgb", weights=w, feature_order=f))
    assert m.scorer_name == "G" and m.produced_by["model"] == "risk (G)"
    assert m.produced_by["weights"] == "g.json" and len(m.produced_by["weights_md5"]) == 12


def test_model_trained_on_an_uncomputed_feature_fails_at_build(tmp_path, monkeypatch):
    from sentinel_ml.risk import ScorerConfig, build_scorer, scorer

    monkeypatch.setitem(scorer.MODEL_KINDS, "xgb", lambda path: FakeG())
    w, f = _g_files(tmp_path, ["density_mean", "convergence"])
    cfg = ScorerConfig(kind="xgb", weights=w, feature_order=f)
    with pytest.raises(ValueError, match="convergence"):
        build_scorer(cfg, ["density_mean", "density_trend"])
    with pytest.raises(FileNotFoundError):
        build_scorer(ScorerConfig(kind="xgb", weights=w + ".gone", feature_order=f), [])
    assert build_scorer(ScorerConfig(), ["density_mean"]) is None
