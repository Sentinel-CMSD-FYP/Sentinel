"""Alert persistence and the feature engine on synthetic layers (CPU)."""

import numpy as np
import pytest

from sentinel_ml.features import FeatureConfig
from sentinel_ml.features.engine import FeatureEngine, Layers
from sentinel_ml.features.units import ground_for
from sentinel_ml.risk import AlertPersistence

CFG = FeatureConfig(rows=3, cols=4, window_ticks=3)
GROUND = ground_for((400, 300), {"altitude_m": 50, "hfov_deg": 90}, 60.0, 84.0)  # 0.25 m/px
HIGH, ALL = np.full((1, 2), 0.9), np.ones((1, 2), bool)


def test_flag_needs_consecutive_high_ticks():
    a = AlertPersistence(1, 2, threshold=0.5, persist_ticks=3, every=25)
    assert [a.update(5 + 25 * i, HIGH, ALL).all() for i in range(4)] == [False, False, True, True]
    assert not a.update(105, np.array([[0.4, 0.9]]), ALL)[0, 0]


def test_unscored_zone_and_time_gap_reset_the_count():
    a = AlertPersistence(1, 2, 0.5, 2, 25)
    a.update(5, HIGH, ALL)
    flags = a.update(30, HIGH, np.array([[False, True]]))
    assert list(flags[0]) == [False, True]
    assert not a.update(55, HIGH, ALL)[0, 0]          # count restarted at 1
    assert not a.update(105, HIGH, ALL).any()         # frame 80 missing
    with pytest.raises(ValueError):
        a.update(105, HIGH, ALL)
    with pytest.raises(ValueError):
        AlertPersistence(1, 1, 1.5, 1, 25)


def layers(n=6, a_total=24.0, drop_flow=()):
    grid = np.ones((6, 10))
    density = {str(25 * i): {"valid": np.ones((3, 4), int).tolist(),
                             "density": np.full((3, 4), a_total / 12).tolist()}
               for i in range(n)}
    flow = {str(25 * i): {"valid": grid.astype(int).tolist(), "u": grid.tolist(),
                          "v": (grid * 0).tolist(), "speed": grid.tolist(),
                          "speed_var": (grid * 0).tolist()}
            for i in range(n) if i not in drop_flow}
    points = {str(f): [[10.0, 10.0, 0.9], [20.0, 20.0, 0.9], [390.0, 290.0, 0.8]]
              for f in range(25 * n)}
    return Layers(density, flow, points)


def run(data, ticks=5):
    engine = FeatureEngine(CFG, GROUND, fps=25.0)
    return [engine.step(5 + 25 * i, data) for i in range(ticks)]


def test_sparse_frame_counts_b_points_and_dense_frame_uses_a():
    sparse = run(layers(a_total=24.0), 1)[0]
    assert (sparse.count_source == 0).all()
    area = np.prod(GROUND.cell_size_m(3, 4))
    assert sparse.tick.values["density"][0, 0] == pytest.approx(2 / area)
    assert sparse.tick.values["density"][2, 3] == pytest.approx(1 / area)
    dense = run(layers(a_total=2400.0), 1)[0]
    assert (dense.count_source == 1).all()
    assert dense.tick.values["density"][1, 1] == pytest.approx(200 / area)


def test_flow_is_converted_and_zones_are_scored_after_the_window():
    steps = run(layers())
    assert steps[0].tick.values["speed_mean"][0, 0] == pytest.approx(0.25 * 25)  # 1 px/frame
    assert not steps[0].tick.valid["density_trend"].any()          # one tick: no slope yet
    # the trend exists from tick 2, so a 3-tick window is first full at tick 4
    assert [s.scored.all() for s in steps] == [False, False, False, True, True]
    assert "stop_go" not in steps[-1].tick.values


def test_missing_flow_sample_blocks_scoring_and_is_not_replaced_by_an_old_one():
    steps = run(layers(n=8, drop_flow=(3,)), ticks=7)
    assert "speed_mean" not in steps[3].tick.values
    assert not any(s.scored.any() for s in steps[3:6])
    assert steps[6].scored.all()


def test_future_samples_do_not_change_a_tick():
    full = run(layers(n=6), 2)[1].tick
    cut = layers(n=6)
    past = Layers({k: v for k, v in cut.density.items() if int(k) <= 30},
                  {k: v for k, v in cut.flow.items() if int(k) + 5 <= 30},
                  {k: v for k, v in cut.points.items() if int(k) <= 30})
    only = run(past, 2)[1].tick
    for name in full.values:
        assert np.array_equal(full.values[name], only.values[name])


def test_non_tick_frame_is_refused():
    with pytest.raises(ValueError):
        FeatureEngine(CFG, GROUND, 25.0).step(25, layers())
