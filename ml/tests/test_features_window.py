"""Tier 2 timing and window rules (synthetic data, CPU)."""

from pathlib import Path

import numpy as np
import pytest

from sentinel_ml.features import (
    REQUIRED,
    FeatureConfig,
    Tick,
    WindowBuffer,
    is_tick,
    latest_usable,
)

CFG = FeatureConfig(rows=2, cols=3, every=25, tick_offset=5, window_ticks=3)
RISK_YAML = Path(__file__).resolve().parents[1] / "configs" / "risk.yaml"


def make_tick(frame_id, bad=(), names=REQUIRED):
    """All named features valid, except the (feature, row, col) entries in ``bad``."""
    values = {n: np.ones((2, 3)) for n in names}
    valid = {n: np.ones((2, 3), bool) for n in names}
    for name, r, c in bad:
        valid[name][r, c] = False
    return Tick(frame_id, values, valid)


def filled(n=3, start=5):
    buf = WindowBuffer(CFG)
    for i in range(n):
        buf.push(make_tick(start + 25 * i))
    return buf


def test_config_file_loads_and_bad_values_are_refused():
    cfg = FeatureConfig.from_yaml(RISK_YAML)
    assert (cfg.rows, cfg.cols, cfg.every, cfg.tick_offset) == (9, 16, 25, 5)
    with pytest.raises(ValueError):
        FeatureConfig(every=25, tick_offset=25)
    with pytest.raises(ValueError):
        FeatureConfig(window_ticks=0)


def test_tick_frames():
    assert [f for f in range(60) if is_tick(f, 25, 5)] == [5, 30, 55]


def test_flow_is_usable_on_offset_ticks_but_never_on_ticks_without_offset():
    flow_keys = [0, 25, 50]                       # D stores under k, computed at k + 5
    assert latest_usable(flow_keys, 30, max_age=25, delay=5) == 25
    assert latest_usable(flow_keys, 25, max_age=25, delay=5) is None   # why ticks are offset
    assert latest_usable(flow_keys, 29, max_age=25, delay=5) is None   # 25 not computed yet


def test_future_and_stale_samples_are_never_used():
    assert latest_usable([50], 30, max_age=25) is None   # future
    assert latest_usable([0], 30, max_age=25) is None    # stale
    assert latest_usable([0, 25, 50], 30, max_age=25) == 25


def test_zone_is_scored_only_after_a_full_window():
    buf = WindowBuffer(CFG)
    for i, expected in enumerate([False, False, True, True]):
        buf.push(make_tick(5 + 25 * i))
        assert buf.scored().all() == expected
    assert len(buf) == 3


def test_one_invalid_required_input_blocks_that_zone_until_it_leaves_the_window():
    buf = filled(2)
    buf.push(make_tick(55, bad=[("convergence", 0, 1)]))
    assert not buf.scored()[0, 1] and buf.scored().sum() == 5
    buf.push(make_tick(80))
    buf.push(make_tick(105))
    assert not buf.scored()[0, 1]                 # bad tick still inside the window
    assert buf.history()[0, 1] == 2
    buf.push(make_tick(130))
    assert buf.scored().all()


def test_gap_in_time_empties_the_window():
    buf = filled(3)
    buf.push(make_tick(105))                      # 80 is missing
    assert len(buf) == 1 and not buf.scored().any()


def test_missing_feature_counts_as_invalid_and_optional_one_does_not_block():
    buf = filled(2)
    buf.push(make_tick(55, names=[n for n in REQUIRED if n != "density"]))
    assert not buf.scored().any()
    assert filled(3).scored().all()               # stop_go never pushed
    assert not filled(3).scored(required=("stop_go",)).any()


def test_empty_window_scores_nothing():
    buf = WindowBuffer(CFG)
    assert not buf.scored().any()
    assert buf.stack("density")[0].shape == (0, 2, 3)


def test_stack_hides_invalid_values():
    buf = WindowBuffer(CFG)
    buf.push(make_tick(5, bad=[("density", 1, 2)]))
    values, valid = buf.stack("density")
    assert np.isnan(values[0, 1, 2]) and not valid[0, 1, 2] and values[0, 0, 0] == 1


@pytest.mark.parametrize("tick", [
    Tick(5, {"density": np.ones((3, 2))}, {"density": np.ones((3, 2), bool)}),
    Tick(5, {"density": np.ones((2, 3))}, {}),
    Tick(5, {"density": np.ones((2, 3))}, {"density": np.ones((2, 3), int)}),
    Tick(5, {"density": np.full((2, 3), np.nan)}, {"density": np.ones((2, 3), bool)}),
    Tick(5, {"speed": np.ones((2, 3))}, {"speed": np.ones((2, 3), bool)}),
])
def test_bad_ticks_are_refused(tick):
    with pytest.raises(ValueError):
        WindowBuffer(CFG).push(tick)


def test_ticks_must_move_forward():
    buf = filled(2)
    with pytest.raises(ValueError):
        buf.push(make_tick(30))
