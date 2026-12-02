"""Tier 2 features on synthetic input with known answers (CPU)."""

import numpy as np
import pytest

from sentinel_ml.features import zones as Z
from sentinel_ml.features.units import flow_in_si, ground_for

ALL = np.ones((3, 4), bool)


def ramp(axis, step, shape=(3, 4)):
    """Values rising by ``step`` per cell along ``axis``."""
    return np.indices(shape)[axis] * float(step)


def test_overlap_shares_sum_to_one_per_zone():
    w = Z.overlap_weights((6, 10), (9, 16))
    assert w.shape == (9, 16, 6, 10)
    assert np.allclose(w.sum(axis=(2, 3)), 1.0)


def test_resample_keeps_a_constant_field_and_the_mean():
    v, ok = Z.resample_to_zones(np.full((6, 10), 2.5), np.ones((6, 10), bool), 9, 16)
    assert ok.all() and np.allclose(v, 2.5)
    src = np.arange(60, dtype=float).reshape(6, 10)
    v, ok = Z.resample_to_zones(src, np.ones((6, 10), bool), 9, 16)
    assert v.mean() == pytest.approx(src.mean())


def test_resample_needs_enough_valid_area_and_ignores_invalid_values():
    src = np.array([[1.0, 999.0, 999.0]])
    valid = np.array([[True, False, False]])
    v, ok = Z.resample_to_zones(src, valid, 1, 1, min_cover=0.5)    # a third is valid
    assert not ok.any() and v[0, 0] == 0
    v, ok = Z.resample_to_zones(src, valid, 1, 1, min_cover=0.3)
    assert ok.all() and v[0, 0] == pytest.approx(1.0)


def test_resample_with_nothing_valid_is_invalid():
    v, ok = Z.resample_to_zones(np.ones((2, 2)), np.zeros((2, 2), bool), 3, 3)
    assert not ok.any() and (v == 0).all()


def test_density_per_square_metre():
    people = np.full((3, 4), 20.0)
    d, ok = Z.density(people, ALL, zone_area_m2=10.0)
    assert ok.all() and np.allclose(d, 2.0)
    with pytest.raises(ValueError):
        Z.density(people, ALL, 0.0)


def test_density_trend_is_the_slope_per_second():
    window = np.stack([np.full((3, 4), 1.0 + 0.5 * i) for i in range(5)])   # +0.5 per tick
    valid = np.ones(window.shape, bool)
    valid[2, 0, 0] = False
    slope, ok = Z.density_trend(window, valid, tick_s=2.0)
    assert np.allclose(slope[ok], 0.25)
    assert not ok[0, 0] and ok.sum() == 11
    _, ok = Z.density_trend(window[:1], valid[:1], 2.0)
    assert not ok.any()


def test_density_gradient_of_a_ramp():
    g, ok = Z.density_gradient(ramp(1, 3.0), ALL, zone_w_m=2.0, zone_h_m=5.0)
    assert ok.all() and np.allclose(g, 1.5)           # edges use one-sided differences
    g, ok = Z.density_gradient(ramp(0, 5.0), ALL, 2.0, 5.0)
    assert np.allclose(g[ok], 1.0)


def test_gradient_is_invalid_without_a_valid_neighbour():
    valid = ALL.copy()
    valid[:, 1] = False
    _, ok = Z.density_gradient(ramp(1, 1.0), valid, 1.0, 1.0)
    assert not ok[:, 0].any() and not ok[:, 1].any() and ok[:, 2:].all()


def test_speed_var_adds_variance_inside_and_between_cells():
    speed = np.array([[1.0, 3.0]])
    var = np.array([[0.5, 1.5]])
    valid = np.ones((1, 2), bool)
    m, _ = Z.speed_mean(speed, valid, 1, 1)
    v, ok = Z.speed_var(speed, var, valid, 1, 1)
    assert m[0, 0] == pytest.approx(2.0)
    assert ok.all() and v[0, 0] == pytest.approx(1.0 + 1.0)   # within 1.0, between 1.0
    v, _ = Z.speed_var(speed, var, valid, 1, 4)               # zones smaller than a cell
    assert np.allclose(v, [[0.5, 0.5, 1.5, 1.5]])


def test_convergence_sign():
    x = ramp(1, 1.0) - 1.5
    y = ramp(0, 1.0) - 1.0
    inward, ok = Z.convergence(-x, -y, ALL, 1.0, 1.0)
    assert ok.all() and np.allclose(inward, 2.0)
    outward, _ = Z.convergence(x, y, ALL, 1.0, 1.0)
    assert np.allclose(outward, -2.0)
    uniform, _ = Z.convergence(np.ones((3, 4)), np.zeros((3, 4)), ALL, 1.0, 1.0)
    assert np.allclose(uniform, 0.0)


def test_counter_flow_zero_for_one_direction_and_high_for_opposing():
    still = np.zeros((3, 4))
    same, ok = Z.counter_flow(np.ones((3, 4)), still, ALL)
    assert ok.all() and np.allclose(same, 0.0)
    opposing = np.tile([1.0, -1.0, 1.0, -1.0], (3, 1))
    c, _ = Z.counter_flow(opposing, still, ALL)
    assert c[1, 0] == pytest.approx(1.0)              # a 3 x 2 box: three each way
    assert c[1, 1] == pytest.approx(2.0 / 3.0)        # a 3 x 3 box: six against three
    slow, _ = Z.counter_flow(opposing * 0.01, still, ALL, min_speed=0.1)
    assert np.allclose(slow, 0.0)


def test_non_finite_valid_value_is_refused():
    bad = np.full((3, 4), np.nan)
    with pytest.raises(ValueError):
        Z.density(bad, ALL, 1.0)
    v, ok = Z.density(bad, np.zeros((3, 4), bool), 1.0)
    assert not ok.any() and (v == 0).all()


def test_ground_uses_assumed_values_only_when_the_clip_has_none():
    g = ground_for((1920, 1080), None, 60.0, 76.2)
    assert g.assumed and g.gsd_m == pytest.approx(2 * 60 * np.tan(np.radians(38.1)) / 1920)
    stated = ground_for((1920, 1080), {"altitude_m": 50, "hfov_deg": 80,
                                       "altitude_source": "stated"}, 60.0, 76.2)
    assert not stated.assumed
    assert ground_for((1920, 1080), {"altitude_m": 50}, 60.0, 76.2).assumed
    w, h = g.cell_size_m(9, 16)
    assert w == pytest.approx(h) == pytest.approx(120 * g.gsd_m)


def test_flow_in_si_converts_speed_and_variance():
    g = ground_for((1000, 500), {"altitude_m": 50, "hfov_deg": 90}, 60.0, 76.2)   # 0.1 m/px
    sample = {"valid": [[1]], "u": [[2.0]], "v": [[0.0]], "speed": [[2.0]], "speed_var": [[3.0]]}
    out = flow_in_si(sample, "px_per_frame", g, fps=10.0)
    assert out["u"][0, 0] == pytest.approx(2.0) and out["speed_var"][0, 0] == pytest.approx(3.0)
    out = flow_in_si(sample, "px_per_frame", g, fps=20.0)
    assert out["speed"][0, 0] == pytest.approx(4.0)
    assert out["speed_var"][0, 0] == pytest.approx(12.0)
    assert flow_in_si(sample, "m_per_s", g, 20.0)["speed"][0, 0] == 2.0
    del sample["speed_var"]
    with pytest.raises(KeyError):
        flow_in_si(sample, "px_per_frame", g, 20.0)
