"""Ground scale from objects of known size (decision 0035 section 11)."""

import numpy as np
import pytest

from sentinel_ml.features import zones as Z
from sentinel_ml.features.units import Ground, flow_in_si, ground_for, uses_measured_scale
from sentinel_ml.geometry.scale_estimate import (
    PERSON_M,
    ScaleFit,
    fit_objects,
    fit_scale,
    scale_fits,
)

W, H = 1920, 1080


def people(c: float, y_h: float, rows: np.ndarray, x: float = 500.0) -> list:
    """Person boxes whose width follows a camera with scale c (y - y_h) pixels per metre."""
    out = []
    for y in rows:
        w = PERSON_M * c * (y - y_h)
        out.append((x, y - w, x + w, y + w, "person"))
    return out


def test_fit_recovers_a_tilted_camera():
    rows = np.linspace(150, 1050, 60)
    f = fit_objects(people(0.05, -1500.0, rows), (W, H))
    assert f.b == pytest.approx(0.05, rel=0.02)
    assert -f.a / f.b == pytest.approx(-1500.0, rel=0.02)
    assert f.px_per_m(540.0) == pytest.approx(0.05 * 2040, rel=0.02)
    assert "y_lo" not in f.to_dict()  # unbounded: no infinity written into clip.json
    assert ScaleFit.from_dict(f.to_dict()).px_per_m(540.0) == pytest.approx(f.px_per_m(540.0))


def test_narrow_rows_give_a_constant_scale_without_perspective():
    rows = np.linspace(500, 560, 30)
    f = fit_scale(rows, np.full(30, 40.0), (W, H))
    assert f.b == 0.0 and f.a == pytest.approx(40.0)
    assert f.depth_factor(100.0) == 1.0
    area = f.zone_area_m2((W, H), 9, 16)
    assert np.allclose(area[2:7], (W / 16 / 40.0) * (H / 9 / 40.0))
    assert np.isnan(area[0]).all() and np.isnan(area[-1]).all()  # far from any measured row


def test_too_few_objects_give_no_fit():
    assert fit_objects(people(0.05, -1500.0, np.linspace(100, 1000, 5)), (W, H)) is None
    assert scale_fits({0: []}, (W, H), 25.0) == []


def test_zones_near_the_horizon_are_unknown():
    rows = np.linspace(700, 1050, 60)  # only the bottom of a view whose horizon is at row 100
    f = fit_objects(people(0.1, 100.0, rows), (W, H))
    area = f.zone_area_m2((W, H), 9, 16)
    assert np.isnan(area[0]).all() and np.isfinite(area[-1]).all()
    assert (np.diff(area[np.isfinite(area[:, 0]), 0]) < 0).all()  # far zones hold more ground


def test_a_climbing_drone_gets_a_fit_per_stretch():
    rows = np.linspace(150, 1050, 40)
    low = {f: people(0.05, -1500.0, rows) for f in range(0, 250, 25)}
    high = {f: people(0.025, -1500.0, rows) for f in range(250, 500, 25)}
    fits = scale_fits({**low, **high}, (W, H), 25.0)
    assert [f["start"] for f in fits] == [0, 250]
    assert fits[0]["b"] == pytest.approx(2 * fits[1]["b"], rel=0.05)


def test_ground_uses_fits_only_without_a_stated_altitude():
    fit = ScaleFit(40.0, 0.0, 1000.0, 50, 10.0).to_dict()
    measured = ground_for((W, H), {"scale_fits": [{"start": 0, **fit}]}, 60.0, 84.0)
    assert measured.fits and not measured.assumed
    assumed = {"altitude_m": 50.0, "hfov_deg": 80.0, "altitude_source": "assumed",
               "scale_fits": [{"start": 0, **fit}]}
    assert uses_measured_scale(assumed) and ground_for((W, H), assumed, 60.0, 84.0).fits
    stated = {**assumed, "altitude_source": "metadata"}
    assert not uses_measured_scale(stated) and not ground_for((W, H), stated, 60.0, 84.0).fits


def test_ground_for_frame_and_per_row_flow():
    near = ScaleFit(40.0, 0.0, 1000.0, 50, 10.0)
    far = ScaleFit(20.0, 0.0, 1000.0, 50, 5.0)
    g = Ground(0.1, (W, H), False, ((0, near), (100, far)))
    assert g.for_frame(50).fit is near and g.for_frame(150).fit is far
    tilted = Ground(0.1, (W, H), False, ((0, ScaleFit(20.0, 0.05, 2000.0, 50, 5.0)),))
    one = np.ones((2, 3))
    si = flow_in_si({"u": one, "v": one, "speed": one, "speed_var": one, "valid": one > 0},
                    "px_per_frame", tilted.for_frame(0), 10.0)
    assert si["speed"][0, 0] > si["speed"][1, 0]  # a pixel near the top covers more ground


def test_density_with_zone_areas_and_pooling():
    people_ = np.array([[2.0, 0.0], [4.0, 4.0]])
    ok = np.ones((2, 2), bool)
    v, valid = Z.density(people_, ok, np.array([[4.0, np.nan], [2.0, 2.0]]))
    assert not valid[0, 1] and v[0, 0] == pytest.approx(0.5) and v[1, 0] == pytest.approx(2.0)
    v, _ = Z.density(people_, ok, np.array([[4.0, 4.0], [2.0, 2.0]]), pool_below_m2=3.0)
    assert v[1, 0] == pytest.approx(10.0 / 12.0)  # all four zones are its neighbours
    assert v[0, 0] == pytest.approx(0.5)  # large enough: its own density
