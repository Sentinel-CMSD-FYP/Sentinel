"""Density fill of the zones B misses (sentinel_ml.localization.fill), with fake models."""

import numpy as np

from sentinel_ml.density.dmcount import DensityMap
from sentinel_ml.localization.fill import DensityFill, FillConfig, map_peaks, zone_of


class FakeA:
    """A density model with fixed blobs: one person per given (x, y) in source pixels."""

    def __init__(self, people):
        self.people = people

    def predict(self, frame):
        h, w = frame.shape[0] // 8, frame.shape[1] // 8
        d = np.zeros((h, w), np.float32)
        for x, y in self.people:
            d[int(y * h / frame.shape[0]), int(x * w / frame.shape[1])] += 1.0
        return DensityMap(d, frame.shape[:2])


def test_zone_of_uses_the_grid_over_the_frame():
    xy = np.array([[0, 0], [319.9, 239.9], [160, 0]])
    assert zone_of(xy, (320, 240), 2, 2).tolist() == [0, 3, 1]


def test_map_peaks_takes_maxima_first_and_the_wanted_number_per_zone():
    d = np.zeros((10, 20), np.float32)
    d[2, 3], d[2, 7], d[7, 15] = 1.0, 0.8, 1.0
    pts = map_peaks(d, (160, 80), np.array([[2, 0], [0, 1]]))
    assert len(pts) == 3
    assert np.allclose(pts[:2], [[28, 20], [60, 20]])  # cell centres of the two maxima
    assert np.allclose(pts[2], [124, 60])


def test_fill_replaces_only_zones_where_b_misses_people():
    frame = np.zeros((160, 320, 3), np.uint8)
    left = [(20 + 10 * i, 40) for i in range(6)]  # 6 people in zone (0, 0)
    right = [(200 + 10 * i, 40) for i in range(4)]  # 4 people in zone (0, 1)
    a = FakeA(left + right)
    b = np.array([[x, y, 0.9] for x, y in right], float)  # B finds the right ones only
    fill = DensityFill(a, None, cfg=FillConfig(rows=2, cols=2, ratio=0.3, min_people=3))
    out = fill(0, frame, b)
    assert len(out) == 10 and (out[:, 2] == 0.9).sum() == 4 and (out[:, 2] == 0.5).sum() == 6
    assert fill.filled == {"0": 6}


def test_fill_keeps_b_where_it_agrees_and_holds_the_decision_between_checks():
    frame = np.zeros((160, 320, 3), np.uint8)
    people = [(20 + 10 * i, 40) for i in range(6)]
    b = np.array([[x, y, 0.9] for x, y in people], float)
    fill = DensityFill(FakeA(people), None, cfg=FillConfig(rows=2, cols=2, check_every=25))
    assert fill(0, frame, b) is b
    assert fill(1, frame, b[:0]) is not None and len(fill(1, frame, b[:0])) == 0  # no check: B kept
