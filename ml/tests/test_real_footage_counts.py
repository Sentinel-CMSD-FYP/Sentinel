"""Count error helpers for the real footage crops (CPU, no models)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import real_footage_counts as C  # noqa: E402


def test_zone_share_of_a_box_covering_one_and_a_half_zones():
    share = C.zone_share([0, 0, 15, 10], (40, 20), rows=2, cols=4)  # zones of 10 x 10
    assert np.allclose(share[0], [1.0, 0.5, 0.0, 0.0])
    assert np.allclose(share[1], 0.0)


def test_points_in_counts_the_left_and_top_edge_but_not_the_right():
    pts = [[0, 0, 0.9], [9.9, 5, 0.9], [10, 5, 0.9], [5, 10, 0.9]]
    assert C.points_in(pts, [0, 0, 10, 10]) == 2


def test_errors_report_mae_bias_and_relative_error():
    e = C.errors([100, 50, 0], [80, 60, 5])
    assert e["mae"] == round((20 + 10 + 5) / 3, 1)
    assert e["bias"] == round((-20 + 10 + 5) / 3, 1)
    assert e["mean_relative_error"] == round((0.2 + 0.2) / 2, 3)  # the empty crop is skipped
