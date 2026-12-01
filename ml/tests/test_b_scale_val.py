"""The shrink-and-pad used to compare Model B checkpoints (CPU)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
from b_scale_val import shrink  # noqa: E402


def test_points_move_with_the_picture():
    image = np.zeros((100, 200, 3), np.uint8)
    image[40:60, 90:110] = 255  # centred block stays centred
    out, pts = shrink(image, np.array([[100.0, 50.0], [0.0, 0.0]]), 0.5)
    assert out.shape == image.shape
    assert pts.tolist() == [[100.0, 50.0], [50.0, 25.0]]
    assert out[50, 100, 0] == 255 and out[:25].sum() == 0 and out[:, :50].sum() == 0


def test_scale_one_changes_nothing_and_bad_scales_are_refused():
    image = np.ones((10, 10, 3), np.uint8)
    out, pts = shrink(image, np.array([[1.0, 2.0]]), 1.0)
    assert out is image and pts.tolist() == [[1.0, 2.0]]
    with pytest.raises(ValueError):
        shrink(image, pts, 1.5)
