"""Tests for eval/density_dmcount/stress_val.py (views and the selection rule, decision 0024)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "density_dmcount"))
from stress_val import make_view, select  # noqa: E402


def result(sparse, moderate, dense, score):
    return {"views": {"plain": {"sparse": sparse, "moderate": moderate, "dense": dense}},
            "S": score}


def test_zoom_counts_only_the_heads_it_keeps_and_dark_keeps_all():
    frame = np.full((160, 160, 3), 200, np.uint8)
    points = np.array([[80.0, 80.0], [5.0, 5.0]])
    zoomed, n = make_view("zoom", frame, points)
    assert zoomed.shape == frame.shape and n == 1
    dark, n = make_view("dark", frame, points)
    assert n == 2 and dark.mean() == pytest.approx(255 * (200 / 255) ** 2.2 * 0.6, abs=1.0)


def test_selection_needs_the_guard_and_a_real_gain():
    base = result(25.0, 10.0, 8.0, 40.0)
    winner, passes = select(base, {"worse_dense": result(20.0, 9.0, 10.5, 20.0),
                                   "good": result(26.0, 11.0, 9.0, 35.0)})
    assert winner == "good" and passes == {"worse_dense": False, "good": True}
    assert select(base, {"tiny": result(25.0, 10.0, 8.0, 39.5)})[0] is None
