"""Tests for eval/infrastructure_yolo26/class_f1.py (mask matching and scores)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "infrastructure_yolo26"))
from class_f1 import mask_of, match, prf, read_labels  # noqa: E402


def square(x, y, side=10):
    return np.array([[x, y], [x + side, y], [x + side, y + side], [x, y + side]], np.float32)


def test_each_object_is_matched_once_and_best_score_first():
    size = (100, 100)
    truth = [mask_of(square(10, 10), size), mask_of(square(60, 60), size)]
    preds = [(0.9, mask_of(square(11, 11), size)), (0.5, mask_of(square(10, 10), size)),
             (0.4, mask_of(square(30, 30), size))]
    assert match(preds, truth) == (1, 2, 1)
    assert match([], truth) == (0, 0, 2) and match(preds, []) == (0, 3, 0)


def test_scores_and_labels(tmp_path):
    r = prf(1, 2, 1)
    assert (r["precision"], r["recall"], r["f1"]) == pytest.approx((1 / 3, 0.5, 0.4))
    assert prf(0, 0, 0)["f1"] is None
    f = tmp_path / "a.txt"
    f.write_text("2 0 0 0.5 0 0.5 0.5\n\n")
    [(cls, xy)] = read_labels(f, (100, 200))
    assert cls == 2 and xy.tolist() == [[0, 0], [50, 0], [50, 100]]
