"""Tests for eval/clip_failure_analysis.py helpers (synthetic data, CPU)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
from clip_failure_analysis import clip_stats, nn_spacing, spearman  # noqa: E402


def test_nn_spacing_known_grid():
    xy = np.array([[0, 0], [10, 0], [20, 0]], float)
    assert nn_spacing(xy) == 10.0
    assert np.isnan(nn_spacing(xy[:1]))


def test_spearman_monotone_and_inverse():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert np.isnan(spearman([1, 2], [1, 2]))


def test_clip_stats_threshold_drops_low_scores():
    gt = {0: (np.array([[10, 10], [50, 50]], float), np.array([1, 2]))}
    pred = {"0": [[10, 10, 0.25], [50, 50, 0.30]]}
    s = clip_stats(pred, gt, 10.0, 0.2, 0.35)
    assert s["recall_thr0.2"] == 1.0
    assert s["recall_thr0.35"] == 0.0
    assert s["kept_per_gt_thr0.35"] == 0.0
