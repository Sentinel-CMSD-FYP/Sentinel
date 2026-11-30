"""Tests for the opt-in causal per-stream score threshold (decision 0018)."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from sentinel_ml.tracking.tracker import PointTracker, TrackerConfig

_EVAL = str(Path(__file__).resolve().parents[2] / "eval")
if _EVAL not in sys.path:
    sys.path.insert(0, _EVAL)
from score_thr_live_check import accept  # noqa: E402


def _tracker(**kw):
    cfg = replace(TrackerConfig(score_thr=0.35, min_hits=1), **kw)
    return PointTracker((1000, 1000), cfg)


def test_off_by_default_keeps_the_fixed_threshold():
    t = _tracker()
    pts = np.array([[100.0, 100.0, 0.30]])
    assert t._threshold(pts) == 0.35


def test_threshold_follows_median_and_is_clamped():
    t = _tracker(adaptive_r=0.7, adaptive_frames=2)
    low = np.array([[10.0, 10.0, 0.25], [20.0, 20.0, 0.25]])   # median 0.25 -> 0.175 -> floor 0.2
    assert t._threshold(low) == 0.2
    high = np.array([[10.0, 10.0, 0.9]])                       # median stays 0.25
    assert abs(t._threshold(high) - 0.2) < 1e-9
    assert t._threshold(high) <= 0.35                          # never above the cap


def test_median_is_frozen_after_the_warm_up_frames():
    t = _tracker(adaptive_r=1.0, adaptive_frames=1)
    t._threshold(np.array([[1.0, 1.0, 0.30]]))                 # warm-up frame: median 0.30
    thr = t._threshold(np.array([[1.0, 1.0, 0.99], [2.0, 2.0, 0.99]]))
    assert abs(thr - 0.30) < 1e-9                              # later scores do not move it


def test_low_score_stream_keeps_points_the_fixed_threshold_drops():
    pts = np.array([[100.0, 100.0, 0.28], [300.0, 300.0, 0.27]])
    fixed = _tracker()
    live = _tracker(adaptive_r=0.7237)
    assert fixed.update(pts) == []                             # 0.28, 0.27 < 0.35
    assert len(live.update(pts)) == 2                          # threshold 0.2 (floor)


def test_acceptance_rule():
    c = {"mean_err_pct_min_len": 6.8, "mean_coverage": 0.92}
    assert accept({"mean_err_pct_min_len": 7.7, "mean_coverage": 0.90}, c, 1.0, 0.88)
    assert not accept({"mean_err_pct_min_len": 8.0, "mean_coverage": 0.90}, c, 1.0, 0.88)
    assert not accept({"mean_err_pct_min_len": 6.0, "mean_coverage": 0.85}, c, 1.0, 0.88)


def test_pipeline_tracks_builder_can_switch_the_adaptive_threshold_on():
    from types import SimpleNamespace

    from sentinel_ml.pipeline.registry import _tracks

    points = SimpleNamespace(cfg=SimpleNamespace(every=1))
    off = _tracks(None, points, 25.0)
    on = _tracks(None, points, 25.0, adaptive_r=0.7237)
    assert off.tracker_cfg.adaptive_r is None             # the default is unchanged
    assert on.tracker_cfg.adaptive_r == 0.7237 and on.tracker_cfg.score_thr == 0.35
