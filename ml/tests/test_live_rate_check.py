"""Tests for eval/live_rate_check.py helpers (synthetic data, CPU)."""

import sys
from pathlib import Path

_EVAL = str(Path(__file__).resolve().parents[2] / "eval")
if _EVAL not in sys.path:
    sys.path.insert(0, _EVAL)
from live_rate_check import scaled_min_len, subsample_doc, subsample_gt  # noqa: E402


def test_subsample_keeps_every_kth_frame_and_sets_the_stride():
    doc = {"frame_stride": 1, "frames": {str(i): [[i, i, 0.5]] for i in range(10)}}
    out = subsample_doc(doc, 3)
    assert list(out["frames"]) == ["0", "3", "6", "9"]
    assert out["frame_stride"] == 3
    assert doc["frame_stride"] == 1 and len(doc["frames"]) == 10   # input untouched


def test_gt_is_cut_to_the_same_frames():
    doc_k = {"frames": {"0": [], "3": []}}
    gt = {0: "a", 1: "b", 3: "c", 4: "d"}
    assert subsample_gt(gt, doc_k) == {0: "a", 3: "c"}


def test_scaled_min_len():
    assert scaled_min_len(45, 1) == 45
    assert scaled_min_len(45, 2) == 23
    assert scaled_min_len(45, 10) == 5
    assert scaled_min_len(3, 10) == 1
