"""Tests for eval/score_thr_candidates.py helpers (synthetic data, CPU)."""

import sys
from pathlib import Path

import numpy as np

_EVAL = str(Path(__file__).resolve().parents[2] / "eval")
if _EVAL not in sys.path:
    sys.path.insert(0, _EVAL)
from score_thr_candidates import calibrate_r, choose, clip_median_score, clip_threshold  # noqa: E402


def test_clip_median_uses_only_points_above_b_threshold_and_first_frames():
    doc = {"frames": {"0": [[1, 1, 0.1], [2, 2, 0.3], [3, 3, 0.5]],
                      "1": [[4, 4, 0.7]], "2": [[5, 5, 0.9]]}}
    assert clip_median_score(doc, 0.2, n_frames=2) == 0.5   # 0.3, 0.5, 0.7
    assert np.isnan(clip_median_score({"frames": {"0": [[1, 1, 0.1]]}}))


def test_threshold_is_clamped_and_average_clip_gets_the_cap():
    r = calibrate_r([0.4, 0.6], cap=0.35)                    # mean median 0.5
    assert abs(clip_threshold(0.5, r, 0.2, 0.35) - 0.35) < 1e-9
    assert clip_threshold(0.1, r, 0.2, 0.35) == 0.2          # floor
    assert clip_threshold(0.9, r, 0.2, 0.35) == 0.35         # cap
    assert clip_threshold(float("nan"), r, 0.2, 0.35) == 0.35


def _res(err, cov):
    return {"mean_err_pct_min_len": err, "mean_coverage": cov}


def test_choose_follows_the_pre_declared_rule():
    ref = _res(10.0, 0.92)
    assert choose({"reference": ref, "A": _res(12.0, 0.95), "C": _res(12.0, 0.95)}, 1.0, 0.88) \
        == "reference"                                        # both over the 1.0 guard
    assert choose({"reference": ref, "A": _res(9.0, 0.95), "C": _res(9.5, 0.95)}, 1.0, 0.88) \
        == "C"                                                # within 1.0 of the best, C wins
    assert choose({"reference": ref, "A": _res(5.0, 0.95), "C": _res(9.0, 0.95)}, 1.0, 0.88) \
        == "A"                                                # A clearly better
    assert choose({"reference": ref, "A": _res(9.0, 0.80), "C": _res(10.5, 0.90)}, 1.0, 0.88) \
        == "C"                                                # A fails the coverage floor
