"""Skipped frames: stable ids, the ``steps`` option and the layers' max age (CPU)."""

import numpy as np
import pytest

from sentinel_ml.layer_age import max_age_for
from sentinel_ml.tracking import PointTracker, TrackerConfig

SIZE = (1000, 600)


def heads(frame):
    return np.array([[100 + 1.0 * frame, 100.0, 0.9], [800 - 1.0 * frame, 400.0, 0.9]])


def ids_over(frames, cfg, count_gaps=False):
    tracker, seen, last = PointTracker(SIZE, cfg), [], None
    for f in frames:
        steps = f - last if count_gaps and last is not None else 1
        seen.append({r[0] for r in tracker.update(heads(f), steps=steps)})
        last = f
    return seen


@pytest.mark.parametrize("count_gaps", [False, True])
def test_ids_stay_stable_when_frames_are_removed(count_gaps):
    frames = [0, 1, 2, 3, 4, 7, 8, 12, 13, 17, 20, 21, 26, 30]
    seen = ids_over(frames, TrackerConfig(max_age=75), count_gaps)
    assert all(s == {1, 2} for s in seen)


def test_steps_count_skipped_time_towards_the_miss_limit():
    cfg = TrackerConfig(max_age=5, min_hits=3)
    point = np.array([[300.0, 300.0, 0.9]])
    for steps, same_id in ((6, True), (7, False)):
        tracker = PointTracker(SIZE, cfg)
        for _ in range(3):
            tracker.update(point)
        tracker.update(point, steps=steps)  # steps - 1 intervals were skipped
        for _ in range(3):
            rows = tracker.update(point)
        assert ([r[0] for r in rows] == [1]) is same_id


def test_steps_must_be_positive():
    with pytest.raises(ValueError):
        PointTracker(SIZE).update(heads(0), steps=0)


def test_max_age_follows_the_sampling_gaps():
    assert max_age_for(range(100), 1) == 1
    assert max_age_for([0, 3, 5, 8, 10, 13], 1) == 3
    assert max_age_for([0, 200, 400], 1) == 25
    assert max_age_for([7], 1) == 1
    assert max_age_for(range(100), 25) == 25
    assert max_age_for([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 40], 1) == 1  # one stall stays a gap
