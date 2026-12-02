"""Stop-and-go on synthetic tracks with known pulses (CPU)."""

import numpy as np
import pytest

from sentinel_ml.features import FeatureConfig
from sentinel_ml.features.config import StopGoConfig
from sentinel_ml.features.engine import FeatureEngine, Layers
from sentinel_ml.features.units import ground_for
from sentinel_ml.features.zones import stop_go

FPS = 25.0
GROUND = ground_for((400, 400), {"altitude_m": 50, "hfov_deg": 90}, 60.0, 84.0)  # 0.25 m/px
CFG = StopGoConfig()
T = 250  # ten 1 s steps: frames 0, 25, ..., 250
PEOPLE, ON = np.full((1, 1), 3.0), np.ones((1, 1), bool)
STILL = {f: (0.0, 0.0) for f in range(0, T + 1, 25)}


def walk(speeds, tid=1, x=10.0, y=10.0, drift=0.0):
    """Rows at every second for a track moving right at ``speeds`` (m/s, one per step)."""
    out = {0: [tid, x, y, 0.9]}
    for i, v in enumerate(speeds, 1):
        x += v / GROUND.gsd_m + drift
        out[25 * i] = [tid, x, y, 0.9]
    return out


def clip(*paths):
    return {f: [p[f] for p in paths if f in p] for f in range(0, T + 1, 25)}


def share(tracks, camera=STILL, people=PEOPLE, cfg=CFG, t=T):
    value, valid = stop_go(tracks, camera, t, GROUND, 1, 1, FPS, people, ON, cfg)
    return float(value[0, 0]), bool(valid[0, 0])


PULSE = [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
WALK, STAND = [1.0] * 10, [0.0] * 10


def test_share_of_alternating_tracks():
    tracks = clip(walk(PULSE, 1), walk(PULSE, 2, y=50), walk(WALK, 3, y=90),
                  walk(STAND, 4, y=130))
    assert share(tracks, people=np.full((1, 1), 4.0)) == (0.5, True)


def test_one_stop_is_not_alternating_but_two_changes_are():
    once = [1.0] * 5 + [0.0] * 5
    twice = [1.0] * 3 + [0.0] * 3 + [1.0] * 4
    assert share(clip(*(walk(once, i, y=20 * i) for i in (1, 2, 3)))) == (0.0, True)
    assert share(clip(*(walk(twice, i, y=20 * i) for i in (1, 2, 3)))) == (1.0, True)


def test_speeds_between_the_thresholds_keep_the_state():
    slow = [1.0, 0.35, 1.0, 0.35, 1.0, 0.35, 1.0, 0.35, 1.0, 0.35]
    assert share(clip(*(walk(slow, i, y=20 * i) for i in (1, 2, 3)))) == (0.0, True)


def test_camera_shift_is_removed_and_never_assumed_zero():
    drifting = clip(*(walk(STAND, i, y=20 * i, drift=8.0) for i in (1, 2, 3)))
    pulsing = clip(*(walk(PULSE, i, y=20 * i, drift=8.0) for i in (1, 2, 3)))
    camera = {f: (8.0, 0.0) for f in STILL}
    assert share(drifting, camera) == (0.0, True)
    assert share(pulsing, camera) == (1.0, True)
    assert share(pulsing, {}) == (0.0, False)


def test_no_change_is_counted_across_a_missing_step():
    paths = [walk(PULSE, i, y=20 * i) for i in (1, 2, 3)]
    camera = dict(STILL)
    for f in (75, 125, 175, 225):  # the steps in which the state would change
        camera[f] = None
    assert share(clip(*paths), camera) == (0.0, True)


def test_zone_needs_enough_tracks_and_enough_coverage():
    two = clip(walk(PULSE, 1), walk(PULSE, 2, y=50))
    three = clip(*(walk(PULSE, i, y=20 * i) for i in (1, 2, 3)))
    assert share(two)[1] is False
    assert share(three, people=np.full((1, 1), 7.0))[1] is False
    assert share(three, people=np.full((1, 1), 6.0))[1] is True


def test_later_frames_are_not_read():
    three = clip(*(walk(STAND, i, y=20 * i) for i in (1, 2, 3)))
    more = dict(three)
    more[275] = [[1, 300.0, 20.0, 0.9]]
    assert share(three) == share(more)


def test_engine_gives_stop_go_only_with_tracks_and_camera():
    paths = [walk(PULSE, i, y=20 * i) for i in (1, 2, 3)]
    rows = {str(f + 5): v for f, v in clip(*paths).items()}  # ticks are at 5, 30, ...
    density = {str(25 * i): {"valid": [[1]], "density": [[3.0]]} for i in range(11)}
    points = {str(T + 5): [[10.0, 20.0, 0.9]] * 3}
    camera = {str(25 * i): (0.0, 0.0) for i in range(11)}
    cfg = FeatureConfig(rows=1, cols=1, window_ticks=2)
    for cam, expected in ((camera, True), (None, False)):
        engine = FeatureEngine(cfg, GROUND, FPS)
        step = engine.step(T + 5, Layers(density, {}, points, tracks=rows, camera=cam))
        assert ("stop_go" in step.tick.values) is expected
    assert step.tick.valid.get("stop_go") is None
    full = FeatureEngine(cfg, GROUND, FPS).step(
        T + 5, Layers(density, {}, points, tracks=rows, camera=camera))
    assert full.tick.valid["stop_go"][0, 0] and full.tick.values["stop_go"][0, 0] == 1.0


def test_bad_thresholds_are_refused():
    with pytest.raises(ValueError):
        StopGoConfig(stop_speed=0.5, move_speed=0.5)
