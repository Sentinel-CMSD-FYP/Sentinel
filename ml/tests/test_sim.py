"""The simulator's scenarios and layer export (CPU). The engine tests need ``ml[sim]``."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from sentinel_ml.sim import export as E
from sentinel_ml.sim.__main__ import plan
from sentinel_ml.sim.engine import Frame, simulate
from sentinel_ml.sim.scenarios import FAMILIES, HEIGHT, HELD_OUT, WIDTH, make
from sentinel_ml.tracking.tracker import TrackerConfig

ROOT = Path(__file__).resolve().parents[2]
TRACKER = TrackerConfig(**yaml.safe_load(
    (ROOT / "ml/configs/tracker_e2_candidate.yaml").read_text())["tracker"])
HAS_LIBRARY = importlib.util.find_spec("pysocialforce") is not None


def walkers(n_frames=80, speed=1.0):
    """Two people walking right at ``speed`` m/s."""
    start = np.array([[10.0, 10.0], [30.0, 20.0]])
    return [Frame(np.array([1, 2]), start + [speed * f / E.FPS, 0.0]) for f in range(n_frames)]


def validator():
    spec = importlib.util.spec_from_file_location("validate", ROOT / "docs/layers/validate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_ground_matches_the_virtual_camera():
    assert E.FRAME[0] * E.GSD == pytest.approx(WIDTH, abs=0.1)
    assert E.FRAME[1] * E.GSD == pytest.approx(HEIGHT, abs=0.1)
    assert E.ZONE_AREA_M2 == pytest.approx(45.6, abs=0.1)


@pytest.mark.parametrize("family", [*FAMILIES, *HELD_OUT])
def test_a_family_and_seed_fix_the_scenario(family):
    assert make(family, 7) == make(family, 7)
    assert make(family, 7) != make(family, 8)


def test_splits_never_share_runs_and_only_test_has_the_held_out_layout():
    cfg = yaml.safe_load((ROOT / "ml/configs/simulation.yaml").read_text())
    runs = {split: set(plan(cfg, split)) for split in cfg["splits"]}
    assert not runs["train"] & runs["val"] and not runs["val"] & runs["test"]
    assert {f for f, _ in runs["test"]} == {*FAMILIES, *HELD_OUT}
    assert {f for f, _ in runs["train"] | runs["val"]} == set(FAMILIES)
    cfg["splits"]["val"]["first_seed"] = cfg["splits"]["train"]["first_seed"]
    with pytest.raises(ValueError, match="share seeds"):
        plan(cfg, "val")


def test_clean_layers_hold_the_truth_and_pass_the_layer_checks(tmp_path):
    made = E.build(walkers(), "c1", TRACKER, seed=0, noise=None)
    E.write_clip(tmp_path, made, "c1", {})
    problems = validator().validate_clip_dir(tmp_path)
    assert len(problems) == 5 and not any(problems.values()), problems
    layers = made["layers"]
    assert list(layers["density"]["frames"]) == ["0", "25", "50", "75"]
    assert np.sum(layers["density"]["frames"]["0"]["density"]) == 2
    assert list(layers["flow"]["frames"]) == ["0", "25", "50"]  # frame 75's pair is beyond the end
    flow = layers["flow"]["frames"]["0"]
    assert np.max(flow["u"]) == pytest.approx(1.0) and np.allclose(flow["v"], 0)
    assert len(layers["points"]["frames"]) == 80
    assert {r[0] for r in layers["tracks"]["frames"]["79"]} == {1, 2}
    truth = json.loads((tmp_path / "truth.json").read_text())["frames"]
    assert list(truth) == ["5", "30", "55"]
    assert np.max(truth["5"]) == pytest.approx(1 / E.ZONE_AREA_M2, abs=1e-4)


def test_noise_changes_the_layers_but_never_the_truth():
    clean = E.build(walkers(), "c1", TRACKER, 0, None)
    noisy = E.build(walkers(), "c1", TRACKER, 0, E.Noise())
    assert clean["truth"] == noisy["truth"]
    assert clean["layers"]["points"] != noisy["layers"]["points"]
    assert E.build(walkers(), "c1", TRACKER, 0, E.Noise())["layers"] == noisy["layers"]


def test_point_noise_rates_are_near_the_drawn_values():
    rng = np.random.default_rng(0)
    noise = E.PointNoise(E.Noise(miss=(0.3, 0.3), false_share=(0.2, 0.2), jitter_px=(0, 0)), rng)
    ids, px = np.arange(300), rng.uniform(100, 900, (300, 2))
    sizes = np.array([len(noise(ids, px)) for _ in range(300)])
    assert sizes.mean() == pytest.approx(300 * 0.7 / 0.8, rel=0.05)


def test_people_outside_the_picture_are_not_seen():
    px, inside = E.to_pixels(np.array([[1.0, 1.0], [-1.0, 5.0], [120.0, 5.0]]))
    assert inside.tolist() == [True, False, False]
    assert E.zone_counts(np.array([[1.0, 1.0], [-1.0, 5.0]])).sum() == 1


@pytest.mark.skipif(not HAS_LIBRARY, reason="needs ml[sim] (pysocialforce)")
def test_engine_is_repeatable_and_people_walk_and_leave_no_ids_reused():
    scenario = make("counter_flow", 3)
    a, b = (list(simulate(scenario, 3, 2.0)) for _ in range(2))
    assert len(a) == 50 and np.allclose(a[-1].xy, b[-1].xy)
    assert all(len(set(f.ids.tolist())) == len(f.ids) for f in a)
    _, i, j = np.intersect1d(a[0].ids, a[-1].ids, return_indices=True)
    speed = np.linalg.norm(a[-1].xy[j] - a[0].xy[i], axis=1) / (49 / 25)
    assert 0.5 < np.median(speed) < 2.0


def test_critical_spacing_is_measured_only_in_critical_zones():
    # one zone is 6.75 m square; 250 people on a regular grid in it is 5.5 people/m2
    xs, ys = np.meshgrid(np.linspace(0.2, 6.5, 25), np.linspace(0.2, 6.5, 10))
    dense = np.column_stack([xs.ravel(), ys.ravel()])
    out = E.critical_spacings(dense, 5.0)
    assert len(out) == 1 and out[0] == pytest.approx(0.2625, abs=0.01)  # grid step in x
    assert E.critical_spacings(dense[:50], 5.0) == []  # 1.1 people/m2: not critical


def test_the_geometry_is_the_project_one():
    assert (E.ALTITUDE_M, E.HFOV_DEG) == (60.0, 84.0)


def test_contact_keeps_people_apart_and_leaves_far_people_alone():
    from sentinel_ml.sim.engine import MIN_SPACING_M, separate

    rng = np.random.default_rng(0)
    pos = rng.uniform(0, 3.0, (60, 2))  # 6.7 people/m2: many overlaps
    out = separate(pos)
    d = np.hypot(*(out[:, None] - out[None]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    assert d.min() > 0.9 * MIN_SPACING_M
    far = np.array([[0.0, 0.0], [5.0, 5.0]])
    assert np.allclose(separate(far), far)
    same = separate(np.array([[1.0, 1.0], [1.0, 1.0]]))
    assert np.hypot(*(same[0] - same[1])) == pytest.approx(MIN_SPACING_M)
