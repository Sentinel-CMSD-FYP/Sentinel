"""The proxy evaluation on small made-up clips with known answers (CPU, no models)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import risk_proxy as P  # noqa: E402

SIZE = (1920, 1080)
AREA = P.zone_area_m2(SIZE)


def zone_xy(r, c, k):
    """k points inside zone (r, c) of the 9 x 16 grid."""
    return [[c * 120 + 10 + i, r * 120 + 10, 0.9] for i in range(k)]


def make_clip(a_people, b_people, gt_people, name="clip_001", n_frames=300):
    """Every tick has ``a_people`` per zone from A for zone (0, 0), B and the annotation
    likewise; other zones are empty."""
    grid = np.zeros((P.ROWS, P.COLS))
    grid[0, 0] = a_people
    valid = np.ones((P.ROWS, P.COLS), int)
    density = {str(f): {"density": grid.tolist(), "valid": valid.tolist()}
               for f in range(0, n_frames, P.EVERY)}
    ticks = P.tick_frames(n_frames)
    points = {"released": {str(t): zone_xy(0, 0, b_people) for t in ticks}}
    gt = np.zeros((P.ROWS, P.COLS))
    gt[0, 0] = gt_people
    return {"clip_id": name, "n_frames": n_frames, "fps": 25.0, "frame_size": list(SIZE),
            "density": density, "points": points,
            "gt_counts": {str(t): gt.tolist() for t in ticks}}


def test_ticks_and_the_scored_window():
    clip = make_clip(10, 10, 10)
    assert P.tick_frames(300) == [5 + 25 * i for i in range(12)]
    _, scored, ticks = P.predict_clip(clip, "released", "a_only")
    # 12 ticks, a window of 3, and a trend that needs two ticks: nine scored ticks (0027 s9)
    assert len(ticks) == 12 and scored.any(axis=(1, 2)).sum() == 9
    assert not scored[:3].any() and scored[3:].all()


def test_binning_puts_each_head_in_one_zone():
    out = P.bin_points([[0, 0], [119.9, 119.9], [120, 0], [1919, 1079]], SIZE)
    assert out.sum() == 4 and out[0, 0] == 2 and out[0, 1] == 1 and out[8, 15] == 1
    assert P.bin_points([], SIZE).sum() == 0


def test_the_count_variants_follow_the_pipeline_rule():
    dense = make_clip(a_people=250, b_people=7, gt_people=250)  # A total above 200
    sparse = make_clip(a_people=30, b_people=7, gt_people=30)
    for clip, rule_count in ((dense, 250), (sparse, 7)):
        a, _, _ = P.predict_clip(clip, "released", "a_only")
        b, _, _ = P.predict_clip(clip, "released", "b_only")
        rule, _, _ = P.predict_clip(clip, "released", "a_or_b")
        assert a[-1, 0, 0] * AREA == pytest.approx(clip["density"]["275"]["density"][0][0])
        assert b[-1, 0, 0] * AREA == pytest.approx(7)
        assert rule[-1, 0, 0] * AREA == pytest.approx(rule_count)


def test_metrics_count_only_scored_zone_ticks():
    truth = np.zeros((4, 1, 2))
    truth[:, 0, 0] = 2.0
    pred = np.zeros((4, 1, 2))
    pred[:, 0, 0] = [2.0, 0.0, 0.0, 2.0]
    pred[:, 0, 1] = 2.0  # a false positive in the other zone
    scored = np.ones((4, 1, 2), bool)
    scored[0] = False  # the first tick is unscored: ignored whatever it says
    assert P.counts_at(truth, pred, scored, 1.0) == (1, 3, 2)
    r = P.prf(1, 3, 2)
    assert r["precision"] == pytest.approx(0.25) and r["recall"] == pytest.approx(1 / 3)
    assert P.prf(0, 0, 0)["f1"] == 0.0


def test_the_proxy_level_comes_from_annotations_and_rounds_to_a_step():
    truth = np.zeros((10, 1, 20))
    truth[:, 0, :] = np.linspace(0, 1.0, 20)
    level = P.proxy_level([truth], [np.ones_like(truth, bool)])
    assert level == pytest.approx(round(float(np.quantile(truth, 0.95)) / 0.05) * 0.05)
    assert level == round(level, 2)  # no float noise in the frozen file
    with pytest.raises(ValueError):
        P.proxy_level([truth], [np.zeros_like(truth, bool)])


def write_split(out, split, clips):
    (out / f"{split}_samples.json").write_text(json.dumps({"split": split, "clips": clips}))


def split_clips(prefix):
    """Four clips; the crowd in zone (0, 0) is 20 to 80 people (0.4 to 1.8 per m2)."""
    return [make_clip(n, n, n, f"{prefix}{i}") for i, n in enumerate((20, 40, 60, 80))]


def test_val_freezes_a_config_and_test_is_scored_once(tmp_path):
    write_split(tmp_path, "val", split_clips("v"))
    write_split(tmp_path, "test", split_clips("t"))
    val = P.val_stage(tmp_path)
    frozen = json.loads((tmp_path / "frozen.json").read_text())
    assert frozen["level_per_m2"] == val["proxy_level_per_m2"] > 0
    assert frozen["count_source"] in P.VARIANTS and frozen["checkpoint"] == "released"
    assert val["positives_at_real_critical"] == 0  # nothing reaches 5 per m2 here
    # counts are exact in this made-up set, so the proxy is perfect
    assert val["best"]["f1"] == pytest.approx(1.0)
    result = P.test_stage(tmp_path)
    assert result["f1"] == pytest.approx(1.0) and result["frozen"] == frozen
    assert 0 <= result["f1_ci95"][0] <= result["f1_ci95"][1] <= 1
    assert result["coverage"] == pytest.approx(9 / 12)
    with pytest.raises(SystemExit, match="scored once"):
        P.test_stage(tmp_path)


def test_test_needs_a_frozen_config_and_its_samples(tmp_path):
    write_split(tmp_path, "test", split_clips("t"))
    with pytest.raises(SystemExit, match="frozen.json is missing"):
        P.test_stage(tmp_path)
    with pytest.raises(SystemExit, match="extract stage"):
        P.val_stage(tmp_path)


def test_a_wrong_count_source_costs_f1():
    # B sees almost nobody where A and the annotation agree on a big crowd: B only misses it
    clip = make_clip(a_people=300, b_people=2, gt_people=300)
    level = 1.0
    good = P.score_set([clip, clip], "released", "a_or_b", level)
    bad = P.score_set([clip, clip], "released", "b_only", level)
    assert good["f1"] == pytest.approx(1.0)
    assert bad["recall"] == 0.0 and bad["f1"] == 0.0


def test_disagreement_table_says_who_the_annotation_sides_with():
    import ab_disagreement as AB

    # A sees 6 people in zone (0, 0), B sees none, the annotation says 0: A overcounts
    clip = make_clip(a_people=6, b_people=0, gt_people=0)
    a, b, g = AB.zone_arrays([clip], "released")
    row = next(r for r in AB.disagreement_table(a, b, g) if r["a_min"] == 5
               and r["b_max_share"] == 0.1)
    assert row["zone_ticks"] == 12 and row["mae_a"] == pytest.approx(6.0) and row["mae_b"] == 0.0
    quiet = next(r for r in AB.disagreement_table(a, b, g) if r["a_min"] == 12)
    assert quiet["zone_ticks"] == 0 and quiet["mae_a"] is None


def test_disagreement_analysis_refuses_test_samples(tmp_path, monkeypatch):
    import ab_disagreement as AB

    write_split(tmp_path, "test", [make_clip(1, 1, 1)])
    (tmp_path / "test_samples.json").write_text(json.dumps(
        {"split": "test", "clips": [make_clip(1, 1, 1)]}))
    monkeypatch.setattr(sys, "argv", ["x", "--samples", str(tmp_path / "test_samples.json"),
                                      "--out", str(tmp_path / "o.json")])
    with pytest.raises(SystemExit, match="val only"):
        AB.main()
