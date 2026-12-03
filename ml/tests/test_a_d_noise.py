"""Helpers of eval/a_d_noise_measure.py on tiny synthetic data (CPU)."""

import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import a_d_noise_measure as M  # noqa: E402


def test_grid_counts_put_heads_in_the_right_cell_and_clip_the_edge():
    xy = np.array([[10.0, 10.0], [1919.0, 1079.0], [130.0, 10.0], [1920.0, 1080.0]])
    g = M.grid_counts(xy, (9, 16))
    assert g[0, 0] == 1 and g[8, 15] == 2 and g[0, 1] == 1 and g.sum() == 4


def test_gt_file_numbers_start_at_one():
    assert M.gt_path(Path("r"), 6, 0).name == "GT_img006001.mat"
    assert M.gt_path(Path("r"), 6, 25).name == "GT_img006026.mat"


def test_zone_error_scores_only_valid_zones_and_relative_error_only_with_enough_heads():
    pred = np.array([[6.0, 1.0], [0.0, 3.0]])
    gt = np.array([[5.0, 0.0], [0.0, 3.0]])
    valid = np.array([[1, 1], [1, 0]])
    e = M.zone_error(pred, valid, gt, min_gt=5)
    assert e["n_zones"] == 3 and e["abs"].tolist() == [1.0, 1.0, 0.0]
    assert e["ratio"].tolist() == [pytest.approx(1.2)]


def test_zone_run_on_a_small_layer(tmp_path, monkeypatch):
    folder = tmp_path / "clip_006" / "layers"
    folder.mkdir(parents=True)
    cell = {"valid": np.ones((9, 16), int).tolist(), "density": np.zeros((9, 16)).tolist()}
    (folder / "density.json").write_text(json.dumps({"frames": {"0": cell}}))
    monkeypatch.setattr(M, "load_gt", lambda p: (np.array([[10.0, 10.0]] * 5), np.arange(5)))
    args = Namespace(clips=[6], layers_dir=tmp_path, prefix="clip_", gt_root=Path("x"),
                     split="val", min_gt=5)
    out = M.run_zone(args)
    assert out["zones_scored"] == 144 and out["bias_pred_over_gt"] == 0.0
    assert out["mae_people_per_zone"] == pytest.approx(5 / 144)
