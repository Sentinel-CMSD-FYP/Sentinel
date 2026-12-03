"""eval/sim_risk_eval.py on one tiny synthetic run (CPU)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import risk_metrics as RM  # noqa: E402
import sim_risk_eval as S  # noqa: E402


def make_folder(tmp_path, truth_density, seen_count):
    """Ticks at frames 5, 30, ...: truth in people/m2, density layer counts at frames 0, 25, ..."""
    ticks = len(truth_density)
    truth = {"zone_area_m2": 45.6,
             "frames": {str(5 + 25 * i): np.full((9, 16), truth_density[i]).tolist()
                        for i in range(ticks)}}
    dens = {str(25 * i): {"density": np.full((9, 16), seen_count[i]).tolist()}
            for i in range(ticks)}
    (tmp_path / "layers").mkdir()
    (tmp_path / "truth.json").write_text(json.dumps(truth))
    (tmp_path / "layers" / "density.json").write_text(json.dumps({"frames": dens}))
    return tmp_path


def test_load_run_labels_from_truth_and_scores_from_the_noisy_layer(tmp_path):
    p = RM.Protocol()
    truth = [0.0] * 12 + [6.0] * 5
    seen = [0.0] * 12 + [228.0] * 5  # 228 / 45.6 = 5 people/m2
    run = S.load_run(make_folder(tmp_path, truth, seen), 5.0, 5, p)
    assert run["B1"].critical.shape == (17, 9, 16)
    assert run["B1"].critical[12:].all() and not run["B1"].critical[:12].any()
    assert run["B1"].risk[12, 0, 0] == pytest.approx(1.0)
    assert not run["B2"].scored[:4].any() and run["B2"].scored[4:].all()
    assert (run["B0"].risk == 0).all()
