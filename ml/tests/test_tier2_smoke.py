"""The checks of eval/pipeline/tier2_smoke.py on made-up risk layers (CPU)."""

import sys
from pathlib import Path

import numpy as np

from sentinel_ml.risk.module import FIELDS

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "pipeline"))
from tier2_smoke import check_risk  # noqa: E402


def layer(valid=1, risk=0.5, flag=0, ticks=(5, 30)):
    sample = {name: [[0.0]] for name in FIELDS}
    sample.update(valid=[[valid]], risk=[[risk]], flag=[[flag]])
    return {"grid": {"rows": 1, "cols": 1}, "max_age_frames": 25,
            "frames": {str(t): dict(sample) for t in ticks}}


def test_a_good_layer_has_no_problems():
    assert check_risk(layer(), 55) == []


def test_each_defect_is_reported():
    assert "ever scored" in check_risk(layer(valid=0), 55)[-1]
    assert "outside" in check_risk(layer(risk=1.5), 55)[0]
    assert "unscored zone is flagged" in check_risk(layer(valid=0, flag=1), 55)[0]
    assert "ticks are" in check_risk(layer(ticks=(5,)), 55)[0]
    assert "finite" in check_risk(layer(risk=np.nan), 55)[0]
    broken = layer()
    del broken["frames"]["5"]["flag"]
    assert "fields" in check_risk(broken, 55)[0]
