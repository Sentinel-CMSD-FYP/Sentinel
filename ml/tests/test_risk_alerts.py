"""The flag log made from a risk layer (CPU)."""

import pytest

from sentinel_ml.risk.alerts import alerts_from_layer, document


def sample(flags, risk=1.0, density=0.8, convergence=0.2):
    n = len(flags)
    return {"flag": [flags], "risk": [[risk] * n], "why_density": [[density] * n],
            "why_convergence": [[convergence] * n], "why_speed_mean": [[0.0] * n]}


def layer(frames):
    return {"layer": "risk", "clip_id": "c1", "max_age_frames": 25, "scorer": "rule",
            "geometry": "assumed", "frames": {str(k): v for k, v in frames.items()}}


def test_one_alert_per_run_of_flags_with_its_reasons():
    doc = layer({5: sample([0, 0]), 30: sample([1, 0], risk=0.9), 55: sample([1, 1]),
                 80: sample([0, 1])})
    first, second = alerts_from_layer(doc, 25.0)
    assert (first["zone"], first["start_frame"], first["end_frame"]) == ([0, 0], 30, 55)
    assert first["start_s"] == 1.2 and first["peak_risk"] == 1.0 and not first["open"]
    assert first["reasons"] == [{"feature": "density", "contribution": 0.8},
                                {"feature": "convergence", "contribution": 0.2}]
    assert (second["zone"], second["open"]) == ([0, 1], True)


def test_a_missing_tick_ends_an_alert():
    doc = layer({5: sample([1]), 55: sample([1])})
    assert [(a["start_frame"], a["open"]) for a in alerts_from_layer(doc, 25.0)] == [
        (5, False), (55, True)]


def test_no_flags_no_alerts_and_the_file_says_what_made_it():
    out = document(layer({5: sample([0])}), 25.0)
    assert out["alerts"] == [] and out["scorer"] == "rule" and out["geometry"] == "assumed"


def test_other_layers_are_refused():
    with pytest.raises(ValueError):
        alerts_from_layer({"layer": "density"}, 25.0)
