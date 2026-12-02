"""Tier 2 metrics on tiny hand-made runs with known answers (CPU)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import risk_metrics as M  # noqa: E402

P = M.Protocol(horizon=4, tick_s=1.0)


def series(n, *spans):
    out = np.zeros(n, bool)
    for a, b in spans:
        out[a:b] = True
    return out


def run(critical, risk=None, scored=None):
    """A one-zone run from 1-D arrays."""
    n = len(critical)
    risk = np.zeros(n) if risk is None else np.asarray(risk, float)
    scored = np.ones(n, bool) if scored is None else scored
    return M.Run(critical.reshape(n, 1, 1), risk.reshape(n, 1, 1), scored.reshape(n, 1, 1))


def counts(critical, flags, scored=None):
    r = run(critical, scored=scored)
    return M.count_run(r, flags.reshape(len(flags), 1, 1), P)


def test_events_need_a_sustained_run_and_close_runs_merge():
    assert M.events(series(20, (5, 7)), P) == []
    assert M.events(series(20, (5, 8)), P) == [(5, 8)]
    assert M.events(series(20, (3, 6), (8, 11)), P) == [(3, 11)]      # gap of 2
    assert M.events(series(20, (3, 6), (9, 12)), P) == [(3, 6), (9, 12)]  # gap of 3


def test_labels_look_forward_and_skip_critical_and_unknown_ticks():
    label, use = M.labels(series(20, (10, 13)), P)
    assert np.flatnonzero(label).tolist() == [6, 7, 8, 9]
    assert not use[10:13].any() and use[:10].all() and use[13:16].all()
    assert not use[16:].any()  # nobody knows what comes after the run


def test_an_early_flag_detects_the_event_with_its_lead_time():
    c = counts(series(20, (10, 13)), series(20, (7, 9)))
    assert (c["events"], c["detected"], c["true_alerts"], c["false_alerts"]) == (1, 1, 1, 0)
    assert c["lead_times_s"] == [3.0]


def test_too_early_is_false_and_at_onset_is_late():
    c = counts(series(30, (20, 23)), series(30, (2, 4), (20, 22)))
    assert (c["detected"], c["false_alerts"], c["late_alerts"], c["true_alerts"]) == (0, 1, 1, 0)


def test_a_long_alert_that_reaches_the_warning_range_is_true():
    c = counts(series(30, (20, 23)), series(30, (10, 18)))
    assert (c["detected"], c["true_alerts"], c["false_alerts"]) == (1, 1, 0)
    assert c["lead_times_s"] == [4.0]


def test_alert_near_the_end_without_an_event_is_unresolved():
    c = counts(series(20), series(20, (18, 20)))
    assert (c["unresolved_alerts"], c["false_alerts"]) == (1, 0)


def test_unscored_zones_cannot_detect_and_are_counted():
    scored = ~series(20, (6, 10))
    c = counts(series(20, (10, 13)), series(20, (7, 9)), scored)
    assert (c["events"], c["detected"], c["events_without_coverage"]) == (1, 0, 1)


def test_events_too_early_to_be_warned_about_are_left_out():
    assert counts(series(20, (2, 6)), series(20))["events"] == 0


def test_ratios_without_a_denominator_are_not_available():
    result = M.evaluate([run(series(20))], 0.5, 1, P)
    assert result["event_recall"] is None and result["alert_precision"] is None
    assert result["event_f1"] is None and result["median_lead_time_s"] is None
    assert result["false_alarms_per_hour"] == 0.0 and result["coverage"] == 1.0


def test_average_precision_known_values():
    assert M.average_precision([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert M.average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx(5 / 6)
    assert M.average_precision([1, 0, 0, 0], [0.5] * 4) == pytest.approx(0.25)  # all tied
    assert M.average_precision([0, 0], [0.1, 0.2]) is None


def test_operating_point_respects_the_false_alarm_target():
    critical = series(7200, (100, 103))
    risk = np.zeros(7200)
    risk[97:100] = 0.6                       # the real warning
    for t in range(500, 7000, 100):
        risk[t] = 0.3                        # many weak false peaks
    best = M.choose_operating_point([run(critical, risk)], [0.2, 0.5], [1], P)
    assert best["threshold"] == 0.5 and best["meets_false_alarm_target"]
    assert best["event_recall"] == 1.0 and best["false_alerts"] == 0


def test_bootstrap_is_over_runs_and_repeatable():
    good = run(series(20, (10, 13)), np.where(series(20, (7, 9)), 1.0, 0.0))
    bad = run(series(20, (10, 13)))
    a = M.bootstrap([good, bad], 0.5, 1, P, resamples=50)
    assert a == M.bootstrap([good, bad], 0.5, 1, P, resamples=50)
    assert a["event_recall"] == [0.0, 1.0]


def test_baselines():
    d, t = np.array([2.0, 4.0]), np.array([0.5, 1.0])
    assert M.baseline_density(d, 5.0).tolist() == [0.4, 0.8]
    assert M.baseline_extrapolation(d, t, 5.0, P).tolist() == [0.8, 1.0]


def test_protocol_matches_the_targets_file():
    import yaml

    doc = yaml.safe_load((Path(M.__file__).parent / "targets.yaml").read_text())["tier2"]
    p = M.Protocol()
    assert (p.sustain, p.horizon) == (doc["label"]["sustain_ticks"], doc["label"]["horizon_ticks"])
    assert p.max_false_alarms_per_hour == doc["false_alarms_per_stream_hour_max"]
