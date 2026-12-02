"""Tier 2 metrics, baselines and the choice of operating point (decision 0027).

One ``Run`` is one simulation run (or clip): arrays of (ticks, rows, cols), ticks one risk tick
apart. ``critical`` is the ground truth (true density at or above the critical value), ``risk``
the score from 0 to 1, ``scored`` where the method gave a score. Flags are made from ``risk`` with
the same persistence rule as the pipeline, so an unscored zone is never flagged. Ratios without a
denominator are ``None`` ("n/a"), never 0 or 1.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sentinel_ml.risk import AlertPersistence


@dataclass(frozen=True)
class Protocol:
    """The fixed numbers of decision 0027 (also in ``eval/targets.yaml``)."""

    sustain: int = 3  # ticks a zone stays critical to make an event
    merge_gap: int = 3  # events closer than this many ticks are one
    horizon: int = 10  # ticks of warning that count
    tick_s: float = 1.0
    max_false_alarms_per_hour: float = 6.0

    def __post_init__(self) -> None:
        if min(self.sustain, self.merge_gap, self.horizon) < 1 or not self.tick_s > 0:
            raise ValueError("protocol values must be positive")


@dataclass(frozen=True)
class Run:
    critical: np.ndarray  # bool (ticks, rows, cols)
    risk: np.ndarray  # float, same shape
    scored: np.ndarray  # bool, same shape

    def __post_init__(self) -> None:
        shape = self.critical.shape
        if len(shape) != 3 or self.risk.shape != shape or self.scored.shape != shape:
            raise ValueError("critical, risk and scored must be (ticks, rows, cols) alike")
        if not np.isfinite(self.risk[self.scored.astype(bool)]).all():
            raise ValueError("a scored zone has a non-finite risk")


def segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """``(start, end)`` of every run of True in a 1-D array; ``end`` is exclusive."""
    padded = np.concatenate([[False], np.asarray(mask, bool), [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def events(critical: np.ndarray, p: Protocol) -> list[tuple[int, int]]:
    """Events of one zone: sustained critical runs, merged across gaps below ``merge_gap``."""
    out: list[tuple[int, int]] = []
    for start, end in segments(critical):
        if end - start < p.sustain:
            continue
        if out and int((~np.asarray(critical[out[-1][1]:start], bool)).sum()) < p.merge_gap:
            out[-1] = (out[-1][0], end)
        else:
            out.append((start, end))
    return out


def labels(critical: np.ndarray, p: Protocol) -> tuple[np.ndarray, np.ndarray]:
    """``(label, use)`` of every tick of one zone.

    ``label``: an event starts within the next ``horizon`` ticks. ``use`` is False where the zone
    is critical or inside an event (not early warning) and where the future is too short to know.
    """
    n = len(critical)
    label, use = np.zeros(n, bool), ~np.asarray(critical, bool)
    for start, end in events(critical, p):
        label[max(start - p.horizon, 0):start] = True
        use[start:end] = False
    use[max(n - p.horizon, 0):] &= label[max(n - p.horizon, 0):]
    return label, use


def flags_from(run: Run, threshold: float, persist: int) -> np.ndarray:
    """Boolean flags of a run, by the pipeline's persistence rule."""
    _, rows, cols = run.risk.shape
    alert = AlertPersistence(rows, cols, threshold, persist, every=1)
    return np.stack([alert.update(t, run.risk[t], run.scored[t])
                     for t in range(len(run.risk))])


def count_run(run: Run, flags: np.ndarray, p: Protocol) -> dict:
    """Event and alert counts of one run. All counts add up over runs."""
    n, rows, cols = run.critical.shape
    flags = np.asarray(flags, bool) & run.scored.astype(bool)
    c = dict.fromkeys(("events", "detected", "events_without_coverage", "true_alerts",
                       "false_alerts", "late_alerts", "unresolved_alerts"), 0)
    leads: list[float] = []
    for r in range(rows):
        for col in range(cols):
            critical = run.critical[:, r, col].astype(bool)
            found = events(critical, p)
            for start, _ in found:
                if start < p.horizon:  # too early in the run to have been warned about
                    continue
                window = slice(start - p.horizon, start)
                c["events"] += 1
                c["events_without_coverage"] += not run.scored[window, r, col].any()
                hits = np.flatnonzero(flags[window, r, col])
                if len(hits):
                    c["detected"] += 1
                    leads.append((p.horizon - int(hits[0])) * p.tick_s)
            for a, b in segments(flags[:, r, col]):
                if critical[a] or any(s <= a < e for s, e in found):
                    c["late_alerts"] += 1
                elif any(a < s <= a + p.horizon or (a < s and b > s - p.horizon)
                         for s, _ in found):
                    c["true_alerts"] += 1
                elif a + p.horizon >= n:  # the run ends before we could know
                    c["unresolved_alerts"] += 1
                else:
                    c["false_alerts"] += 1
    scored = run.scored.astype(bool)
    return {**c, "lead_times_s": leads, "scored_zone_ticks": int(scored.sum()),
            "zone_ticks": int(scored.size),
            "scored_hours": float(scored.any(axis=(1, 2)).sum()) * p.tick_s / 3600}


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def summarise(counts: Sequence[dict]) -> dict:
    """The metrics of decision 0027 over the counts of several runs."""
    total = {k: sum(c[k] for c in counts) for k in counts[0] if k != "lead_times_s"}
    leads = [x for c in counts for x in c["lead_times_s"]]
    recall = _ratio(total["detected"], total["events"])
    precision = _ratio(total["true_alerts"], total["true_alerts"] + total["false_alerts"])
    f1 = None
    if recall is not None and precision is not None:
        f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return {**total, "event_recall": recall, "alert_precision": precision, "event_f1": f1,
            "median_lead_time_s": float(np.median(leads)) if leads else None,
            "false_alarms_per_hour": _ratio(total["false_alerts"], total["scored_hours"]),
            "coverage": _ratio(total["scored_zone_ticks"], total["zone_ticks"])}


def average_precision(label: np.ndarray, score: np.ndarray) -> float | None:
    """Area under the precision-recall curve, step-wise, equal scores taken together."""
    label, score = np.asarray(label, bool), np.asarray(score, float)
    if not label.any():
        return None
    order = np.argsort(-score, kind="stable")
    label, score = label[order], score[order]
    last = np.append(score[1:] != score[:-1], True)  # the end of each group of equal scores
    tp = np.cumsum(label)[last]
    n = np.arange(1, len(label) + 1)[last]
    recall = tp / label.sum()
    return float(np.sum(np.diff(recall, prepend=0.0) * tp / n))


def auprc(runs: Sequence[Run], p: Protocol) -> float | None:
    """AUPRC of ``risk`` against the zone-tick label, over scored early-warning zone-ticks."""
    y, s = [], []
    for run in runs:
        for r in range(run.risk.shape[1]):
            for c in range(run.risk.shape[2]):
                label, use = labels(run.critical[:, r, c], p)
                use &= run.scored[:, r, c].astype(bool)
                y.append(label[use])
                s.append(run.risk[use, r, c])
    return average_precision(np.concatenate(y), np.concatenate(s))


def evaluate(runs: Sequence[Run], threshold: float, persist: int, p: Protocol) -> dict:
    if not runs:
        raise ValueError("no runs")
    counts = [count_run(run, flags_from(run, threshold, persist), p) for run in runs]
    return summarise(counts)


def bootstrap(runs: Sequence[Run], threshold: float, persist: int, p: Protocol,
              resamples: int = 1000, seed: int = 0) -> dict:
    """95 % intervals, resampling whole runs. ``None`` where a metric is never defined."""
    counts = [count_run(run, flags_from(run, threshold, persist), p) for run in runs]
    rng = np.random.default_rng(seed)
    keys = ("event_recall", "alert_precision", "event_f1", "median_lead_time_s",
            "false_alarms_per_hour")
    values: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(resamples):
        pick = rng.integers(0, len(counts), len(counts))
        result = summarise([counts[i] for i in pick])
        for k in keys:
            if result[k] is not None:
                values[k].append(result[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
            for k, v in values.items()}


def choose_operating_point(runs: Sequence[Run], thresholds: Sequence[float],
                           persists: Sequence[int], p: Protocol) -> dict:
    """On **validation** runs: highest recall within the false-alarm target, else highest F1."""
    results = [{"threshold": t, "persist": k, **evaluate(runs, t, k, p)}
               for t in thresholds for k in persists]
    def value(x: float | None) -> float:
        return -1.0 if x is None else x

    within = [r for r in results if r["false_alarms_per_hour"] is not None
              and r["false_alarms_per_hour"] <= p.max_false_alarms_per_hour]
    if within:
        best = max(within, key=lambda r: (value(r["event_recall"]), value(r["alert_precision"]),
                                          value(r["median_lead_time_s"])))
    else:
        best = max(results, key=lambda r: value(r["event_f1"]))
    return {**best, "meets_false_alarm_target": bool(within)}


def baseline_density(density: np.ndarray, critical_density: float) -> np.ndarray:
    """B1: today's density over the critical density, capped to 0 to 1."""
    return np.clip(density / critical_density, 0.0, 1.0)


def baseline_extrapolation(density: np.ndarray, trend: np.ndarray, critical_density: float,
                           p: Protocol) -> np.ndarray:
    """B2: the density ``horizon`` ticks ahead if the trend (per second) went on."""
    ahead = density + trend * p.horizon * p.tick_s
    return np.clip(ahead / critical_density, 0.0, 1.0)
