"""Score the baselines and the shipped rule on simulated runs (decision 0027, sections 5 to 7, 12).

Reads the noisy version of every run of a split from ``data/outputs/sim/<split>/``: the true
density per zone and tick (``truth.json``) gives the label, the density layer (Model A's noisy
zone counts, ``layers/density.json``) gives the input. Baselines (each tuned on validation only):

* B0 never alerts;
* B1 density: ``min(1, density / 5)`` at the tick;
* B2 extrapolation: B1 of the density ``horizon`` ticks ahead along the least squares trend of
  the last ``--trend-ticks`` ticks (scored from that many ticks on);
* the shipped rule (decision 0023): B1, threshold 1.0, persistence 3, not tuned.

Headline: **admissible runs** (median spacing in critical zones of at least 0.27 m, 0027 12.3);
the same on all runs is reported beside it. Intervals: 95 % bootstrap over runs. ``--split test``
is refused here: the test split is scored once by the frozen script, not by this one.

    python eval/sim_risk_eval.py --split val --out data/outputs/sim/val_baselines.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import risk_metrics as RM

ZONE_AREA_M2 = 45.6  # 60 m, 84 degrees, 120 px zones (decision 0027, 12.2); the run's truth.json has it
THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(15)]  # 0.30 to 1.00
PERSISTS = [1, 3, 5]


def load_run(folder: Path, critical: float, trend_ticks: int, p: RM.Protocol) -> dict:
    """One run: its ``Run`` for B0, B1 and B2 and the density per tick (people/m2)."""
    truth = json.loads((folder / "truth.json").read_text())
    area = float(truth["zone_area_m2"])
    dens = json.loads((folder / "layers" / "density.json").read_text())["frames"]
    keys_t = sorted(truth["frames"], key=int)
    ticks = [(k, str(int(k) - 5)) for k in keys_t if str(int(k) - 5) in dens]  # truth 5, 30 ...
    true = np.array([truth["frames"][k] for k, _ in ticks])
    seen = np.array([dens[d]["density"] for _, d in ticks]) / area  # people/m2, noisy
    crit = true >= critical
    b1 = RM.baseline_density(seen, critical)
    trend = np.zeros_like(seen)
    scored2 = np.zeros(seen.shape, bool)
    x = np.arange(trend_ticks) - (trend_ticks - 1) / 2
    for t in range(trend_ticks - 1, len(seen)):
        window = seen[t - trend_ticks + 1: t + 1]
        trend[t] = np.tensordot(x, window - window.mean(axis=0), axes=(0, 0)) / (x ** 2).sum()
        scored2[t] = True
    b2 = RM.baseline_extrapolation(seen, trend, critical, p)
    ones = np.ones(seen.shape, bool)
    return {"B0": RM.Run(crit, np.zeros(seen.shape), ones),
            "B1": RM.Run(crit, b1, ones), "B2": RM.Run(crit, b2, scored2)}


def score(runs: dict[str, list[RM.Run]], p: RM.Protocol, tune: bool) -> dict:
    out = {}
    for name, rs in runs.items():
        if not rs:
            out[name] = None
            continue
        if name == "B0" or name == "rule":
            point = {"threshold": 1.0, "persist": 3}
        elif tune:
            point = RM.choose_operating_point(rs, THRESHOLDS, PERSISTS, p)
        else:
            point = {"threshold": 1.0, "persist": 3}
        res = RM.evaluate(rs, point["threshold"], point["persist"], p)
        out[name] = {"threshold": point["threshold"], "persist": point["persist"], **res,
                     "ci95": RM.bootstrap(rs, point["threshold"], point["persist"], p)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True, choices=["pilot", "train", "val"])
    ap.add_argument("--sim-dir", type=Path, default=Path("data/outputs/sim"))
    ap.add_argument("--critical", type=float, default=5.0)
    ap.add_argument("--trend-ticks", type=int, default=5)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    p = RM.Protocol()
    split_dir = a.sim_dir / a.split
    manifest = json.loads((split_dir / "manifest.json").read_text())["runs"]
    loaded = [(r, load_run(split_dir / f"{r['run']}_noisy", a.critical, a.trend_ticks, p))
              for r in manifest]
    result = {"source": f"{split_dir}, noisy layers, critical {a.critical} /m2, protocol {p}",
              "runs": len(loaded)}
    for label, keep in (("admissible_runs", lambda r: r["admissible"]), ("all_runs", lambda r: True)):
        chosen = [(r, d) for r, d in loaded if keep(r)]
        per = {"B0": [d["B0"] for _, d in chosen], "B1": [d["B1"] for _, d in chosen],
               "B2": [d["B2"] for _, d in chosen], "rule": [d["B1"] for _, d in chosen]}
        events = sum(RM.count_run(d["B0"], np.zeros(d["B0"].critical.shape, bool), p)["events"]
                     for _, d in chosen)
        result[label] = {"n_runs": len(chosen), "events": events,
                         "judged": events >= 30, "methods": score(per, p, tune=a.split == "val")}
    text = json.dumps(result, indent=1)
    print(text if a.out is None else f"wrote {a.out}")
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
