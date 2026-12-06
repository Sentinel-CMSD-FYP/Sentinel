"""Summarise a simulator pilot for the critical-density decision (decision 0027, section 12.3, 12.5).

Per scenario family: runs, runs that reach the critical density, events (definition of 0027
section 2, ``eval/risk_metrics.events``) at 5 and at 4 people/m2, events of admissible runs only
(median nearest-neighbour spacing in critical zones at or above 0.27 m), and the median spacing.
Then the number of runs a split needs for 30 admissible events with a 1.5 margin.

    python eval/sim_pilot_report.py --split-dir data/outputs/sim/pilot --out data/outputs/sim/pilot_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from risk_metrics import Protocol, events


def run_events(truth: Path, critical: float, p: Protocol) -> int:
    """Events of one run at ``critical`` people/m2, over all zones, counting only events that
    start at least ``p.horizon`` ticks after the first tick (the others cannot be warned)."""
    frames = json.loads(truth.read_text())["frames"]
    cube = np.array([frames[k] for k in sorted(frames, key=int)]) >= critical  # ticks, rows, cols
    n = 0
    for r in range(cube.shape[1]):
        for c in range(cube.shape[2]):
            n += sum(1 for start, _ in events(cube[:, r, c], p) if start >= p.horizon)
    return n


def report(split_dir: Path, margin: float, target: int) -> dict:
    p = Protocol()
    runs = json.loads((split_dir / "manifest.json").read_text())["runs"]
    fams: dict[str, dict] = {}
    for r in runs:
        truth = split_dir / f"{r['run']}_noisy" / "truth.json"
        e5, e4 = run_events(truth, 5.0, p), run_events(truth, 4.0, p)
        f = fams.setdefault(r["family"], {"runs": 0, "reach_5": 0, "events_5": 0, "events_4": 0,
                                          "events_5_admissible": 0, "admissible_runs": 0,
                                          "spacing_m": []})
        f["runs"] += 1
        f["reach_5"] += r["max_density"] >= 5.0
        f["events_5"] += e5
        f["events_4"] += e4
        if r["critical_spacing_m"] is not None:
            f["spacing_m"].append(r["critical_spacing_m"])
        if r["admissible"]:
            f["admissible_runs"] += 1
            f["events_5_admissible"] += e5
    for f in fams.values():
        sp = f.pop("spacing_m")
        f["median_spacing_m_over_runs_reaching_5"] = float(np.median(sp)) if sp else None
    total_runs = sum(f["runs"] for f in fams.values())
    adm = sum(f["events_5_admissible"] for f in fams.values())
    per_run = adm / total_runs if total_runs else 0.0
    return {"source": f"{split_dir} ({total_runs} pilot runs, seeds 9000+; not used for results)",
            "families": fams, "admissible_events_per_run_all_families": per_run,
            "runs_needed_for_target": (math.ceil(target * margin / per_run) if per_run else None),
            "target_events": target, "margin": margin}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split-dir", type=Path, required=True)
    ap.add_argument("--target", type=int, default=30)
    ap.add_argument("--margin", type=float, default=1.5)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    text = json.dumps(report(a.split_dir, a.margin, a.target), indent=1)
    print(text)
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
