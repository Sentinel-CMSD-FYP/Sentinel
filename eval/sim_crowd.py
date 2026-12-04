"""Simulated crowds building up at doors (JuPedSim), for training Models G and F (decision 0043).

Each scenario: a room W x D m (multiples of 3 m), one or two doors in the far wall, people arriving
at the near wall in waves. Positions of every person at 5 Hz are saved as
``data/sim/jupedsim/sNNN.npz`` (``rec``: sample, id, x, y; ``meta``: the parameters as JSON).

    python eval/sim_crowd.py --n 240 --workers 24
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sim" / "jupedsim"
HZ, DT = 5, 0.01


def params(seed: int) -> dict:
    rng = np.random.default_rng(1000 + seed)
    w, d = (float(rng.choice([9, 12, 15, 18])) for _ in range(2))
    n_doors = 2 if rng.random() < 0.25 else 1
    widths = [float(rng.uniform(0.6, 2.4)) for _ in range(n_doors)]
    centres = sorted(float(x) for x in rng.uniform(1.5, w - 1.5, n_doors))
    if n_doors == 2 and centres[1] - centres[0] < sum(widths) / 2 + 1.0:
        n_doors, widths, centres = 1, widths[:1], centres[:1]
    waves = [{"start": float(rng.uniform(0, 120)), "length": float(rng.uniform(15, 80)),
              "rate": float(rng.uniform(0.5, 5.0))} for _ in range(rng.integers(1, 4))]
    return {"seed": seed, "width": w, "depth": d, "doors": [{"centre": c, "width": x} for c, x in zip(centres, widths, strict=True)],
            "waves": waves, "radius": float(rng.uniform(0.15, 0.20)), "duration": 300}


def simulate(seed: int) -> str:
    import jupedsim as jps
    from shapely import Polygon, union_all

    out = OUT / f"s{seed:03d}.npz"
    if out.exists():
        return f"{seed} cached"
    p = params(seed)
    w, d = p["width"], p["depth"]
    room = Polygon([(0, 0), (w, 0), (w, d), (0, d)])
    channels = [Polygon([(q["centre"] - q["width"] / 2, d - 0.01), (q["centre"] + q["width"] / 2, d - 0.01),
                         (q["centre"] + q["width"] / 2, d + 2), (q["centre"] - q["width"] / 2, d + 2)]) for q in p["doors"]]
    sim = jps.Simulation(model=jps.CollisionFreeSpeedModel(), geometry=union_all([room, *channels]), dt=DT)
    exits = [sim.add_exit_stage(Polygon([(q["centre"] - q["width"] / 2, d + 1.5), (q["centre"] + q["width"] / 2, d + 1.5),
                                         (q["centre"] + q["width"] / 2, d + 2), (q["centre"] - q["width"] / 2, d + 2)]))
             for q in p["doors"]]
    journeys = [sim.add_journey(jps.JourneyDescription([e])) for e in exits]
    rng = np.random.default_rng(seed)
    rec, steps_per_sample = [], round(1 / (HZ * DT))
    last_arrival = max(v["start"] + v["length"] for v in p["waves"])
    for s in range(p["duration"] * HZ):
        t = s / HZ
        rate = sum(v["rate"] for v in p["waves"] if v["start"] <= t < v["start"] + v["length"])
        for _ in range(rng.poisson(rate / HZ)):
            x = float(rng.uniform(0.3, w - 0.3))
            k = int(np.argmin([abs(q["centre"] - x) for q in p["doors"]]))  # nearest door
            try:
                sim.add_agent(jps.CollisionFreeSpeedModelAgentParameters(
                    journey_id=journeys[k], stage_id=exits[k], position=(x, float(rng.uniform(0.3, 1.2))),
                    radius=p["radius"], desired_speed=float(np.clip(rng.normal(1.3, 0.2), 0.6, 2.0))))
            except RuntimeError:  # the spawn spot is taken: this person does not come in
                continue
        for _ in range(steps_per_sample):
            sim.iterate()
        rec.extend((s + 1, a.id, *a.position) for a in sim.agents())
        if t > last_arrival + 5 and sim.agent_count() == 0:
            break
    np.savez_compressed(out, rec=np.array(rec, np.float32).reshape(-1, 4), meta=json.dumps(p))
    return f"{seed} {len(rec)} samples"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool:
        for msg in pool.imap_unordered(simulate, range(a.n)):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
