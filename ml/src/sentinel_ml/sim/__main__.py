"""Make simulated clips: one folder per run and version (decision 0040).

    python -m sentinel_ml.sim --config ml/configs/simulation.yaml --split pilot --workers 8

Test runs are made only with ``--allow-test``: the protocol says they are generated once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from sentinel_ml.tracking.tracker import TrackerConfig

from . import export
from .engine import simulate
from .scenarios import FAMILIES, HELD_OUT, make

REPO = Path(__file__).resolve().parents[4]


def plan(cfg: dict, split: str) -> list[tuple[str, int]]:
    """The (family, seed) pairs of a split; no pair is in two splits."""
    ranges = {name: range(s["first_seed"], s["first_seed"] + s["runs_per_family"])
              for name, s in cfg["splits"].items()}
    names = list(ranges)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if set(ranges[a]) & set(ranges[b]):
                raise ValueError(f"splits {a} and {b} share seeds")
    runs = [(f, seed) for f in FAMILIES for seed in ranges[split]]
    if split == "test":  # the held-out layout has its own, smaller number of runs
        n = cfg["splits"]["test"].get("held_out_runs", cfg["splits"]["test"]["runs_per_family"])
        runs += [(f, seed) for f in HELD_OUT for seed in list(ranges[split])[:n]]
    return runs


def one(job: tuple) -> dict:
    cfg, split, family, seed, out = job
    run_id = f"{family}_{seed:05d}"
    tracker = TrackerConfig(**yaml.safe_load(
        (REPO / cfg["tracker_config"]).read_text())["tracker"])
    frames = list(simulate(make(family, seed), seed, cfg["seconds"]))
    summary = {"run": run_id, "split": split, "family": family, "seed": seed}
    for version, noise in (("clean", None), ("noisy", export.Noise())):
        clip_id = f"{run_id}_{version}"
        made = export.build(frames, clip_id, tracker, seed, noise)
        folder = Path(out) / split / clip_id
        export.write_clip(folder, made, clip_id, {**summary, "version": version})
        summary[f"sha256_{version}"] = hashlib.sha256(b"".join(
            p.read_bytes() for p in sorted(folder.rglob("*.json")))).hexdigest()
    density = [v for rows in made["truth"]["frames"].values() for row in rows for v in row]
    sp = made["spacing"]
    summary |= {"max_density": max(density), "people_max": max(len(f.ids) for f in frames),
                "critical_zone_ticks": len(sp),
                "critical_spacing_m": float(np.median(sp)) if sp else None,
                "admissible": bool(sp) and float(np.median(sp)) >= export.MIN_ADMISSIBLE_SPACING_M}
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="only the first N runs (for a quick check)")
    p.add_argument("--allow-test", action="store_true")
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    if a.split == "test" and not a.allow_test:
        raise SystemExit("test runs are generated once: pass --allow-test when the team agrees")
    jobs = [(cfg, a.split, f, s, cfg["out_dir"]) for f, s in plan(cfg, a.split)][: a.limit]
    manifest = Path(cfg["out_dir"]) / a.split / "manifest.json"
    if manifest.exists():
        raise SystemExit(f"{manifest} exists: remove the split folder to make it again")
    os.environ["NUMBA_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    runs = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(one, jobs):
            print(f"{r['run']}: people up to {r['people_max']}, densest zone "
                  f"{r['max_density']:.2f} /m2", flush=True)
            runs.append(r)
    manifest.write_text(json.dumps({"config": cfg, "runs": runs}, indent=1) + "\n")
    print(f"wrote {manifest} ({len(runs)} runs)")


if __name__ == "__main__":
    main()
