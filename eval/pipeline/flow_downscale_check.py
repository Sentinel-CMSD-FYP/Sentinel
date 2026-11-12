"""Does running live flow on a smaller frame cost accuracy? (sprint task m3)

Runs ``eval/optical_flow_farneback/flow_vs_heads.evaluate`` (flow against annotated head motion)
on every sequence of a DroneCrowd split, for each downscale x window size, and pools the head
displacements of all sequences per setting. Validation split only: the setting chosen here is
then frozen for test. Nothing in ``sentinel_ml.flow`` is changed.

    python eval/pipeline/flow_downscale_check.py /srv/sentinel/datasets/dronecrowd/val_data/val_data \\
        --downscale 0.25 0.35 0.5 --winsize 5 9 15 --gap 5 --out runs/m3/flow_downscale_val.json

Pooled metrics (heads moving at least ``move_thresh`` px over the gap):
  epe_mov   mean end point error, px over the gap (lower is better)
  zero_mov  the same for predicting no motion (the baseline to beat)
  skill     1 - epe_mov / zero_mov (0 = no better than zero flow, 1 = perfect)
  slope     size ratio predicted/true, pooled approximately from per sequence slopes
            (1 = right size, < 1 = too small)
  ms        median time of one flow call on this machine (CPU, OpenCV)
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "eval" / "optical_flow_farneback"))
import flow_vs_heads as fvh
from sentinel_ml.flow.farneback import FarnebackConfig
from sentinel_ml.flow.layer import load_flow_config


def sequences(root: Path) -> list[str]:
    return sorted({p.name[3:6] for p in (root / "images").glob("img*.jpg")})


def run_setting(root: Path, seqs: list[str], cfg: FarnebackConfig, gap: int, pairs: int,
                radius: float, move_thresh: float) -> dict:
    """Pool per-head errors of every sequence (``evaluate`` reports means, so weight by n)."""
    n_mov = epe_sum = zero_sum = 0.0
    slope_num = slope_den = 0.0
    ms, per_seq = [], {}
    for seq in seqs:
        n_frames = len(list((root / "images").glob(f"img{seq}*.jpg")))
        if n_frames <= gap:
            continue
        starts = sorted({int(s) for s in np.linspace(1, n_frames - gap, pairs)})
        r = fvh.evaluate(root, seq, cfg, gap, starts, radius, move_thresh,
                         np.random.default_rng(0), stabilise=True)
        per_seq[seq] = {k: round(v, 3) for k, v in r.items()}
        ms.append(r["ms"])
        m = r["n_mov"]
        if m:
            n_mov += m
            epe_sum += r["epe_mov"] * m
            zero_sum += r["zero_epe_mov"] * m
            if np.isfinite(r["slope"]):  # weight by moving heads, approx. pooled slope
                slope_num += r["slope"] * r["zero_epe_mov"] ** 2 * m
                slope_den += r["zero_epe_mov"] ** 2 * m
    epe = epe_sum / n_mov if n_mov else float("nan")
    zero = zero_sum / n_mov if n_mov else float("nan")
    return {"n_mov": int(n_mov), "epe_mov": epe, "zero_mov": zero,
            "skill": 1 - epe / zero if n_mov else float("nan"),
            "slope": slope_num / slope_den if slope_den else float("nan"),
            "ms": float(np.median(ms)) if ms else float("nan"), "per_seq": per_seq}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path, help="split folder holding images/ and ground_truth/")
    ap.add_argument("--downscale", type=float, nargs="+", default=[0.25, 0.35, 0.5])
    ap.add_argument("--winsize", type=int, nargs="+", default=[9])
    ap.add_argument("--gap", type=int, default=5, help="frames per pair (flow layer uses 5)")
    ap.add_argument("--pairs", type=int, default=20, help="pairs per sequence (fewer if short)")
    ap.add_argument("--radius", type=float, default=6.0)
    ap.add_argument("--move-thresh", type=float, default=2.0)
    ap.add_argument("--config", type=Path, default=REPO / "ml/configs/flow_layer.yaml")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    _, base = load_flow_config(a.config)  # the live layer's Farneback settings
    seqs = sequences(a.root)
    print(f"{a.root}: {len(seqs)} sequences, gap {a.gap}, moving >= {a.move_thresh:g} px, "
          f"camera motion removed")
    print(f"{'scale':>5} {'win':>3} {'moving':>7} {'epe_m':>6} {'zero_m':>6} {'skill':>6} "
          f"{'slope':>5} {'ms':>5}")
    rows, t0 = [], time.time()
    for s in a.downscale:
        for w in a.winsize:
            cfg = replace(base, downscale=s, params=replace(base.params, winsize=w))
            r = run_setting(a.root, seqs, cfg, a.gap, a.pairs, a.radius, a.move_thresh)
            rows.append({"downscale": s, "winsize": w, **r})
            print(f"{s:>5g} {w:>3} {r['n_mov']:>7} {r['epe_mov']:>6.2f} {r['zero_mov']:>6.2f} "
                  f"{r['skill']:>6.3f} {r['slope']:>5.2f} {r['ms']:>5.0f}")
    print(f"done in {time.time() - t0:.0f} s")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        meta = {"root": str(a.root), "gap": a.gap, "pairs": a.pairs, "radius": a.radius,
                "move_thresh": a.move_thresh, "stabilise": True, "machine": platform.node(),
                "cpu": platform.processor() or platform.machine(), "config": str(a.config)}
        a.out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
