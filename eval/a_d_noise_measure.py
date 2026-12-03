"""Measure Model A's error per zone and Model D's speed accuracy against DroneCrowd annotations.

Both read layers the pipeline wrote (``layers/density.json``, ``layers/flow.json``) for clips with
annotations, so the layers are produced first (an [AHMED] step on the machine that runs A and D).

* ``zone``: A's people per zone (9 x 16 grid, 120 px) against the annotated heads in the zone at the
  same frame. Reports, over valid zones: mean absolute error (people per zone), and for zones with
  at least ``--min-gt`` annotated heads the SD of the relative error and the bias (mean of
  prediction / annotation). Zones with fewer heads have no relative error.
* ``speed``: D's mean speed per flow cell (6 x 10 grid, px per frame) against the mean speed of the
  annotated people in the cell (displacement of the same person id over ``--gap`` frames, divided
  by the gap). Reports the median of D / annotated speed ("recovered") and the SD of the residual.
  D averages over all pixels of the cell, still ground included; the annotation averages over
  people, so a ratio below 1 is expected.

Units: people per zone; px per frame. Coordinates (x, y) = (column, row), original frame pixels.

    python eval/a_d_noise_measure.py zone --layers-dir <dir with <clip>/layers> --clips 6,47 \
        --gt-root <.../train_data/ground_truth> --split val --out data/outputs/ad_noise/zone_val.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.io as sio

FRAME = (1920, 1080)


def load_gt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """One ``GT_img*.mat``: ((N, 2) x, y px, (N,) ids)."""
    loc = np.asarray(sio.loadmat(str(path))["image_info"][0, 0][0, 0]["location"], float)
    loc = loc.reshape(-1, 3)
    return loc[:, :2], loc[:, 2].astype(int)


def grid_counts(xy: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Heads per cell of a ``shape`` (rows, cols) grid over the frame."""
    out = np.zeros(shape)
    if len(xy):
        rows = np.clip((xy[:, 1] * shape[0] // FRAME[1]).astype(int), 0, shape[0] - 1)
        cols = np.clip((xy[:, 0] * shape[1] // FRAME[0]).astype(int), 0, shape[1] - 1)
        np.add.at(out, (rows, cols), 1)
    return out


def gt_path(root: Path, clip: int, frame: int) -> Path:
    """GT file of 0-based layer frame ``frame`` (file numbers start at 1)."""
    return root / f"GT_img{clip:03d}{frame + 1:03d}.mat"


def zone_error(pred: np.ndarray, valid: np.ndarray, gt: np.ndarray, min_gt: int) -> dict:
    """Errors of one frame: arrays of absolute error and of prediction / annotation."""
    ok = valid.astype(bool)
    big = ok & (gt >= min_gt)
    return {"abs": np.abs(pred - gt)[ok], "ratio": (pred[big] / gt[big]), "n_zones": int(ok.sum())}


def run_zone(args: argparse.Namespace) -> dict:
    abs_all, ratio_all, n = [], [], 0
    per_clip: list[dict] = []
    for clip in args.clips:
        layer = json.loads((args.layers_dir / f"{args.prefix}{clip:03d}" / "layers"
                            / "density.json").read_text())
        ratios = []
        for key, cell in layer["frames"].items():
            xy, _ = load_gt(gt_path(args.gt_root, clip, int(key)))
            e = zone_error(np.array(cell["density"]), np.array(cell["valid"]),
                           grid_counts(xy, (9, 16)), args.min_gt)
            abs_all.append(e["abs"])
            ratios.append(e["ratio"])
            n += e["n_zones"]
        r = np.concatenate(ratios)
        ratio_all.append(r)
        if len(r):
            per_clip.append({"clip": clip, "zones": len(r), "bias": float(r.mean()),
                             "sd": float(r.std())})
    a, r = np.concatenate(abs_all), np.concatenate(ratio_all)
    return {"source": f"{args.split} clips {args.clips}, layers in {args.layers_dir}",
            "zones_scored": n, "mae_people_per_zone": float(a.mean()),
            "zones_with_at_least_min_gt": len(r), "min_gt": args.min_gt,
            "bias_pred_over_gt": float(r.mean()) if len(r) else None,
            "relative_error_sd": float(r.std()) if len(r) else None,
            "per_clip": per_clip}


def run_speed(args: argparse.Namespace) -> dict:
    ratios, gts, preds = [], [], []
    per_clip: list[dict] = []
    for clip in args.clips:
        layer = json.loads((args.layers_dir / f"{args.prefix}{clip:03d}" / "layers"
                            / "flow.json").read_text())
        mine: list[float] = []
        for key, cell in layer["frames"].items():
            f = int(key)
            a_xy, a_id = load_gt(gt_path(args.gt_root, clip, f))
            b_xy, b_id = load_gt(gt_path(args.gt_root, clip, f + args.gap))
            _, i, j = np.intersect1d(a_id, b_id, return_indices=True)
            if not len(i):
                continue
            speed = np.hypot(*(b_xy[j] - a_xy[i]).T) / args.gap
            rows = np.clip((a_xy[i, 1] * 6 // FRAME[1]).astype(int), 0, 5)
            cols = np.clip((a_xy[i, 0] * 10 // FRAME[0]).astype(int), 0, 9)
            pred, valid = np.array(cell["speed"]), np.array(cell["valid"]).astype(bool)
            for r in range(6):
                for c in range(10):
                    here = (rows == r) & (cols == c)
                    if here.sum() >= args.min_people and valid[r, c] and speed[here].mean() > 0.2:
                        g = float(speed[here].mean())
                        mine.append(pred[r, c] / g)
                        gts.append(g)
                        preds.append(float(pred[r, c]))
        ratios += mine
        if mine:
            per_clip.append({"clip": clip, "cells": len(mine), "median_ratio": float(np.median(mine))})
    if not ratios:
        return {"cells_scored": 0}
    k = float(np.median(ratios))
    resid = np.array(preds) - k * np.array(gts)
    return {"source": f"{args.split} clips {args.clips}, layers in {args.layers_dir}",
            "cells_scored": len(ratios), "gap_frames": args.gap, "min_people": args.min_people,
            "speed_recovered_median": k,
            "speed_recovered_p25_p75": [float(np.percentile(ratios, 25)),
                                        float(np.percentile(ratios, 75))],
            "residual_sd_after_scaling_px_per_frame": float(resid.std()),
            "residual_sd_raw_px_per_frame": float(np.std(np.array(preds) - np.array(gts))),
            "per_clip": per_clip}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["zone", "speed"])
    ap.add_argument("--layers-dir", type=Path, required=True)
    ap.add_argument("--prefix", default="clip_", help="folder name = prefix + 3 digit clip number")
    ap.add_argument("--clips", required=True, help="clip numbers, comma separated")
    ap.add_argument("--gt-root", type=Path, required=True)
    ap.add_argument("--split", default="val", help="label only; use val, never test, to tune")
    ap.add_argument("--min-gt", type=int, default=5)
    ap.add_argument("--gap", type=int, default=5)
    ap.add_argument("--min-people", type=int, default=3)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    a.clips = [int(x) for x in a.clips.split(",")]
    result = run_zone(a) if a.what == "zone" else run_speed(a)
    text = json.dumps(result, indent=1)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)


if __name__ == "__main__":
    main()
