"""Measure Model B's error pattern on DroneCrowd val, for the Tier 2 noise model (decision 0027).

Per frame, B's points are matched one-to-one to the annotated heads within ``--radius`` px
(``eval/point_metrics.match_points``). From the matches and the dataset person ids it reports:

* miss rate (1 - recall) and false share (1 - precision), pooled and per clip (min / max);
* position jitter: SD of the offset (x, y) of matched points from the annotated head, px;
* miss runs: for every annotated person, the lengths (frames) of consecutive frames in which
  that person is missed, and the share of persons-frames missed in a run of each length;
* false-point persistence: lengths of runs of false points (a false point is "the same" in the
  next frame if one lies within ``--radius`` px of it).

Units: pixels and frames (25 fps). Coordinates: (x, y) = (column, row), original frame pixels.
Val clips only (``data/manifests/dronecrowd_split.json``); test is never read.

    python eval/b_noise_measure.py --points-dir data/outputs/points/val \
        --gt-root /srv/sentinel/datasets/dronecrowd/train_data-002/train_data/ground_truth \
        --thr 0.22 --out data/outputs/b_noise/val_thr0.22.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from point_metrics import filter_by_score, match_points


def load_gt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """One ``GT_img*.mat``: ((N, 2) x, y in px, (N,) person ids)."""
    loc = np.asarray(sio.loadmat(str(path))["image_info"][0, 0][0, 0]["location"], dtype=float)
    loc = loc.reshape(-1, 3)
    return loc[:, :2], loc[:, 2].astype(int)


def run_lengths(flags: list[bool]) -> list[int]:
    """Lengths of the maximal runs of True in ``flags``."""
    out, n = [], 0
    for f in flags:
        if f:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


def measure_clip(points_path: Path, gt_root: Path, thr: float, radius: float) -> dict:
    """Error statistics of one clip. Frame key k of the points file is GT frame k + 1."""
    doc = json.loads(points_path.read_text())
    clip = int(doc["clip_id"].split("_")[1])
    tp = fp = fn = 0
    offsets: list[np.ndarray] = []
    missed: dict[int, list[bool]] = {}
    false_runs: list[int] = []
    open_false: list[tuple[np.ndarray, int]] = []
    for key in sorted(doc["frames"], key=int):
        pred = filter_by_score(np.asarray(doc["frames"][key], dtype=float).reshape(-1, 3), thr)
        pred_xy = pred[:, :2]
        gt_xy, ids = load_gt(gt_root / f"GT_img{clip:03d}{int(key) + 1:03d}.mat")
        pairs = match_points(pred_xy, gt_xy, radius)
        matched_g = {g for _, g in pairs}
        matched_p = {p for p, _ in pairs}
        tp += len(pairs)
        fn += len(gt_xy) - len(pairs)
        fp += len(pred_xy) - len(pairs)
        for p, g in pairs:
            offsets.append(pred_xy[p] - gt_xy[g])
        for g, pid in enumerate(ids):
            missed.setdefault(int(pid), []).append(g not in matched_g)
        new_open: list[tuple[np.ndarray, int]] = []
        for p in range(len(pred_xy)):
            if p in matched_p:
                continue
            run = 1
            for xy, n in open_false:
                if np.hypot(*(xy - pred_xy[p])) <= radius:
                    run = n + 1
                    break
            new_open.append((pred_xy[p], run))
        ended = [n for xy, n in open_false
                 if not any(np.hypot(*(xy - q)) <= radius for q, _ in new_open)]
        false_runs.extend(ended)
        open_false = new_open
    false_runs.extend(n for _, n in open_false)
    miss_runs = [n for flags in missed.values() for n in run_lengths(flags)]
    off = np.array(offsets) if offsets else np.zeros((0, 2))
    return {
        "clip": doc["clip_id"], "tp": tp, "fp": fp, "fn": fn,
        "miss_runs": miss_runs, "false_runs": false_runs,
        "offset_sq_sum": float((off ** 2).sum()), "offset_n": int(off.size),
        "offsets_sd_xy": [float(off[:, 0].std()), float(off[:, 1].std())] if len(off) else None,
        "person_frames": int(sum(len(v) for v in missed.values())),
    }


def summarise(rows: list[dict]) -> dict:
    """Pooled and per-clip summary."""
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    miss = [r["fn"] / (r["tp"] + r["fn"]) for r in rows]
    fals = [r["fp"] / (r["tp"] + r["fp"]) for r in rows]
    runs = np.array([n for r in rows for n in r["miss_runs"]])
    runs_f = np.array([n for r in rows for n in r["false_runs"]])
    pf = sum(r["person_frames"] for r in rows)

    def pct(a: np.ndarray, q: float) -> float | None:
        return float(np.percentile(a, q)) if len(a) else None

    def share_in_runs_over(n: int) -> float:
        return float(runs[runs > n].sum() / max(runs.sum(), 1))

    return {
        "n_clips": len(rows),
        "miss_rate_pooled": fn / (tp + fn), "miss_rate_per_clip": [min(miss), max(miss)],
        "false_share_pooled": fp / (tp + fp), "false_share_per_clip": [min(fals), max(fals)],
        "jitter_sd_px": float(np.sqrt(sum(r["offset_sq_sum"] for r in rows)
                                      / max(sum(r["offset_n"] for r in rows), 1))),
        "miss_run_frames": {"n_runs": len(runs), "mean": float(runs.mean()),
                            "median": pct(runs, 50), "p90": pct(runs, 90),
                            "share_of_misses_in_runs_over_10_frames": share_in_runs_over(10)},
        "false_run_frames": {"n_runs": len(runs_f), "mean": float(runs_f.mean()),
                             "median": pct(runs_f, 50), "p90": pct(runs_f, 90)},
        "person_frames": pf,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--points-dir", type=Path, required=True)
    ap.add_argument("--gt-root", type=Path, required=True)
    ap.add_argument("--thr", type=float, required=True, help="score threshold for B's points")
    ap.add_argument("--radius", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    rows = [measure_clip(p, a.gt_root, a.thr, a.radius)
            for p in sorted(a.points_dir.glob("clip_*_points.json"))]
    result = {"source": f"DroneCrowd val clips in {a.points_dir}, thr={a.thr}, radius={a.radius} px",
              "summary": summarise(rows)}
    text = json.dumps(result, indent=1)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)


if __name__ == "__main__":
    main()
