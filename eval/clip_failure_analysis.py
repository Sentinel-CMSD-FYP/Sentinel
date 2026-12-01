"""Why do some clips have a bad tracking count error? (read-only diagnosis, no tuning)

Per clip it reports, on sampled frames: GT people per frame, median head spacing (px, nearest
neighbour of GT points), B's recall and precision at 10 px for two score thresholds (B's own
0.20 and the tracker's ``score_thr``), B's median score on correctly matched points, and
B points kept per GT person at the tracker threshold. It then joins the count-error CSV and
prints Spearman correlations between clip properties and the count error.

This reads results that already exist. It changes nothing and picks no settings. On the test
split it is a DIAGNOSIS only: nothing found here may be tuned on test. Any fix must be chosen
on val and then scored once on test.

Units: pixels (x = column, y = row, original frame pixels). Frames are sampled every
``--stride`` frames.

    python eval/clip_failure_analysis.py --split test --count-csv <track_count_error.csv>
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sentinel_ml.localization import data as D

_EVAL = Path(__file__).resolve().parent
import sys  # noqa: E402

sys.path.insert(0, str(_EVAL))
from point_metrics import filter_by_score, match_points  # noqa: E402


def nn_spacing(xy: np.ndarray) -> float:
    """Median nearest-neighbour distance in px between GT points of one frame (nan if < 2)."""
    if len(xy) < 2:
        return float("nan")
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


def frame_stats(pred: np.ndarray, gt: np.ndarray, radius: float, thr_a: float, thr_b: float):
    """Counts at two thresholds plus scores of matched points. ``pred`` is (N, 3) x, y, score."""
    out = {}
    for name, thr in (("a", thr_a), ("b", thr_b)):
        p = filter_by_score(pred, thr)
        pairs = match_points(p[:, :2], gt, radius)
        tp = len(pairs)
        out[name] = (tp, len(p) - tp, len(gt) - tp, len(p))
    p = filter_by_score(pred, thr_a)
    pairs = match_points(p[:, :2], gt, radius)
    matched = [p[i, 2] for i, _ in pairs]
    return out, matched


def clip_stats(pred_frames: dict, gt_frames: dict, radius: float, thr_a: float,
               thr_b: float) -> dict:
    """Aggregate over the sampled frames of one clip."""
    tot = {"a": np.zeros(4), "b": np.zeros(4)}
    scores: list[float] = []
    spacing, per_frame = [], []
    for fid, (gt_xy, _) in gt_frames.items():
        pred = np.asarray(pred_frames.get(str(fid), []), dtype=float).reshape(-1, 3)
        counts, matched = frame_stats(pred, np.asarray(gt_xy, float).reshape(-1, 2),
                                      radius, thr_a, thr_b)
        for k in tot:
            tot[k] += counts[k]
        scores += matched
        spacing.append(nn_spacing(np.asarray(gt_xy, float).reshape(-1, 2)))
        per_frame.append(len(gt_xy))

    def prf(v):
        tp, fp, fn, _ = v
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    pa, ra, fa = prf(tot["a"])
    pb, rb, fb = prf(tot["b"])
    gt_total = tot["a"][0] + tot["a"][2]
    return {"gt_per_frame": float(np.mean(per_frame)),
            "head_spacing_px": float(np.nanmedian(spacing)),
            f"recall_thr{thr_a:g}": ra, f"precision_thr{thr_a:g}": pa, f"f1_thr{thr_a:g}": fa,
            f"recall_thr{thr_b:g}": rb, f"precision_thr{thr_b:g}": pb, f"f1_thr{thr_b:g}": fb,
            "median_score_matched": float(np.median(scores)) if scores else float("nan"),
            f"kept_per_gt_thr{thr_b:g}":
                float(tot["b"][3] / gt_total) if gt_total else float("nan")}


def spearman(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation (ties get average ranks). nan if fewer than 3 usable pairs."""
    a, b = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if len(a) < 3:
        return float("nan")

    def rank(v):
        order = v.argsort()
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        for val in np.unique(v):
            m = v == val
            r[m] = r[m].mean()
        return r

    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--data-config", type=Path, default=Path("ml/configs/dronecrowd_data.yaml"))
    ap.add_argument("--root", type=Path, help="dataset root; overrides the config")
    ap.add_argument("--points-dir", type=Path, default=Path("data/outputs/points"))
    ap.add_argument("--count-csv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("data/outputs/clip_failure"))
    ap.add_argument("--stride", type=int, default=25, help="score every Nth frame")
    ap.add_argument("--radius-px", type=float, default=10.0)
    ap.add_argument("--thr-b", type=float, default=0.20, help="B's own threshold (decision 0004)")
    ap.add_argument("--thr-tracker", type=float, default=0.35, help="tracker score_thr (frozen)")
    args = ap.parse_args()

    cfg = D.load_config(args.data_config)
    if args.root:
        cfg["root"] = str(args.root)
    count = {int(r["clip"]): r for r in csv.DictReader(args.count_csv.open())}
    rows = []
    for clip in sorted(count):
        pts_file = args.points_dir / args.split / f"clip_{clip:03d}_points.json"
        doc = json.loads(pts_file.read_text())
        frames = sorted(int(f) for f in doc["frames"])[::args.stride]
        gt = D.clip_gt_frames(cfg, args.split, clip, frames)
        st = clip_stats(doc["frames"], gt, args.radius_px, args.thr_b, args.thr_tracker)
        c = count[clip]
        rows.append({"clip": clip, "gt_people": int(c["gt_people"]), "ids_all": int(c["ids_all"]),
                     "ids_min_len": int(c["ids_min_len"]),
                     "err_pct_min_len": float(c["err_pct_min_len"]),
                     "err_pct_all": float(c["err_pct_all"]), **st})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"clip_failure_{args.split}"
    keys = list(rows[0])
    with stem.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([round(r[k], 3) if isinstance(r[k], float) else r[k] for k in keys])

    label = (f"DroneCrowd {args.split}, {len(rows)} clips, every {args.stride}th frame, "
             f"{args.radius_px:g} px, B thr {args.thr_b:g}, tracker thr {args.thr_tracker:g}")
    props = [k for k in keys if k not in ("clip", "gt_people", "ids_all", "ids_min_len",
                                          "err_pct_min_len", "err_pct_all")]
    corr = {k: spearman([r[k] for r in rows], [r["err_pct_min_len"] for r in rows]) for k in props}
    stem.with_suffix(".json").write_text(json.dumps(
        {"label": label, "spearman_vs_err_pct_min_len": corr, "per_clip": rows}, indent=1) + "\n")

    print(label)
    print("clip  GT/frm spacing  F1@B  rec@B  rec@trk  medScore  kept/GT  err%(>=45)  ids/GT")
    for r in sorted(rows, key=lambda r: -r["err_pct_min_len"]):
        print(f"{r['clip']:4d} {r['gt_per_frame']:7.1f} {r['head_spacing_px']:7.1f}"
              f"  {r[f'f1_thr{args.thr_b:g}']:.3f}  {r[f'recall_thr{args.thr_b:g}']:.3f}"
              f"  {r[f'recall_thr{args.thr_tracker:g}']:.3f}   {r['median_score_matched']:.3f}"
              f"   {r[f'kept_per_gt_thr{args.thr_tracker:g}']:.2f}   {r['err_pct_min_len']:9.1f}"
              f"  {r['ids_all'] / r['gt_people']:.2f}")
    print("\nSpearman correlation with filtered count error (|rho| near 1 = strong link):")
    for k, v in corr.items():
        print(f"  {k:<24} {v:+.2f}")
    print(f"\nwrote {stem.with_suffix('.csv')} and .json")


if __name__ == "__main__":
    main()
