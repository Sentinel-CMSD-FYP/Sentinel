"""Val-only comparison of tracker score thresholds, protocol of decision 0016.

Candidates (everything else frozen at ml/configs/tracker_selected.yaml):
  reference  global score_thr 0.35
  A          global score_thr 0.25
  C          per clip: thr = clamp(r * m, 0.20, 0.35), where m is the median score of B's points
             with score >= 0.20 over the clip's first 100 frames, and r = 0.35 / mean(m over the
             val clips) is calibrated once, here, on val.

Selection rule (fixed in decision 0016 before this ran): a candidate passes if its mean filtered
(>= 45 frames) count error is at most 1.0 point above the reference and its mean GT-people
coverage is >= 0.88. The lower filtered error wins; within 1.0 point, C wins. If none passes the
reference stays.

This script refuses the test split. B's val points are optimistic (B trained on those clips), so
val can only show that a candidate does no harm; it cannot show the gain on unseen footage.

    python eval/score_thr_candidates.py --config ml/configs/score_thr_candidates.yaml
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import diagnose_tracking as dg  # eval/ is on sys.path when this file is run as a script
import numpy as np
import track_count_error as tc
import yaml
from tracker_experiments import check_val_only, load_val_inputs

from sentinel_ml.tracking import TrackerConfig
from sentinel_ml.tracking.run_tracker import track_clip


def clip_median_score(points_doc: dict, b_thr: float = 0.20, n_frames: int = 100) -> float:
    """Median B score (0 to 1) of the points with score >= ``b_thr`` in the first frames.

    Uses the first ``n_frames`` frames of the clip in frame order (all frames if fewer).
    Returns ``nan`` if no point reaches ``b_thr``.
    """
    scores: list[float] = []
    for fid in sorted(points_doc["frames"], key=int)[:n_frames]:
        arr = np.asarray(points_doc["frames"][fid], dtype=float).reshape(-1, 3)
        scores += arr[arr[:, 2] >= b_thr][:, 2].tolist()
    return float(np.median(scores)) if scores else float("nan")


def calibrate_r(medians: list[float], cap: float) -> float:
    """r = cap / mean(median score over clips): a clip with the average median gets ``cap``."""
    return float(cap / np.nanmean(medians))


def clip_threshold(m: float, r: float, floor: float, cap: float) -> float:
    """Per-clip threshold clamp(r * m, floor, cap); a clip with no usable median gets ``cap``."""
    if np.isnan(m):
        return cap
    return float(min(cap, max(floor, r * m)))


def evaluate(points_docs: dict[int, dict], gt_by_clip: dict[int, dict], base: TrackerConfig,
             thr_by_clip: dict[int, float], min_len: int) -> dict:
    """Run the tracker on every clip with its own ``score_thr`` and score it (means over clips)."""
    rows, coverage, spurious, extra = [], [], 0, 0
    for clip, doc in sorted(points_docs.items()):
        tracks_doc = track_clip(doc, replace(base, score_thr=thr_by_clip[clip]))
        gt = gt_by_clip[clip]
        row = tc.clip_row(clip, tracks_doc, gt, min_len)
        outputs = {int(k): v for k, v in tracks_doc["frames"].items()}
        ident = dg.gt_identity(outputs, gt, row["gt_people"])
        rows.append(row)
        coverage.append(ident["gt_people_tracked"] / row["gt_people"])
        spurious += ident["spurious_ids"]
        extra += ident["extra_ids_for_tracked"]
    agg = tc.aggregate(rows)
    return {"mean_err_pct": agg["all"]["mean_err_pct"],
            "mean_err_pct_min_len": agg["min_len"]["mean_err_pct"],
            "ids_per_person": agg["all"]["mean_ids_per_person"],
            "mean_coverage": float(np.mean(coverage)), "spurious_ids": spurious,
            "extra_ids_for_tracked": extra, "clips": len(rows)}


def choose(results: dict[str, dict], guard_points: float, min_coverage: float) -> str:
    """Apply the selection rule of decision 0016. Returns 'reference', 'A' or 'C'."""
    ref = results["reference"]["mean_err_pct_min_len"]
    passing = {k: v for k, v in results.items() if k != "reference"
               and v["mean_err_pct_min_len"] <= ref + guard_points
               and v["mean_coverage"] >= min_coverage}
    if not passing:
        return "reference"
    best = min(v["mean_err_pct_min_len"] for v in passing.values())
    if "C" in passing and passing["C"]["mean_err_pct_min_len"] <= best + guard_points:
        return "C"
    return min(passing, key=lambda k: passing[k]["mean_err_pct_min_len"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--root", type=Path, help="dataset root; overrides data_config")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    check_val_only(Path(cfg["points_dir"]))
    if args.root:
        data_cfg = yaml.safe_load(Path(cfg["data_config"]).read_text())
        data_cfg["root"] = str(args.root)
        tmp = Path(cfg["out_dir"]) / "_data_config.yaml"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(yaml.safe_dump(data_cfg))
        cfg["data_config"] = str(tmp)
    base = TrackerConfig(**yaml.safe_load(Path(cfg["tracker_config"]).read_text())["tracker"])
    docs, gts = load_val_inputs(cfg)
    cap, floor = float(cfg["cap"]), float(cfg["floor"])
    medians = {c: clip_median_score(d, floor, int(cfg["n_frames"])) for c, d in docs.items()}
    r = calibrate_r(list(medians.values()), cap)
    thr_c = {c: clip_threshold(m, r, floor, cap) for c, m in medians.items()}
    min_len = int(cfg["min_len_frames"])
    results = {
        "reference": evaluate(docs, gts, base, {c: cap for c in docs}, min_len),
        "A": evaluate(docs, gts, base, {c: float(cfg["thr_a"]) for c in docs}, min_len),
        "C": evaluate(docs, gts, base, thr_c, min_len),
    }
    chosen = choose(results, float(cfg["guard_points"]), float(cfg["min_coverage"]))

    print("DroneCrowd val, 10 clips, frozen tracker settings (B trained on these clips)")
    print("name       err% all  err% >=45  ids/person  coverage  spurious  extra")
    for k, v in results.items():
        print(f"{k:<10} {v['mean_err_pct']:8.1f}  {v['mean_err_pct_min_len']:9.1f}  "
              f"{v['ids_per_person']:10.2f}  {v['mean_coverage']:8.3f}  {v['spurious_ids']:8d}"
              f"  {v['extra_ids_for_tracked']:5d}")
    print(f"\nC: r = {r:.4f}; per-clip median score m and threshold:")
    for c in sorted(docs):
        print(f"  clip {c:3d}  m {medians[c]:.3f}  thr {thr_c[c]:.3f}")
    print(f"\nSELECTED BY THE PRE-DECLARED RULE: {chosen}")

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(
        {"split": "val", "r": r, "median_by_clip": medians, "thr_by_clip_C": thr_c,
         "results": results, "chosen": chosen,
         "note": "val only; B trained on these clips; val cannot show the gain on unseen footage"},
        indent=1) + "\n")
    print(f"wrote {out / 'results.json'}")


if __name__ == "__main__":
    main()
