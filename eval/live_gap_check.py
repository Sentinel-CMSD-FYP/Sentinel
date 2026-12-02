"""Does counting skipped frames help the tracker on an irregularly slow stream? (val, 0031)

Each frame of B's saved val points is kept at random with probability p. The same frozen tracker
runs twice: counting every processed frame as one step (old), and counting the video frames that
passed (``steps``). The 45-frame filter becomes ``ceil(45 * p)`` processed frames. Refuses the
test split.

    PYTHONPATH=ml/src:eval python eval/live_gap_check.py \\
        --config ml/configs/score_thr_candidates.yaml
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import diagnose_tracking as dg
import numpy as np
import track_count_error as tc
import yaml
from sentinel_ml.tracking import PointTracker, TrackerConfig
from sentinel_ml.tracking.tracker import resolve_config
from tracker_experiments import check_val_only, load_val_inputs

TRACKER = Path(__file__).resolve().parents[1] / "ml" / "configs" / "tracker_selected_e2.yaml"


def drop_frames(frames: dict, p: float, rng: np.random.Generator) -> list[int]:
    """Frame ids kept (in order), each with probability ``p``; the first frame is always kept."""
    ids = sorted(int(k) for k in frames)
    keep = rng.random(len(ids)) < p
    keep[0] = True
    return [i for i, k in zip(ids, keep, strict=True) if k]


def run_tracker(doc: dict, ids: list[int], cfg: TrackerConfig, count_gaps: bool) -> dict:
    """``{"frames": {id: rows}}`` of the tracker fed only ``ids``."""
    tracker = PointTracker(tuple(doc["frame_size"]), cfg)
    out, last = {}, None
    for fid in ids:
        steps = fid - last if count_gaps and last is not None else 1
        rows = tracker.update(np.asarray(doc["frames"][str(fid)], float).reshape(-1, 3),
                              steps=steps)
        out[str(fid)] = [list(r) for r in rows]
        last = fid
    return {"frames": out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--root", type=Path, help="dataset root; overrides data_config")
    ap.add_argument("--keep", type=float, nargs="+", default=[0.5, 0.2, 0.1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    check_val_only(Path(cfg["points_dir"]))
    out_dir = Path(cfg["out_dir"]).parent / "live_gap_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.root:
        data = yaml.safe_load(Path(cfg["data_config"]).read_text())
        data["root"] = str(args.root)
        cfg["data_config"] = str(out_dir / "_data_config.yaml")
        Path(cfg["data_config"]).write_text(yaml.safe_dump(data))
    docs, gts = load_val_inputs(cfg)
    base = TrackerConfig(**yaml.safe_load(TRACKER.read_text())["tracker"])
    results = []
    print("keep  tracker  err% filtered  err% all  ids/person  coverage  purity")
    for p in args.keep:
        for name, count_gaps in (("old", False), ("steps", True)):
            rows, cov, pur = [], [], []
            for seed in args.seeds:
                rng = np.random.default_rng(seed)  # the same frames for old and new
                for clip, doc in sorted(docs.items()):
                    ids = drop_frames(doc["frames"], p, rng)
                    tcfg = resolve_config(base, float(doc["fps"]), 1, None)
                    tracks = run_tracker(doc, ids, tcfg, count_gaps)
                    gt = {f: gts[clip][f] for f in ids}
                    row = tc.clip_row(clip, tracks, gt,
                                      max(1, math.ceil(int(cfg["min_len_frames"]) * p)))
                    ident = dg.gt_identity({int(k): v for k, v in tracks["frames"].items()}, gt,
                                           row["gt_people"])
                    rows.append(row)
                    cov.append(ident["gt_people_tracked"] / row["gt_people"])
                    pur.append(ident["purity"])
            agg = tc.aggregate(rows)
            r = {"keep": p, "tracker": name, "err_pct_filtered": agg["min_len"]["mean_err_pct"],
                 "err_pct_all": agg["all"]["mean_err_pct"],
                 "ids_per_person": agg["all"]["mean_ids_per_person"],
                 "coverage": float(np.mean(cov)), "purity": float(np.mean(pur))}
            results.append(r)
            print(f"{p:4.2f}  {name:<7}  {r['err_pct_filtered']:13.2f}  {r['err_pct_all']:8.2f}  "
                  f"{r['ids_per_person']:10.3f}  {r['coverage']:8.3f}  {r['purity']:6.3f}")
    (out_dir / "live_gap_check.json").write_text(json.dumps(
        {"split": "val", "seeds": args.seeds, "results": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
