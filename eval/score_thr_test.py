"""Score the chosen per-clip score threshold (candidate C, decision 0016) once on the test split.

Steps: read r from the val run (``data/outputs/score_thr_candidates/results.json``), compute each
test clip's threshold from B's points, track every clip with the frozen tracker, write the tracks,
and score them with TrackEval (IoU 0.5 and 0.3, as in decisions 0009). The count error is scored
afterwards with ``eval/track_count_error.py`` on the tracks written here.

Nothing is tuned here: r, floor, cap and the tracker settings were fixed on val before this ran.
This is the THIRD look at the test split and is not blind (the cause was found on test clips).
The script refuses to overwrite an existing test result.

    python eval/score_thr_test.py --config ml/configs/score_thr_test.yaml --allow-test
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import trackeval_eval as te  # eval/ is on sys.path when this file is run as a script
import yaml
from score_thr_candidates import clip_median_score, clip_threshold

from sentinel_ml.localization import data as D
from sentinel_ml.tracking import TrackerConfig
from sentinel_ml.tracking.run_tracker import track_clip, write_tracks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--root", type=Path, help="dataset root; overrides data_config")
    ap.add_argument("--allow-test", action="store_true", help="needed: this scores the test split")
    args = ap.parse_args()
    if not args.allow_test:
        raise SystemExit("this scores the test split; pass --allow-test (third look, not blind)")

    cfg = yaml.safe_load(args.config.read_text())
    out_dir = Path(cfg["out_dir"]) / "test"
    result_path = out_dir / "results.json"
    if result_path.exists():
        raise SystemExit(f"{result_path} exists: the test split is scored once. Delete the file "
                         "only if the run was invalid.")
    val = json.loads(Path(cfg["val_results"]).read_text())
    if val.get("chosen") != "C":
        raise SystemExit(f"val selected {val.get('chosen')!r}, not C; nothing to score")
    r, cap, floor = float(val["r"]), float(cfg["cap"]), float(cfg["floor"])

    data_cfg = D.load_config(Path(cfg["data_config"]))
    if args.root:
        data_cfg["root"] = str(args.root)
    base = TrackerConfig(**yaml.safe_load(Path(cfg["tracker_config"]).read_text())["tracker"])
    points_dir = Path(cfg["points_dir"]) / "test"
    docs = {int(f.name.split("_")[1]): json.loads(f.read_text())
            for f in sorted(points_dir.glob("clip_*_points.json"))}
    medians = {c: clip_median_score(d, floor, int(cfg["n_frames"])) for c, d in docs.items()}
    thr = {c: clip_threshold(m, r, floor, cap) for c, m in medians.items()}

    tracks_dir = Path(cfg["tracks_dir"]) / "test"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    tdocs = {}
    for c, d in sorted(docs.items()):
        tdocs[c] = track_clip(d, replace(base, score_thr=thr[c]))
        write_tracks(tdocs[c], tracks_dir / f"clip_{c:03d}_tracks.json")
    print(f"wrote {len(tdocs)} track files to {tracks_dir}")

    gts = {c: D.clip_gt_frames(data_cfg, "test", c, sorted(int(k) for k in d["frames"]))
           for c, d in docs.items()}
    min_len = int(cfg["min_len_frames"])
    trackers = {"C": {c: te.tracks_rows(t) for c, t in tdocs.items()},
                f"C_min{min_len}": {c: te.tracks_rows(t, min_len) for c, t in tdocs.items()}}
    trackeval = te.load_trackeval(Path(cfg["trackeval_path"]))
    seqmap = te.build_dataset(out_dir / "work", gts, trackers)
    result = {"split": "test", "clips": sorted(docs), "r": r, "median_by_clip": medians,
              "thr_by_clip": thr,
              "note": "third look at test, not blind; candidate C chosen on val by decision 0016; "
                      "B's released weights were probably selected using test frames"}
    for t in cfg["thresholds"]:
        label = f"iou_{t:g}"
        res = te.run_trackeval(trackeval, out_dir / "work", list(trackers), seqmap, float(t))
        result[label] = res
        print(f"--- test split, {len(docs)} clips, {label}")
        for name, s in res.items():
            print(te.format_summary(name, s))
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {result_path}")


if __name__ == "__main__":
    main()
