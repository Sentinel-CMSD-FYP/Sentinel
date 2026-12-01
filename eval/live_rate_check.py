"""How does a slower frame rate change the tracking count error? (val only, decision 0020)

The tracker is fed every k-th frame of B's saved val points (header ``frame_stride`` = k, so
``max_age_s`` stays in seconds of video). Ground truth is cut to the same frames and the 45-frame
filter becomes ``ceil(45 / k)`` processed frames. Two trackers are compared with everything else
frozen: a fixed score threshold and the live per-stream threshold. A measurement only: nothing is
selected. Refuses the test split.

    python eval/live_rate_check.py --config ml/configs/score_thr_candidates.yaml
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import yaml
from score_thr_candidates import evaluate
from tracker_experiments import check_val_only, load_val_inputs

from sentinel_ml.tracking import TrackerConfig


def subsample_doc(doc: dict, k: int) -> dict:
    """Points document with every k-th frame (in frame order) and ``frame_stride`` = k."""
    ids = sorted(doc["frames"], key=int)[::k]
    out = {key: v for key, v in doc.items() if key != "frames"}
    out["frame_stride"] = int(doc.get("frame_stride", 1)) * k
    out["frames"] = {fid: doc["frames"][fid] for fid in ids}
    return out


def subsample_gt(gt: dict, doc_k: dict) -> dict:
    """Keep the GT frames that the subsampled points document has."""
    keep = {int(f) for f in doc_k["frames"]}
    return {f: v for f, v in gt.items() if f in keep}


def scaled_min_len(min_len: int, k: int) -> int:
    """The 45-frame filter in processed frames: ceil(min_len / k), at least 1."""
    return max(1, math.ceil(min_len / k))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--root", type=Path, help="dataset root; overrides data_config")
    ap.add_argument("--strides", type=int, nargs="+", default=[1, 2, 3, 6, 10])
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
    docs, gts = load_val_inputs(cfg)
    trackers = {name: TrackerConfig(**yaml.safe_load(Path(p).read_text())["tracker"])
                for name, p in (("fixed 0.35", "ml/configs/tracker_selected_e2.yaml"),
                                ("live C", "ml/configs/tracker_live_c.yaml"))}
    min_len = int(cfg["min_len_frames"])
    cap = float(cfg["cap"])
    results = []
    print("DroneCrowd val, 10 clips, B fp32 points, frozen tracker (B trained on these clips)")
    print("stride  video fps  tracker       err% >=45s  err% all  ids/person  coverage")
    for k in args.strides:
        dk = {c: subsample_doc(d, k) for c, d in docs.items()}
        gk = {c: subsample_gt(gts[c], dk[c]) for c in docs}
        for name, tcfg in trackers.items():
            r = evaluate(dk, gk, tcfg, {c: cap for c in docs}, scaled_min_len(min_len, k))
            r.update(stride=k, video_fps=25 / k, tracker=name)
            results.append(r)
            print(f"{k:6d}  {25 / k:9.1f}  {name:<12}  {r['mean_err_pct_min_len']:10.1f}  "
                  f"{r['mean_err_pct']:8.1f}  {r['ids_per_person']:10.2f}  "
                  f"{r['mean_coverage']:8.3f}")
    out = Path(cfg["out_dir"]) / "live_rate_check.json"
    out.write_text(json.dumps({"split": "val", "results": results,
                               "note": "val only; B trained on these clips; regular skipping"},
                              indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
