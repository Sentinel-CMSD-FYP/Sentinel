"""Experiment 4a (decision 0035): Model A with the QNRF model as a second, per zone maximum.

Scores the combination exactly as ``DensityModule`` computes it (9 x 16 zones, per zone max of the
DroneCrowd model and the QNRF model on the frame resized by ``wide_scale``) on two sets:

* DroneCrowd val (10 clips held out of the official train set, 300 frames): frame count MAE
  and mean relative error against the GT points. Guard: must stay close to the DroneCrowd model
  alone (val MAE 15.37).
* Real footage dev crops (real01, real02): people in the crop box from the zone counts, each
  zone weighted by its share inside the box (as ``real_footage_counts.py``), against Claude's counts.

    python eval/density_wide.py --scales 0.5,0.75 --out data/outputs/real_footage/wide_dev.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_footage_counts as C

REPO = Path(__file__).resolve().parents[1]
ROWS, COLS = 9, 16


def main() -> None:
    import cv2
    import yaml
    from sentinel_ml.density import DMCount, DMCountConfig
    from sentinel_ml.density.data import load_split_from_config
    from sentinel_ml.density.layer import resize_for, zone_grid
    from sentinel_ml.localization.data import load_gt
    from sentinel_ml.pipeline.registry import CONFIGS, _from_repo

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base-weights", help="base model weights; default: the one in density_dmcount.yaml")
    p.add_argument("--wide-weights", default="data/weights/dmcount_public/model_qnrf.pth")
    p.add_argument("--scales", default="0.5,0.75")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    scales = [float(s) for s in a.scales.split(",")]
    cfg = DMCountConfig.from_yaml(CONFIGS / "density_dmcount.yaml")
    cfg = replace(cfg, device=a.device, weights=_from_repo(a.base_weights or cfg.weights))
    print("base weights:", cfg.weights, flush=True)
    base, wide = DMCount(cfg), DMCount(replace(cfg, weights=_from_repo(a.wide_weights)))

    def zones(frame):
        """Zone counts of the base model and of the wide model at each scale."""
        out = {"base": zone_grid(base.predict(frame), ROWS, COLS)[0]}
        for s in scales:
            out[s] = zone_grid(wide.predict(resize_for(frame, s)), ROWS, COLS)[0]
        return out

    variants = ["base"] + [f"max_{s}" for s in scales]

    def counts(z, weight=None):
        w = 1.0 if weight is None else weight
        res = {"base": float((z["base"] * w).sum())}
        for s in scales:
            res[f"max_{s}"] = float((np.maximum(z["base"], z[s]) * w).sum())
        return res

    # DroneCrowd val
    data_cfg = yaml.safe_load((REPO / "ml" / "configs" / "density_data.yaml").read_text())
    ds = load_split_from_config(data_cfg, "val", repo=REPO)
    dc = []
    for ref in ds.refs:
        frame = cv2.imread(str(ref.image_path))
        dc.append({"gt": len(load_gt(ref.gt_path)[0]), **counts(zones(frame))})
    print(f"DroneCrowd val: {len(dc)} frames", flush=True)

    # real footage dev crops
    crops = json.loads((C.LABELS / "crops.json").read_text())["crops"]
    labels = json.loads((C.LABELS / "counts_claude.json").read_text())["crops"]
    rf = []
    for c in crops:
        if c["clip_id"] not in C.SPLITS["dev"]:
            continue
        cap = cv2.VideoCapture(str(C.CLIPS_ROOT / c["clip_id"] / "video.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, c["frame"])
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"cannot read {c['crop_id']}")
        share = C.zone_share(c["box"], (frame.shape[1], frame.shape[0]), ROWS, COLS)
        rf.append({"crop_id": c["crop_id"], "clip_id": c["clip_id"],
                   "truth": labels[c["crop_id"]]["count"], **counts(zones(frame), share)})

    summary = {"dronecrowd_val": {v: C.errors([r["gt"] for r in dc], [r[v] for r in dc])
                                  for v in variants}}
    for scope in (*C.SPLITS["dev"], "all"):
        part = [r for r in rf if scope in ("all", r["clip_id"])]
        summary[f"real_{scope}"] = {v: C.errors([r["truth"] for r in part], [r[v] for r in part])
                                    for v in variants}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "real_crops": rf}, indent=1) + "\n")
    for scope, by in summary.items():
        for v, e in by.items():
            print(scope, v, "MAE", e["mae"], "bias", e["bias"], "rel", e["mean_relative_error"])


if __name__ == "__main__":
    main()
