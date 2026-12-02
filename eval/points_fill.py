"""B with the density fill (``sentinel_ml/localization/fill.py``) against B alone.

* DroneCrowd val (300 frames): point precision, recall and F1 at 10 px, B's product threshold.
  Guard: the fill must not lower B's F1 by more than 0.01.
* Real footage dev crops (real01, real02): people in the crop box from the points, against
  Claude's counts (MAE, bias); B alone misses about 96 %.

Every frame is a decision frame here (``check_every`` 1), as the product's check frames are.

    python eval/points_fill.py --ratios 0.3,0.5 --out data/outputs/real_footage/points_fill_dev.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import point_metrics as pm
import real_footage_counts as C

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    import cv2
    import yaml

    from sentinel_ml.density import DensityLayerConfig, DMCount, DMCountConfig
    from sentinel_ml.density.data import load_split_from_config
    from sentinel_ml.localization.data import load_gt
    from sentinel_ml.localization.fill import DensityFill, FillConfig
    from sentinel_ml.localization.infer import DotDetector
    from sentinel_ml.pipeline.registry import CONFIGS, _from_repo

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ratios", default="0.3,0.5")
    p.add_argument("--min-people", type=float, default=3.0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    ratios = [float(r) for r in a.ratios.split(",")]
    bcfg = yaml.safe_load((CONFIGS / "infer_b.yaml").read_text())
    for key in ("repo_dir", "checkpoint"):
        bcfg[key] = _from_repo(bcfg[key])
    thr = yaml.safe_load((CONFIGS / "points_layer.yaml").read_text())["score_thr"]
    det = DotDetector(bcfg, "cuda")
    dcfg = DMCountConfig.from_yaml(CONFIGS / "density_dmcount.yaml")
    dcfg = replace(dcfg, device="cuda", weights=_from_repo(dcfg.weights))
    lcfg = DensityLayerConfig.from_yaml(CONFIGS / "density_layer.yaml")
    base, wide = DMCount(dcfg), DMCount(replace(dcfg, weights=_from_repo(lcfg.wide_weights)))
    fills = {r: DensityFill(base, wide, lcfg.wide_scale,
                            FillConfig(ratio=r, min_people=a.min_people, check_every=1))
             for r in ratios}
    variants = ["B"] + [f"fill_{r}" for r in ratios]

    def run(frame):
        b = np.asarray(det(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), float).reshape(-1, 3)
        b = b[b[:, 2] >= thr]
        out = {"B": b}
        for r, f in fills.items():
            f._flag = None
            out[f"fill_{r}"] = f(0, frame, b)
        return out

    data_cfg = yaml.safe_load((REPO / "ml" / "configs" / "density_data.yaml").read_text())
    ds = load_split_from_config(data_cfg, "val", repo=REPO)
    counts = {v: pm.Counts(0, 0, 0) for v in variants}
    for ref in ds.refs:
        gt = np.asarray(load_gt(ref.gt_path)[0], float).reshape(-1, 2)[:, :2]
        for v, pts in run(cv2.imread(str(ref.image_path))).items():
            c, t = pm.frame_counts(pts[:, :2], gt, 10.0), counts[v]
            counts[v] = pm.Counts(t.tp + c.tp, t.fp + c.fp, t.fn + c.fn)
    summary = {"dronecrowd_val_f1_10px": {v: {k: round(x, 4) for k, x in
                                              pm.precision_recall_f1(c).items()}
                                          for v, c in counts.items()}}
    crops = json.loads((C.LABELS / "crops.json").read_text())["crops"]
    labels = json.loads((C.LABELS / "counts_claude.json").read_text())["crops"]
    rows = []
    for c in crops:
        if c["clip_id"] not in C.SPLITS["dev"]:
            continue
        cap = cv2.VideoCapture(str(C.CLIPS_ROOT / c["clip_id"] / "video.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, c["frame"])
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"cannot read {c['crop_id']}")
        rows.append({"crop_id": c["crop_id"], "clip_id": c["clip_id"],
                     "truth": labels[c["crop_id"]]["count"],
                     **{v: C.points_in(pts, c["box"]) for v, pts in run(frame).items()}})
    for scope in (*C.SPLITS["dev"], "all"):
        part = [r for r in rows if scope in ("all", r["clip_id"])]
        summary[f"real_{scope}"] = {v: C.errors([r["truth"] for r in part], [r[v] for r in part])
                                    for v in variants}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")
    for scope, by in summary.items():
        for v, e in by.items():
            print(scope, v, e)


if __name__ == "__main__":
    main()
