"""Experiment 4a (decision 0035): input scale for Model A on the real footage development crops.

A was trained on DroneCrowd, where people are small; on the real clips it undercounts where people
are large. This runs A on the whole frame of each labelled development crop, resized by each
scale, and counts the density inside the crop box. Development clips only (real01, real02).

    python eval/real_footage_scale.py --device cpu --out data/outputs/real_footage/scale_dev.json

Scales are relative to the source frame. A runs on the whole frame, as the pipeline does.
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

SCALES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def box_count(density: np.ndarray, frame_hw: tuple[int, int], box: list[int]) -> float:
    """People in ``box`` (source pixels) from a density map of any size over the whole frame."""
    h, w = frame_hw
    dh, dw = density.shape
    x0, y0, bw, bh = box
    ys = np.clip((np.arange(dh) + 0.5) * h / dh, 0, h)  # cell centres in source pixels
    xs = np.clip((np.arange(dw) + 0.5) * w / dw, 0, w)
    my = (ys >= y0) & (ys < y0 + bh)
    mx = (xs >= x0) & (xs < x0 + bw)
    return float(density[np.ix_(my, mx)].sum())


def main() -> None:
    import cv2
    from sentinel_ml.density import DMCount, DMCountConfig
    from sentinel_ml.pipeline.registry import CONFIGS, _from_repo

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--device", default="cpu")
    p.add_argument("--scales", default=",".join(map(str, SCALES)))
    p.add_argument("--weights", help="DM-Count weights instead of the config's (e.g. the QNRF ones)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cfg = DMCountConfig.from_yaml(CONFIGS / "density_dmcount.yaml")
    cfg = replace(cfg, device=a.device, weights=_from_repo(a.weights or cfg.weights))
    model = DMCount(cfg)
    scales = [float(s) for s in a.scales.split(",")]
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
        h, w = frame.shape[:2]
        row = {"crop_id": c["crop_id"], "clip_id": c["clip_id"], "truth": labels[c["crop_id"]]["count"]}
        for s in scales:
            img = frame if s == 1.0 else cv2.resize(frame, (round(w * s / 8) * 8, round(h * s / 8) * 8),
                                                    interpolation=cv2.INTER_AREA)
            try:
                dm = model.predict(img)
            except RuntimeError as e:  # torch.cuda.OutOfMemoryError is a RuntimeError
                if "out of memory" not in str(e):
                    raise
                import torch

                torch.cuda.empty_cache()
                row[str(s)] = None
                continue
            row[str(s)] = round(box_count(dm.density, (h, w), c["box"]), 1)
        rows.append(row)
        print(row, flush=True)
    summary = {}
    for scope in (*C.SPLITS["dev"], "all"):
        part = [r for r in rows if scope in ("all", r["clip_id"])]
        summary[scope] = {s: C.errors([r["truth"] for r in part], [r[s] for r in part])
                          for s in map(str, scales) if all(r[s] is not None for r in part)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"split": "dev", "rows": rows, "summary": summary}, indent=1) + "\n")
    for scope, by in summary.items():
        for s, e in by.items():
            print(scope, s, e)


if __name__ == "__main__":
    main()
