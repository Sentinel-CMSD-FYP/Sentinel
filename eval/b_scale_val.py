"""Compare Model B checkpoints on val, as it is and shrunk (decision 0010). Refuses test.

For each checkpoint and each scale, B runs on the val frames (shrunk to ``scale`` and padded with
black, ground truth moved with them) and the point F1 at 10 px is counted at every threshold; the
best threshold of each run is reported. Coordinates are pixels of the picture B saw.

    python eval/b_scale_val.py --config ml/configs/infer_b.yaml \\
        --checkpoint released=<path> --checkpoint finetune=<path> --every 5 --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from point_metrics import Counts, filter_by_score, frame_counts, precision_recall_f1

from sentinel_ml.localization import data as D

THRESHOLDS = [round(0.10 + 0.02 * i, 2) for i in range(16)]  # 0.10 to 0.40
RADIUS_PX = 10.0


def shrink(image: np.ndarray, points: np.ndarray, scale: float
           ) -> tuple[np.ndarray, np.ndarray]:
    """The picture scaled by ``scale`` in the centre of a black frame of the same size."""
    if not 0 < scale <= 1:
        raise ValueError("scale must be in (0, 1]")
    if scale == 1:
        return image, points
    h, w = image.shape[:2]
    sw, sh = round(w * scale), round(h * scale)
    x0, y0 = (w - sw) // 2, (h - sh) // 2
    out = np.zeros_like(image)
    out[y0:y0 + sh, x0:x0 + sw] = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
    moved = np.asarray(points, float) * [sw / w, sh / h] + [x0, y0]
    return out, moved


def score(detector, refs: list, scale: float) -> dict:
    """The best threshold's precision, recall and F1 over ``refs``."""
    totals = {t: [0, 0, 0] for t in THRESHOLDS}
    for ref in refs:
        bgr = cv2.imread(str(ref.image_path))
        if bgr is None:
            raise FileNotFoundError(ref.image_path)
        gt, _ = D.load_gt(ref.gt_path)
        image, gt = shrink(bgr, gt, scale)
        found = detector(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        for t in THRESHOLDS:
            c = frame_counts(filter_by_score(found, t), gt, RADIUS_PX)
            for i, v in enumerate((c.tp, c.fp, c.fn)):
                totals[t][i] += v
    rows = {t: precision_recall_f1(Counts(tp=a, fp=b, fn=c)) for t, (a, b, c) in totals.items()}
    best = max(THRESHOLDS, key=lambda t: rows[t]["f1"])
    return {"threshold": best, **rows[best], "frames": len(refs)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", action="append", required=True, help="name=path")
    p.add_argument("--scales", type=float, nargs="+", default=[0.6, 1.0])
    p.add_argument("--every", type=int, default=1, help="use every n-th val frame")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    from sentinel_ml.localization.infer import DotDetector

    cfg = yaml.safe_load(a.config.read_text())
    data = D.dataset_from_config(D.load_config(Path(cfg["data_config"])), "val")
    refs = data.refs[:: a.every]
    detectors = {}
    for item in a.checkpoint:
        name, _, path = item.partition("=")
        detectors[name] = DotDetector({**cfg, "checkpoint": path}, a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    results = []
    for scale in a.scales:
        for name, detector in detectors.items():
            r = {"model": name, "scale": scale, **score(detector, refs, scale)}
            results.append(r)
            print(json.dumps(r), flush=True)
            (a.out / "b_scale_val.json").write_text(json.dumps(
                {"split": "val", "every": a.every, "radius_px": RADIUS_PX,
                 "results": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
