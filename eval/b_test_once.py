"""Model B point F1 on the DroneCrowd TEST split, once, at the threshold frozen on val (decision 0010).

    python eval/b_test_once.py --config ml/configs/infer_b.yaml --checkpoint e5=<path> --threshold 0.20 --out <dir>

Refuses to run again when the result file exists. Every n-th frame, as the val comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import yaml
from point_metrics import Counts, filter_by_score, frame_counts, precision_recall_f1

from sentinel_ml.localization import data as D

RADIUS_PX = 10.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", required=True, help="name=path")
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    from sentinel_ml.localization.infer import DotDetector

    name, _, path = a.checkpoint.partition("=")
    target = a.out / f"b_test_{name}.json"
    if target.exists():
        raise SystemExit(f"{target} exists: test is scored once per frozen config")
    cfg = yaml.safe_load(a.config.read_text())
    refs = D.dataset_from_config(D.load_config(Path(cfg["data_config"])), "test").refs[:: a.every]
    det = DotDetector({**cfg, "checkpoint": path}, a.device)
    tp = fp = fn = 0
    for ref in refs:
        bgr = cv2.imread(str(ref.image_path))
        gt, _ = D.load_gt(ref.gt_path)
        found = det(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        c = frame_counts(filter_by_score(found, a.threshold), gt, RADIUS_PX)
        tp, fp, fn = tp + c.tp, fp + c.fp, fn + c.fn
    res = {"model": name, "split": "test", "threshold": a.threshold, "every": a.every, "frames": len(refs),
           **precision_recall_f1(Counts(tp=tp, fp=fp, fn=fn))}
    a.out.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
