"""Score Model A weights on JHU-CROWD++ test (labels public), bucketed by people per image.

Run once per frozen weights file (decision 0040). Buckets follow decision 0005 (sparse under 100,
moderate 100 to 200, dense over 200) plus a very dense bucket over 1000.

    infra/pc/gpu-job.sh python eval/density_dmcount/score_jhu.py \
        --weights data/weights/dmcount/finetune_e4.pth --weights runs/density_jhu/best.pth \
        --out data/outputs/density_jhu/test_scores.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune_jhu import JHUFrames
from sentinel_ml.density.dmcount import DMCountNet
from sentinel_ml.density.train import FullFrames, validate

BUCKETS = (("sparse", 0, 100), ("moderate", 100, 200), ("dense", 200, 1000), ("very_dense", 1000, 10**9))


def summarize(rows: list[dict]) -> dict:
    out = {}
    for name, lo, hi in (("all", 0, 10**9), *BUCKETS):
        r = [x for x in rows if lo <= x["gt"] < hi]
        if not r:
            continue
        err = np.array([x["pred"] - x["gt"] for x in r])
        gt = np.array([x["gt"] for x in r], float)
        out[name] = {"images": len(r), "mae": round(float(np.abs(err).mean()), 1),
                     "rmse": round(float(np.sqrt((err**2).mean())), 1),
                     "mean_rel_pct": round(float((np.abs(err) / np.maximum(gt, 1)).mean() * 100), 1),
                     "bias_pct": round(float(err.sum() / gt.sum() * 100), 1)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", type=Path, action="append", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ds = JHUFrames(a.split)
    dl = DataLoader(FullFrames(ds), batch_size=1, num_workers=4)
    result = {}
    for w in a.weights:
        model = DMCountNet().cuda()
        model.load_state_dict(torch.load(w, map_location="cuda", weights_only=True), strict=True)
        _, rows = validate(model, dl, torch.device("cuda"))
        result[str(w)] = summarize(rows)
        print(w, json.dumps(result[str(w)]), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"split": a.split, "images": len(ds), "weights": result}, indent=1) + "\n")


if __name__ == "__main__":
    main()
