"""Flow samples (model D, the product settings) on the tick frames of DroneCrowd clips (decision 0038).

    python eval/risk_flow_extract.py --split train --out data/outputs/risk_g/dc_flow_train.json

Writes {clip_id: {"flow": samples, "units": ...}}. CPU only (OpenCV Farneback).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "src"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "val", "test"], required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    from sentinel_ml.flow.layer import FlowModule, load_flow_config
    from sentinel_ml.localization import data as D
    from sentinel_ml.pipeline.registry import CONFIGS

    cfg, fb = load_flow_config(CONFIGS / "flow_layer.yaml")
    data = D.dataset_from_config(D.load_config(ROOT / "ml/configs/dronecrowd_data.yaml"), a.split)
    by_clip: dict[int, dict[int, object]] = {}
    for ref in data.refs:
        by_clip.setdefault(ref.clip, {})[ref.frame_id] = ref
    out = {}
    for number in sorted(by_clip):
        refs = by_clip[number]
        m = FlowModule(cfg, fb, 25.0)
        for f in sorted(refs):
            if f % cfg.every in (0, cfg.gap) and f in refs:
                m.process(f, cv2.imread(str(refs[f].image_path)))
        out[f"clip_{number:03d}"] = {"flow": m.samples, "units": m.units}
        print(number, len(m.samples), flush=True)
    a.out.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
