"""Experiment 4h (decision 0035): how much a hovering drone moves, measured on DroneCrowd.

Runs the flow layer's camera fit (``FlowModule``, the same settings as the product) over the
DroneCrowd train and val clips (frames as images, 25 fps) and writes, per flow sample, the camera
shift as a share of the frame width per second, the zoom and the rotation per second. The flow
layer was built and checked on this footage, so the spread of these values is the range of
camera motion it is known to handle; ``summary`` gives the percentiles the gate is set from.

    python eval/camera_envelope.py --out data/outputs/real_footage/camera_envelope.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FPS = 25.0


def residual(sample: dict | None, width: int, fps: float) -> float | None:
    """Median cell speed left after camera removal, in frame widths per second."""
    if sample is None:
        return None
    speed, valid = np.asarray(sample["speed"], float), np.asarray(sample["valid"], bool)
    return float(np.median(speed[valid])) * fps / width if valid.any() else None


def motion(info: dict, width: int, fps: float) -> dict:
    """Camera motion of one sample in resolution free units."""
    shift = float(np.hypot(info["shift_x_px_per_frame"], info["shift_y_px_per_frame"]))
    return {"shift_widths_per_s": shift * fps / width,
            "zoom_percent_per_s": abs(info["zoom_percent_per_s"]),
            "rotation_deg_per_s": abs(info["rotation_deg_per_s"]),
            "inlier_fraction": info["inlier_fraction"]}


def main() -> None:
    import cv2
    import yaml
    from sentinel_ml.flow.layer import FlowModule, load_flow_config
    from sentinel_ml.pipeline.registry import CONFIGS

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = yaml.safe_load((REPO / "ml" / "configs" / "dronecrowd_data.yaml").read_text())
    split = json.loads((REPO / data["manifest"]).read_text())
    images = REPO / data["root"] / data["train_dir"] / "images"
    cfg, farneback = load_flow_config(CONFIGS / "flow_layer.yaml")
    rows = []
    for clip in range(1, 200):
        paths = sorted(images.glob(f"img{clip:03d}*.jpg"))
        if len(paths) < 2:
            continue
        m = FlowModule(cfg, farneback, FPS)
        width = None
        for fid, path in enumerate(paths):
            if m.wants(fid):
                frame = cv2.imread(str(path))
                width = frame.shape[1]
                m.process(fid, frame)
        for at, (cam, _) in m.camera.items():
            rows.append({"clip": clip, "split": "val" if clip in split["val"] else "train",
                         "at": int(at), **motion(cam.per_second(cfg.gap, FPS), width, FPS),
                         "residual_widths_per_s": residual(m.samples.get(at), width, FPS)})
        print(clip, len(m.camera), flush=True)
    keys = ["shift_widths_per_s", "zoom_percent_per_s", "rotation_deg_per_s", "residual_widths_per_s"]
    summary = {k: {f"p{q}": float(np.percentile([r[k] for r in rows if r[k] is not None], q))
                   for q in (50, 95, 99, 100)} for k in keys}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"samples": len(rows), "summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
