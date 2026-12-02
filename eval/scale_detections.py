"""Detections of objects of known size for the ground scale (decision 0035 section 11).

Runs the COCO YOLO26 model (``data/weights/yolo26_coco/yolo26s-seg.pt``) on every ``every``th frame
of a clip and saves the person and car boxes, plus trucks and buses (kept for checks only), so the
scale can be fitted and checked on the CPU (``sentinel_ml.geometry.scale_estimate``).

    python eval/scale_detections.py --clips real01,real02,real03,real04 \\
        --out data/outputs/real_footage/scale_detections
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CLIPS_ROOT = Path(os.environ.get("CLIPS_ROOT", REPO / "data" / "samples"))
WEIGHTS = REPO / "data" / "weights" / "yolo26_coco" / "yolo26s-seg.pt"
KINDS = {"person", "car", "truck", "bus"}


def main() -> None:
    import cv2
    from ultralytics import YOLO

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--clips", required=True)
    p.add_argument("--every", type=int, default=25)
    p.add_argument("--imgsz", type=int, default=1920)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    model = YOLO(str(WEIGHTS))
    keep = [k for k, n in model.names.items() if n in KINDS]
    a.out.mkdir(parents=True, exist_ok=True)
    for clip_id in a.clips.split(","):
        d = CLIPS_ROOT / clip_id
        clip = json.loads((d / "clip.json").read_text())
        cap = cv2.VideoCapture(str(d / "video.mp4"))
        frames = {}
        fid = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fid % a.every == 0:
                r = model.predict(frame, classes=keep, conf=a.conf, imgsz=a.imgsz, half=True,
                                  verbose=False)[0]
                frames[str(fid)] = [[*(round(float(v), 1) for v in box), model.names[int(c)],
                                     round(float(s), 3)]
                                    for box, c, s in zip(r.boxes.xyxy.cpu().numpy(),
                                                         r.boxes.cls.cpu().numpy(),
                                                         r.boxes.conf.cpu().numpy(), strict=True)]
            fid += 1
        cap.release()
        out = {"clip_id": clip_id, "fps": clip["fps"], "frame_size": clip["frame_size"],
               "every": a.every, "imgsz": a.imgsz, "conf": a.conf, "frames": frames}
        (a.out / f"{clip_id}.json").write_text(json.dumps(out))
        n = sum(len(v) for v in frames.values())
        print(clip_id, len(frames), "frames,", n, "boxes", flush=True)


if __name__ == "__main__":
    main()
