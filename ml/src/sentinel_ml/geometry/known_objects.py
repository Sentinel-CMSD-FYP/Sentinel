"""Run the COCO detector on sampled frames and fit the clip's ground scale (decision 0035 s. 11).

``measure_clip`` reads a clip's video, runs YOLO26 (COCO) on one frame per ``every_s`` seconds for
people, cars, trucks and buses, and returns the ``scale_fits`` for the clip.json camera block with
the detections they rest on. Fitting is ``scale_estimate.scale_fits``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from .scale_estimate import scale_fits

logger = logging.getLogger(__name__)
KINDS = ("person", "car", "truck", "bus")
VEHICLE_IMGSZ = 1920  # a second, smaller pass for vehicles on frames larger than this


@dataclass(frozen=True)
class GroundScaleConfig:
    weights: str
    every_s: float = 1.0
    imgsz: int = 0  # 0: the frame's own long side, at most max_imgsz
    max_imgsz: int = 3840
    conf: float = 0.35
    window_s: float = 10.0
    change: float = 0.15
    hfov_deg: float = 84.0
    min_objects: int = 15
    device: str = "cuda"

    @classmethod
    def from_yaml(cls, path: Path) -> GroundScaleConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown ground scale keys {sorted(unknown)}")
        return cls(**raw)


def detect(frames, fps: float, cfg: GroundScaleConfig, device: str | None = None
           ) -> dict[int, list[tuple[float, float, float, float, str]]]:
    """``{frame_id: [(x0, y0, x1, y1, kind), ...]}`` on one frame per ``cfg.every_s`` seconds.

    ``frames`` yields BGR frames in order (frame ids count from 0).
    """
    from ultralytics import YOLO

    model = YOLO(cfg.weights)
    keep = [k for k, n in model.names.items() if n in KINDS]
    step = max(1, round(cfg.every_s * fps))
    dev = device or cfg.device
    out = {}
    for fid, frame in enumerate(frames):
        if fid % step or frame is None:
            continue
        # at the frame's own size: downscaling a 4K view loses the small people in the crowd and
        # leaves the large ones at its edges (raised, near), which overstates the scale (0035 s.11)
        imgsz = cfg.imgsz or min(max(frame.shape[:2]), cfg.max_imgsz)
        found = []
        for size in dict.fromkeys((imgsz, min(imgsz, VEHICLE_IMGSZ))):
            r = model.predict(frame, classes=keep, conf=cfg.conf, imgsz=size, device=dev,
                              half=dev != "cpu", verbose=False)[0]
            boxes = r.boxes.xyxy.cpu().numpy()
            kinds = [model.names[int(k)] for k in r.boxes.cls.cpu().numpy()]
            # people only from the full size pass; vehicles from both (a 4K pass finds fewer)
            found += [(*(float(v) for v in b), k) for b, k in zip(boxes, kinds, strict=True)
                      if size == imgsz or k != "person"]
        out[fid] = found
    return out


def sampled_frames(video: str, fps: float, every_s: float):
    """Every frame of ``video`` as ``None`` except one per ``every_s`` seconds, which is decoded:
    ``grab`` skips the colour conversion of the others, so a long 4K video stays quick."""
    import cv2

    step = max(1, round(every_s * fps))
    cap = cv2.VideoCapture(str(video))
    try:
        fid = 0
        while cap.grab():
            if fid % step == 0:
                ok, frame = cap.retrieve()
                yield frame if ok else None
            else:
                yield None
            fid += 1
    finally:
        cap.release()


def measure_clip(frames, fps: float, frame_size: tuple[int, int], cfg: GroundScaleConfig,
                 device: str | None = None) -> tuple[list[dict], dict]:
    """(``scale_fits``, summary) for one clip; the fits are empty when too few objects show."""
    start = time.perf_counter()
    dets = detect(frames, fps, cfg, device)
    fits = scale_fits(dets, frame_size, fps, cfg.window_s, cfg.change, cfg.hfov_deg,
                      cfg.min_objects)
    counts = {k: sum(d[4] == k for v in dets.values() for d in v) for k in KINDS}
    summary = {"frames": len(dets), "objects": counts, "fits": len(fits),
               "seconds": round(time.perf_counter() - start, 1)}
    logger.info("ground scale: %s", summary)
    return fits, summary
