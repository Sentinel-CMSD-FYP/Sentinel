"""Cost of the CPU side of a live stream, per frame (sprint tasks p3 and m3).

Times, on real DroneCrowd frames, what the reader thread does for every frame (recording through
x264 at several presets, preview resize + JPEG) and what the flow module does per sample (at
several downscales). Prints a table; nothing here needs the GPU or any weights.

    python eval/pipeline/cpu_side_bench.py --seq 011 --frames 150 \
        --images /srv/sentinel/datasets/dronecrowd/test_data-001/test_data/images
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from sentinel_ml.flow.sources import open_frames


def load(images: Path, seq: str, n: int) -> list[np.ndarray]:
    frames, _, _ = open_frames(images, seq=seq)
    out = []
    for f in frames:
        out.append(f)
        if len(out) == n:
            break
    return out


def record(frames, preset: str, threads: int = 0) -> float:
    """Seconds per frame to push ``frames`` through ffmpeg/x264 (the Recorder's command)."""
    import imageio_ffmpeg
    h, w = frames[0].shape[:2]
    out = Path(tempfile.mkdtemp()) / "bench.mp4"
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "25", "-i", "-", "-c:v", "libx264",
           "-preset", preset, "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    if threads:
        cmd += ["-threads", str(threads)]
    p = subprocess.Popen(cmd + [str(out)], stdin=subprocess.PIPE)
    t = time.perf_counter()
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()
    dt = (time.perf_counter() - t) / len(frames)
    out.unlink(missing_ok=True)
    out.parent.rmdir()
    return dt


def preview(frames) -> float:
    t = time.perf_counter()
    for f in frames:
        g = cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return (time.perf_counter() - t) / len(frames)


def flow(frames, downscale: float) -> float:
    from dataclasses import replace

    from sentinel_ml.flow.layer import FlowModule, load_flow_config
    from sentinel_ml.pipeline.registry import CONFIGS
    cfg, fb = load_flow_config(CONFIGS / "flow_layer.yaml")
    m = FlowModule(replace(cfg, every=25), replace(fb, downscale=downscale), 25.0)
    t = time.perf_counter()
    n = 0
    for i, f in enumerate(frames):
        if m.wants(i) or (i % 25 == cfg.gap):
            m.process(i, f)
            n += 1
    dt = time.perf_counter() - t
    return dt / max(len(m.samples), 1)


def parallel(fn, frames, k: int) -> float:
    """Wall seconds per frame per stream when ``k`` streams run ``fn`` at once."""
    res = [0.0] * k

    def run(i):
        res[i] = fn(frames)
    ths = [threading.Thread(target=run, args=(i,)) for i in range(k)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    return float(np.mean(res))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--seq", default="011")
    ap.add_argument("--frames", type=int, default=150)
    a = ap.parse_args()
    frames = load(a.images, a.seq, a.frames)
    print(f"{len(frames)} frames {frames[0].shape[1]}x{frames[0].shape[0]}, 25 fps budget = 40 ms")
    print("\nrecording through x264 (ms per frame; streams run at once)")
    for preset in ("veryfast", "superfast", "ultrafast"):
        row = [f"{parallel(lambda fr, p=preset: record(fr, p), frames, k) * 1000:6.1f}"
               for k in (1, 3, 4)]
        print(f"  {preset:10s} 1 stream {row[0]}   3 streams {row[1]}   4 streams {row[2]}")
    print(f"\npreview resize+JPEG: {preview(frames) * 1000:.1f} ms per frame")
    print("\nflow, ms per sample (one sample per second)")
    for d in (0.5, 0.35, 0.25):
        print(f"  downscale {d}: {flow(frames, d) * 1000:.1f} ms")


if __name__ == "__main__":
    main()
