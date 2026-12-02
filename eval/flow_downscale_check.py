"""Cost and quality of a cheaper flow (a cap on the flow image width) on the four real clips (decision 0036, latency).

Flow (Farneback on the CPU) is computed at several width caps on the first ``--seconds`` of each
clip at 1 Hz, exactly as the live stream does (``flow_layer.yaml`` settings, camera motion
removed). The reference is the live setting, downscale 0.5 and no cap. Reported per downscale: milliseconds
per sample, and against the reference the correlation and mean absolute difference of the cell
velocities (u, v) and of the cell speed. A measurement only: nothing is selected here.

    python eval/flow_downscale_check.py --clips-root <CLIPS_ROOT> --max-width 0 960 640 480
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from itertools import islice
from pathlib import Path

import numpy as np

from sentinel_ml.flow.farneback import FarnebackConfig
from sentinel_ml.flow.layer import FlowModule, load_flow_config
from sentinel_ml.flow.sources import open_frames
from sentinel_ml.pipeline import run_clip


def run(video: Path, max_width: int, seconds: int, cfg_path: Path):
    cfg, fb = load_flow_config(cfg_path)
    frames, fps, _ = open_frames(video)
    module = FlowModule(replace(cfg, every=round(fps)), replace(fb, max_width=max_width or None), fps=fps)
    n = round(fps * seconds)
    times: dict[str, float] = {}
    layers = run_clip(enumerate(islice(frames, n)), [module], "chk", times=times)
    keys = layers["flow"]["frames"]
    return layers["flow"], times.get("flow", 0.0), len(keys)


def cell_values(layer: dict) -> dict[str, np.ndarray]:
    out = {}
    for name in ("u", "v", "speed"):
        rows = []
        for key in sorted(layer["frames"], key=int):
            fr = layer["frames"][key]
            rows.append(np.array(fr[name], dtype=float))
        out[name] = np.stack(rows) if rows else np.empty((0,))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-root", type=Path, required=True)
    ap.add_argument("--clips", nargs="+", default=["real01", "real02", "real03", "real04"])
    ap.add_argument("--max-width", type=int, nargs="+", default=[0, 960, 640, 480],
                    help="widest flow image in px; 0 = no cap, the live setting (first is the reference)")
    ap.add_argument("--seconds", type=int, default=20)
    ap.add_argument("--config", type=Path, default=Path("ml/configs/flow_layer.yaml"))
    a = ap.parse_args()
    ref_w = a.max_width[0]
    print(f"reference max width {ref_w}; seconds {a.seconds}")
    print("clip, max width, ms per sample, corr u, corr v, MAE speed (m/s or px/frame), ref mean speed")
    for clip in a.clips:
        video = a.clips_root / clip / "video.mp4"
        ref, ref_t, n = run(video, ref_w, a.seconds, a.config)
        rv = cell_values(ref)
        for d in a.max_width:
            layer, t, n = (ref, ref_t, n) if d == ref_w else run(video, d, a.seconds, a.config)
            v = cell_values(layer)
            ok = ~np.isnan(rv["u"]) & ~np.isnan(v["u"])
            cu = float(np.corrcoef(rv["u"][ok], v["u"][ok])[0, 1]) if ok.sum() > 2 else float("nan")
            cv = float(np.corrcoef(rv["v"][ok], v["v"][ok])[0, 1]) if ok.sum() > 2 else float("nan")
            mae = float(np.nanmean(np.abs(rv["speed"] - v["speed"])))
            print(f"{clip}, {d}, {1000 * t / max(1, n):.0f}, {cu:.3f}, {cv:.3f}, {mae:.4f}, "
                  f"{float(np.nanmean(rv['speed'])):.4f}")


if __name__ == "__main__":
    main()
