"""Per tick zone features of the four real clips, from their stored layers (decision 0037).

Replays the stored density, flow and points layers through the risk module with a recording scorer
(``eval/risk_replay.py``), and saves one row per clip, tick and zone: the eight features with their
validity, the count source, and the density the points layer gives at the same tick.

    python eval/risk_dataset.py --clips real01,real02,real03,real04 --out data/outputs/risk_g/dataset.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import risk_replay as RR
from sentinel_ml.features import FEATURE_NAMES


def collect(clip_id: str) -> dict:
    from sentinel_ml.features import FeatureConfig
    from sentinel_ml.flow.layer import load_flow_config
    from sentinel_ml.pipeline.registry import CONFIGS
    from sentinel_ml.risk import RuleConfig
    from sentinel_ml.risk.module import RiskModule

    d = RR.CLIPS_ROOT / clip_id
    clip = json.loads((d / "clip.json").read_text())
    lay = {n: json.loads((d / "layers" / f"{n}.json").read_text()) for n in ("density", "flow", "points")}
    cfg = FeatureConfig.from_yaml(CONFIGS / "risk.yaml")
    rule = RuleConfig.from_yaml(CONFIGS / "risk_score.yaml")
    flow_cfg, _ = load_flow_config(CONFIGS / "flow_layer.yaml")
    density = RR.Stored(lay["density"], cfg=SimpleNamespace(max_age_frames=lay["density"]["max_age_frames"]))
    flow = RR.Stored(lay["flow"], units=lay["flow"]["units"], every=cfg.every, cfg=SimpleNamespace(gap=flow_cfg.gap), camera=None)
    points = RR.Stored(lay["points"], cfg=SimpleNamespace(max_age_frames=lay["points"]["max_age_frames"]))
    rows: list[dict] = []

    def recorder(values, valid):
        rows.append({"values": {k: np.array(v) for k, v in values.items()}, "valid": {k: np.array(v) for k, v in valid.items()}})
        return np.zeros(next(iter(values.values())).shape), {n: np.zeros(next(iter(values.values())).shape) for n in FEATURE_NAMES}

    camera = clip.get("camera")
    risk = RiskModule(density, flow, points, None, cfg, rule, clip["fps"], camera, recorder)
    w, h = clip["frame_size"]
    frame = np.zeros((h, w, 1), np.uint8)
    frames = []
    for t in range(clip["n_frames"]):
        if not risk.wants(t):
            continue
        for m in (density, flow, points):
            m.advance(t)
        risk.process(t, frame)
        frames.append(t)
    n = len(rows)
    X = np.full((n, cfg.rows * cfg.cols, len(FEATURE_NAMES)), np.nan)
    for i, r in enumerate(rows):
        for j, name in enumerate(FEATURE_NAMES):
            if name in r["values"]:
                X[i, :, j] = np.where(r["valid"][name], r["values"][name], np.nan).ravel()
    return {"X": X, "frames": np.array(frames), "fps": clip["fps"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clips", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = {}
    for c in a.clips.split(","):
        r = collect(c)
        out[f"{c}_X"], out[f"{c}_frames"] = r["X"], r["frames"]
        print(c, r["X"].shape, "fps", round(r["fps"], 2), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out, feature_names=np.array(FEATURE_NAMES))


if __name__ == "__main__":
    main()
