"""Risk from a clip's stored layers, without running the models again (decision 0035 s. 11).

``run_models --modules risk`` runs A, B, D and E again to feed risk. To compare risk settings
(here the assumed camera against the measured ground scale) the stored density, flow, points and
tracks layers are replayed instead: each tick frame gets the samples a live run would have had.
Stop and go needs D's camera shifts, which the flow layer does not store, so it is left out
here (it does not enter the rule score).

    python eval/risk_replay.py --clips real01,real02,real03,real04 \\
        --out data/outputs/real_footage/risk_ground_scale.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CLIPS_ROOT = Path(os.environ.get("CLIPS_ROOT", REPO / "data" / "samples"))


class Stored:
    """A finished module, as risk sees it, filled from a stored layer up to a frame."""

    def __init__(self, layer: dict, **attrs) -> None:
        self.frames = sorted(layer["frames"].items(), key=lambda kv: int(kv[0]))
        self.samples: dict = {}
        self._i = 0
        for k, v in attrs.items():
            setattr(self, k, v)

    def advance(self, t: int) -> None:
        while self._i < len(self.frames) and int(self.frames[self._i][0]) <= t:
            k, v = self.frames[self._i]
            self.samples[k] = v
            self._i += 1


def replay(clip_id: str, camera: dict | None) -> dict:
    from sentinel_ml.features import FeatureConfig
    from sentinel_ml.flow.layer import load_flow_config
    from sentinel_ml.pipeline.registry import CONFIGS, _from_repo
    from sentinel_ml.risk import RuleConfig, ScorerConfig, build_scorer
    from sentinel_ml.risk.module import RiskModule

    d = CLIPS_ROOT / clip_id
    clip = json.loads((d / "clip.json").read_text())
    lay = {n: json.loads((d / "layers" / f"{n}.json").read_text())
           for n in ("density", "flow", "points", "tracks")}
    cfg = FeatureConfig.from_yaml(CONFIGS / "risk.yaml")  # as the registry builds risk
    rule = RuleConfig.from_yaml(CONFIGS / "risk_score.yaml")
    scorer_cfg = ScorerConfig.from_yaml(CONFIGS / "risk_scorer.yaml")
    scorer = build_scorer(scorer_cfg, resolve=_from_repo, critical=rule.critical_density)
    if scorer is not None and scorer_cfg.threshold is not None:
        from dataclasses import replace

        rule = replace(rule, threshold=scorer_cfg.threshold)
    flow_cfg, _ = load_flow_config(CONFIGS / "flow_layer.yaml")
    density = Stored(lay["density"], cfg=SimpleNamespace(max_age_frames=lay["density"]
                                                            ["max_age_frames"]))
    flow = Stored(lay["flow"], units=lay["flow"]["units"], every=cfg.every,
                  cfg=SimpleNamespace(gap=flow_cfg.gap), camera=None)
    points = Stored(lay["points"], cfg=SimpleNamespace(max_age_frames=lay["points"]
                                                          ["max_age_frames"]))
    risk = RiskModule(density, flow, points, None, cfg, rule, clip["fps"], camera, scorer)
    w, h = clip["frame_size"]
    frame = np.zeros((h, w, 1), np.uint8)
    start = time.perf_counter()
    for t in range(clip["n_frames"]):
        if not risk.wants(t):
            continue
        for m in (density, flow, points):
            m.advance(t)
        risk.process(t, frame)
    out = risk.layer(clip_id)
    out["seconds"] = round(time.perf_counter() - start, 2)
    return out


def summary(doc: dict) -> dict:
    ks = sorted(doc["frames"], key=int)
    f = doc["frames"]
    valid = np.array([f[k]["valid"] for k in ks], bool)
    risk = np.array([f[k]["risk"] for k in ks], float)
    flag = np.array([f[k]["flag"] for k in ks], int)
    dens = np.array([f[k]["why_density"] for k in ks], float)
    r = risk[valid]
    return {"geometry": doc.get("geometry"), "ticks": len(ks), "scored_zone_ticks": int(valid.sum()),
            "risk_p95": round(float(np.percentile(r, 95)), 3) if r.size else None,
            "risk_max": round(float(r.max()), 3) if r.size else None,
            "flagged_zone_ticks": int(flag.sum()),
            "ticks_with_a_flag": int((flag.reshape(len(ks), -1).sum(1) > 0).sum()),
            "zones_ever_flagged": int((flag.sum(0) > 0).sum()),
            "why_density_p95": round(float(np.percentile(dens[valid], 95)), 3) if r.size else None,
            "seconds": doc.get("seconds")}


def write_layer(clip_id: str, doc: dict) -> None:
    """Replace the clip's risk layer through add_layer, which checks it against the schema."""
    import importlib.util
    import tempfile

    spec = importlib.util.spec_from_file_location("add_layer", REPO / "docs" / "layers" /
                                                  "add_layer.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    doc = {k: v for k, v in doc.items() if k != "seconds"}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "risk.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        print(tool.add_layer(CLIPS_ROOT / clip_id, path, replace=True))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--clips", required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--write", action="store_true",
                   help="replace each clip's risk layer with the one made with its camera block")
    a = p.parse_args()
    out = {}
    for c in a.clips.split(","):
        camera = json.loads((CLIPS_ROOT / c / "clip.json").read_text()).get("camera")
        assumed = {k: v for k, v in (camera or {}).items() if k not in ("scale_fits",)}
        measured = replay(c, camera)
        out[c] = {"assumed_60m": summary(replay(c, assumed or None)), "measured": summary(measured)}
        if a.write:
            write_layer(c, measured)
        print(c, json.dumps(out[c]), flush=True)
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
