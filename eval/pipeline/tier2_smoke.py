"""Run the real models up to the risk layer on one DroneCrowd val clip and check the output.

A wiring check, not a measurement: it fails if a layer is missing or malformed, or if no zone is
ever scored. A clip needs at least 256 frames for a first scored tick (decision 0027), so the
default is a whole 300-frame clip. Model C (infrastructure) is not part of the risk chain.

    PYTHONPATH=ml/src python eval/pipeline/tier2_smoke.py --out data/outputs/smoke/risk.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sentinel_ml.localization import data as D
from sentinel_ml.pipeline import run_clip
from sentinel_ml.pipeline.registry import build_modules
from sentinel_ml.risk.module import FIELDS

ROOT = Path(__file__).resolve().parents[2]


def check_risk(layer: dict, n_frames: int) -> list[str]:
    """Problems in a risk layer made from ``n_frames`` frames; an empty list means it is fine."""
    problems = []
    shape = (layer["grid"]["rows"], layer["grid"]["cols"])
    ticks = [str(f) for f in range(5, n_frames, layer["max_age_frames"])]
    if list(layer["frames"]) != ticks:
        problems.append(f"ticks are {list(layer['frames'])}, expected {ticks}")
    for key, sample in layer["frames"].items():
        if set(sample) != {"valid", *FIELDS}:
            problems.append(f"tick {key}: fields {sorted(sample)}")
            continue
        arrays = {k: np.asarray(v, float) for k, v in sample.items()}
        if any(a.shape != shape or not np.isfinite(a).all() for a in arrays.values()):
            problems.append(f"tick {key}: a field is not a finite {shape} array")
            continue
        if ((arrays["risk"] < 0) | (arrays["risk"] > 1)).any():
            problems.append(f"tick {key}: risk outside 0 to 1")
        if (arrays["flag"].astype(bool) & ~arrays["valid"].astype(bool)).any():
            problems.append(f"tick {key}: an unscored zone is flagged")
    if not any(np.sum(s.get("valid", 0)) for s in layer["frames"].values()):
        problems.append("no zone was ever scored")
    return problems


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, default=ROOT / "ml/configs/dronecrowd_data.yaml")
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True, help="where to write the risk layer")
    a = p.parse_args()
    data = D.dataset_from_config(D.load_config(a.config), "val")
    clip = data.refs[0].clip
    refs = [r for r in data.refs if r.clip == clip][: a.frames]
    if not refs:
        raise SystemExit("the val split has no frames")

    def frames():
        import cv2

        for r in refs:
            image = cv2.imread(str(r.image_path))
            if image is None:
                raise FileNotFoundError(r.image_path)
            yield r.frame_id, image

    modules = build_modules(["risk"], device=a.device, fps=25.0)
    times: dict[str, float] = {}
    start = time.perf_counter()
    layers = run_clip(frames(), modules, refs[0].clip_id, times)
    wall = time.perf_counter() - start
    risk = layers["risk"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(risk))
    scored = {k: int(np.sum(s["valid"])) for k, s in risk["frames"].items()}
    stop_go = int(sum(np.sum(s["stop_go_valid"]) for s in risk["frames"].values()))
    print(f"{refs[0].clip_id}: {len(refs)} frames, {wall:.1f} s, per module "
          + ", ".join(f"{k} {v:.1f} s" for k, v in times.items()))
    print(f"layers {sorted(layers)}; scored zones per tick {scored}; stop_go zone-ticks {stop_go}; "
          f"flagged zone-ticks {int(sum(np.sum(s['flag']) for s in risk['frames'].values()))}")
    problems = check_risk(risk, len(refs))
    if problems:
        raise SystemExit("FAIL: " + "; ".join(problems))
    print("risk layer checks passed")


if __name__ == "__main__":
    main()
