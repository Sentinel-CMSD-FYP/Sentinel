"""Checks of the measured ground scale (decision 0035 section 11) against what it was not fitted on.

For each clip with ``camera.scale_fits`` in clip.json: the people per m2 that the labelled crop
counts (``eval/labels/real_footage``) imply over each crop's ground area (a crowd above about 7
people/m2 for a whole crop is not physical), the frame width at the middle row, and for real03
the widths of two vehicles measured by hand on frame 225 (a car seen along the road, about 1.8 m
wide, at row 1090 and 222 px; the ambulance seen from behind, about 2.0 m, at row 2024, 338 px).

    python eval/scale_check.py --out data/outputs/real_footage/scale_check.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CLIPS_ROOT = Path(os.environ.get("CLIPS_ROOT", REPO / "data" / "samples"))
LABELS = REPO / "eval" / "labels" / "real_footage"
VEHICLES = {"real03": [("car seen along the road", 1090, 222, 1.8),
                       ("ambulance from behind", 2024, 338, 2.0)]}


def crop_area_m2(fit, box) -> float:
    _, y, w, h = box
    ys = np.arange(y, y + h) + 0.5
    s = fit.px_per_m(ys)
    return float(np.nansum(w / s / (s * fit.depth_factor(ys))))


def main() -> None:
    from sentinel_ml.geometry.scale_estimate import ScaleFit

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--clips", default="real01,real02,real03,real04")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    crops = json.loads((LABELS / "crops.json").read_text())["crops"]
    counts = json.loads((LABELS / "counts_claude.json").read_text())["crops"]
    out = {}
    for c in a.clips.split(","):
        clip = json.loads((CLIPS_ROOT / c / "clip.json").read_text())
        fits = [(f["start"], ScaleFit.from_dict(f)) for f in clip["camera"]["scale_fits"]]
        w, h = clip["frame_size"]

        def at(frame: int, fits=fits):
            return [f for s, f in fits if s <= frame][-1]
        dens = [counts[cr["crop_id"]]["count"] / crop_area_m2(at(cr["frame"]), cr["box"])
                for cr in crops if cr["clip_id"] == c]
        mid = [round(w / float(f.px_per_m(h / 2)), 1) for _, f in fits]
        row = {"fits": len(fits), "frame_width_mid_m": mid,
               "crop_people_per_m2": {"median": round(float(np.median(dens)), 2),
                                      "max": round(float(np.max(dens)), 2)}}
        for name, y, px, true in VEHICLES.get(c, []):
            row[name] = {"measured_m": round(px / float(at(225).px_per_m(y)), 2), "about_m": true}
        out[c] = row
        print(c, json.dumps(row))
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
