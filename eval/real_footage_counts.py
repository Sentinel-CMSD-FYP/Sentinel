"""Count error of the models on the labelled real footage crops (decision 0035, phase 2 and 4).

Reads the crop manifest and the counts (``eval/labels/real_footage``), and for each crop the
people the models report inside the crop box on that frame:

* A (density): the layer's zone counts, each zone weighted by the share of its area inside the box
  (people are taken as spread evenly over a zone).
* B (points): the layer's points inside the box (released weights), and the epoch 5 points kept by
  ``eval/real_footage.py points`` on the same frames, when present.

Metrics per clip and per split: MAE, mean error (bias: positive means the model counts more),
mean relative error. The labels are Claude's rough counts until Ahmar's head points replace them,
so there is no F1 here.

    python eval/real_footage_counts.py --split dev --out data/outputs/real_footage/counts_dev.json

The held out clips (real03, real04) are scored once per frozen configuration:
``--split held_out --config <name>`` records the name in ``held_out_scored.json`` and refuses the
same name a second time.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CLIPS_ROOT = Path(os.environ.get("CLIPS_ROOT", REPO / "data" / "samples"))
LABELS = REPO / "eval" / "labels" / "real_footage"
OUTPUTS = REPO / "data" / "outputs" / "real_footage"
SPLITS = {"dev": ("real01", "real02"), "held_out": ("real03", "real04")}
LOG = LABELS / "held_out_scored.json"


def zone_share(box: list[int], size: tuple[int, int], rows: int, cols: int) -> np.ndarray:
    """(rows, cols) share of each zone's area that lies inside ``box`` = [x, y, w, h]."""
    w, h = size
    x0, y0, bw, bh = box
    xe = np.linspace(0, w, cols + 1)
    ye = np.linspace(0, h, rows + 1)
    ox = np.clip(np.minimum(xe[1:], x0 + bw) - np.maximum(xe[:-1], x0), 0, None) / np.diff(xe)
    oy = np.clip(np.minimum(ye[1:], y0 + bh) - np.maximum(ye[:-1], y0), 0, None) / np.diff(ye)
    return np.outer(oy, ox)


def points_in(points, box: list[int]) -> int:
    x0, y0, bw, bh = box
    return sum(1 for p in points if x0 <= p[0] < x0 + bw and y0 <= p[1] < y0 + bh)


def model_counts(crop: dict) -> dict:
    d = CLIPS_ROOT / crop["clip_id"]
    clip = json.loads((d / "clip.json").read_text())
    size = tuple(clip["frame_size"])
    fid, box = crop["frame"], crop["box"]
    out = {}
    dens = json.loads((d / "layers" / "density.json").read_text())
    sample = dens["frames"].get(str(fid // 25 * 25))
    if sample is not None:
        grid = np.asarray(sample["density"], float)
        out["A"] = float((grid * zone_share(box, size, *grid.shape)).sum())
    pts = json.loads((d / "layers" / "points.json").read_text())["frames"].get(str(fid))
    if pts is not None:
        out["B_released"] = points_in(pts, box)
    e5 = OUTPUTS / f"{crop['clip_id']}_points_e5.json"
    if e5.is_file():
        kept = json.loads(e5.read_text())["points"].get(str(fid))
        if kept is not None:
            out["B_e5"] = points_in(kept, box)
    return out


def errors(truth: list[float], pred: list[float]) -> dict:
    t, p = np.asarray(truth, float), np.asarray(pred, float)
    rel = [abs(b - a) / a for a, b in zip(t, p, strict=True) if a > 0]
    return {"n": len(t), "mae": round(float(np.abs(p - t).mean()), 1),
            "bias": round(float((p - t).mean()), 1),
            "mean_relative_error": round(float(np.mean(rel)), 3) if rel else None,
            "total_truth": int(t.sum()), "total_model": round(float(p.sum()), 1)}


def evaluate(split: str) -> dict:
    crops = json.loads((LABELS / "crops.json").read_text())["crops"]
    labels = json.loads((LABELS / "counts_claude.json").read_text())
    rows = []
    for c in crops:
        if c["clip_id"] not in SPLITS[split]:
            continue
        rows.append({"crop_id": c["crop_id"], "clip_id": c["clip_id"], "chosen": c["chosen"],
                     "truth": labels["crops"][c["crop_id"]]["count"], **model_counts(c)})
    models = [m for m in ("A", "B_released", "B_e5") if all(m in r for r in rows)]
    summary = {}
    for scope in (*SPLITS[split], "all"):
        part = [r for r in rows if scope in ("all", r["clip_id"])]
        summary[scope] = {m: errors([r["truth"] for r in part], [r[m] for r in part])
                          for m in models}
    return {"split": split, "labels": labels["annotator"], "crops": rows, "summary": summary}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--split", choices=sorted(SPLITS), default="dev")
    p.add_argument("--config", help="name of the frozen configuration (needed for held_out)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.split == "held_out":
        if not a.config:
            raise SystemExit("held_out needs --config <name of the frozen configuration>")
        log = json.loads(LOG.read_text()) if LOG.is_file() else []
        if any(e["config"] == a.config for e in log):
            raise SystemExit(f"held out clips were already scored for config {a.config!r}; "
                             "a second scoring of the same config is not allowed")
    result = evaluate(a.split)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    if a.split == "held_out":
        log.append({"config": a.config, "date": datetime.now(UTC).isoformat(timespec="seconds"),
                    "summary": result["summary"]})
        LOG.write_text(json.dumps(log, indent=1) + "\n")
    for r in result["crops"]:
        print(r)
    for scope, ms in result["summary"].items():
        for m, e in ms.items():
            print(scope, m, e)


if __name__ == "__main__":
    main()
