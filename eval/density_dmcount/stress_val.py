"""Decision 0024: score Model A checkpoints on val, plain and under two fixed changes, and
apply the selection rule. Val only; this script cannot read the test split.

    python eval/density_dmcount/stress_val.py --baseline data/weights/dmcount/finetune_e4.pth \
        --candidates runs/density_aug/*/epoch_*.pth --out runs/density_aug/selection
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from count_error import BINS, bin_of, stats
from sentinel_ml.density import DMCount, DMCountConfig
from sentinel_ml.density.data import load_split_from_config
from sentinel_ml.localization.data import load_gt

REPO = Path(__file__).resolve().parents[2]
DATA_CONFIG = REPO / "ml" / "configs" / "density_data.yaml"
MODEL_CONFIG = REPO / "ml" / "configs" / "density_dmcount.yaml"
VIEWS = ("plain", "zoom", "dark")
ZOOM = 1.6
DARK_GAMMA, DARK_GAIN = 2.2, 0.6
GUARD_POINTS = 2.0  # plain view: no bin may get worse than the baseline by more than this
MIN_GAIN = 1.0  # a winner must lower S by at least this


def make_view(view: str, frame: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, int]:
    """(frame, GT count) of one view of a frame with head ``points`` (x, y in pixels)."""
    if view == "plain":
        return frame, len(points)
    if view == "dark":
        x = (frame.astype(np.float32) / 255.0) ** DARK_GAMMA * DARK_GAIN
        return np.round(x * 255.0).astype(np.uint8), len(points)
    if view != "zoom":
        raise ValueError(f"unknown view {view}")
    h, w = frame.shape[:2]
    cw, ch = round(w / ZOOM), round(h / ZOOM)
    left, top = (w - cw) // 2, (h - ch) // 2
    inside = ((points[:, 0] >= left) & (points[:, 0] < left + cw)
              & (points[:, 1] >= top) & (points[:, 1] < top + ch))
    zoomed = cv2.resize(frame[top:top + ch, left:left + cw], (w, h),
                        interpolation=cv2.INTER_LINEAR)
    return zoomed, int(inside.sum())


def summarise(rows: dict[str, list[dict]], cutoffs: list[int], min_gt: int) -> dict:
    """{view: {bin: mean absolute relative error %}} and S, the mean over the views of
    (sparse + moderate) / 2."""
    views = {}
    for view, frames in rows.items():
        views[view] = {b: stats([r for r in frames if bin_of(r["gt"], cutoffs) == b],
                                min_gt).get("mean_abs_error_pct") for b in BINS}
    missing = [v for v in views if views[v]["sparse"] is None or views[v]["moderate"] is None]
    if missing:
        raise ValueError(f"no sparse or moderate frames in views {missing}")
    score = float(np.mean([(v["sparse"] + v["moderate"]) / 2 for v in views.values()]))
    return {"views": views, "S": score}


def select(baseline: dict, candidates: dict[str, dict]) -> tuple[str | None, dict[str, bool]]:
    """(winner or None, {name: passes the guard}) by the rule of decision 0024."""
    base = baseline["views"]["plain"]
    passes = {name: all(c["views"]["plain"][b] <= base[b] + GUARD_POINTS
                        for b in BINS if base[b] is not None)
              for name, c in candidates.items()}
    allowed = [n for n, ok in passes.items() if ok]
    if not allowed:
        return None, passes
    best = min(allowed, key=lambda n: candidates[n]["S"])
    won = candidates[best]["S"] <= baseline["S"] - MIN_GAIN
    return (best if won else None), passes


def score_weights(weights: Path, ds, cutoffs: list[int], min_gt: int) -> dict:
    cfg = DMCountConfig.from_yaml(MODEL_CONFIG).to_dict()
    cfg["weights"] = str(weights)
    model = DMCount(DMCountConfig(**cfg))
    rows = {v: [] for v in VIEWS}
    for ref in ds.refs:
        frame = cv2.imread(str(ref.image_path))
        if frame is None:
            raise FileNotFoundError(f"cannot read image {ref.image_path}")
        points = load_gt(ref.gt_path)[0]
        for view in VIEWS:
            image, gt = make_view(view, frame, points)
            rows[view].append({"clip": ref.clip, "frame_id": ref.frame_id, "gt": gt,
                               "pred": model.predict(image).count})
    return summarise(rows, cutoffs, min_gt)


def line(name: str, r: dict, ok: str) -> str:
    cells = [f"{r['views'][v][b]:.1f}" for v in VIEWS for b in BINS]
    return f"| {name} | " + " | ".join(cells) + f" | {r['S']:.2f} | {ok} |"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, help="dataset root, overrides the data config")
    args = ap.parse_args()

    cfg = yaml.safe_load(DATA_CONFIG.read_text())
    ce = cfg["count_error"]
    ds = load_split_from_config(cfg, "val", root=args.root, repo=REPO)
    args.out.mkdir(parents=True, exist_ok=True)
    scored = {}
    for path in [args.baseline, *args.candidates]:
        name = "C0" if path == args.baseline else f"{path.parent.name}/{path.stem}"
        scored[name] = score_weights(path, ds, ce["bin_cutoffs"], ce["min_gt_for_pct"])
        print(f"{name}: S {scored[name]['S']:.2f}", flush=True)
    baseline = scored.pop("C0")
    winner, passes = select(baseline, scored)

    header = [f"{v} {b}" for v in VIEWS for b in BINS]
    table = ["| model | " + " | ".join(header) + " | S | guard |",
             "|" + "---|" * (len(header) + 3), line("C0", baseline, "baseline")]
    table += [line(n, r, "pass" if passes[n] else "fail") for n, r in scored.items()]
    verdict = f"Winner: {winner}" if winner else "No candidate wins: C0 stays, test is not scored."
    (args.out / "selection.md").write_text(
        "Model A on val, mean absolute relative count error (%), decision 0024\n\n"
        + "\n".join(table) + f"\n\n{verdict}\n")
    (args.out / "selection.json").write_text(json.dumps(
        {"baseline": baseline, "candidates": scored, "passes": passes, "winner": winner},
        indent=2))
    print(verdict)


if __name__ == "__main__":
    main()
