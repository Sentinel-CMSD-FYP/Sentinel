"""The proxy evaluation of Tier 2 on DroneCrowd (decision 0027, section 9). A PROXY, called one.

Question: how much do the pipeline's counting errors spoil a density threshold flag? It says
nothing about early warning, lead time, real crushes or the quality of a risk model.

Two stages, so the GPU part runs once and the scoring is repeatable on a CPU:

    # 1. GPU (through infra/pc/gpu-job.sh): run A and each B checkpoint on the tick frames of a
    #    split and save their samples next to the annotated head counts per zone.
    python eval/risk_proxy.py extract --split val  --out data/outputs/risk_proxy \\
        --checkpoint released=<path> --checkpoint e1=<path> --checkpoint e5=<path>

    # 2. CPU: choose c_p and the count source on val only, then score test once.
    python eval/risk_proxy.py val  --out data/outputs/risk_proxy
    python eval/risk_proxy.py test --out data/outputs/risk_proxy      # reads frozen.json

``val`` writes ``val_result.json`` and ``frozen.json`` (the proxy level c_p, the count source and
the B checkpoint, all chosen on val). ``test`` reads only ``frozen.json``, writes
``test_result.json`` and refuses to run again if that file exists: test is scored once per frozen
config. Delete nothing to get a second look; change the frozen config and say so in the report.

Definition (0027 section 9, frozen on val, scored once on test):
* truth per zone and tick: annotated heads in the zone divided by the zone area (assumed camera,
  60 m and 84 degrees, labelled "assumed"); positive at or above c_p;
* c_p: the density that 5 % of annotated val zone ticks reach (the 95th percentile of the scored
  zone ticks), rounded to 0.05 people per m2, fixed from val and then never changed;
* prediction: the pipeline's own zone count (``FeatureEngine``, so the real count rule) divided by
  the same area, positive at c_p; only scored zones count; window 3 ticks, persistence 1;
* metrics: zone tick precision, recall, F1, scored zone ticks, coverage, 95 % bootstrap over clips.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

ROWS, COLS = 9, 16
EVERY, OFFSET = 25, 5  # A samples every 25 frames; ticks at 5, 30, 55, ...
WINDOW_TICKS = 3  # W_p of 0027 section 9 (a 10 tick window leaves no scored tick in 12)
PROXY_QUANTILE = 0.95  # c_p: the density that 5 % of val zone ticks reach
CP_STEP = 0.05
SENSITIVITY = (0.5, 1.5)
REAL_CRITICAL = 5.0
BOOTSTRAP = 1000
VARIANTS = ("a_only", "b_only", "a_or_b")
# A zone is scored when these have a valid value in the whole window. density_trend needs two
# ticks, so the first tick of a clip is never scored: 12 ticks give 9 scored with a window of 3.
REQUIRED = ("density", "density_trend", "density_gradient")


def tick_frames(n_frames: int) -> list[int]:
    return list(range(OFFSET, n_frames, EVERY))


def bin_points(points: np.ndarray, size: tuple[int, int], rows: int = ROWS, cols: int = COLS
               ) -> np.ndarray:
    """Heads per zone of a rows x cols grid over a frame of ``size`` = (width, height)."""
    out = np.zeros((rows, cols))
    pts = np.asarray(points, float)
    if pts.size:
        pts = pts.reshape(-1, pts.shape[-1])
        w, h = size
        r = np.clip((pts[:, 1] * rows // h).astype(int), 0, rows - 1)
        c = np.clip((pts[:, 0] * cols // w).astype(int), 0, cols - 1)
        np.add.at(out, (r, c), 1)
    return out


def zone_area_m2(size: tuple[int, int]) -> float:
    """Area of one zone at the assumed camera (60 m, 84 degrees), the pipeline's own ground."""
    from sentinel_ml.features import FeatureConfig
    from sentinel_ml.features.units import ground_for

    cfg = FeatureConfig()
    ground = ground_for(size, None, cfg.assumed_altitude_m, cfg.assumed_hfov_deg)
    w, h = ground.cell_size_m(ROWS, COLS)
    return w * h


def _layers(clip: dict, ckpt: str, variant: str):
    """The ``Layers`` the feature engine reads for one clip, B checkpoint and count variant."""
    from sentinel_ml.features.engine import Layers

    density = clip["density"]
    shape = (ROWS, COLS)
    points = clip["points"][ckpt]
    if variant == "a_only":
        return Layers(density, {}, None, density_max_age=EVERY)
    if variant == "a_or_b":
        return Layers(density, {}, points, density_max_age=EVERY, points_max_age=1)
    if variant == "b_only":
        # an empty valid A (total 0, never above 200) makes the engine count B's points
        zero = {"density": np.zeros(shape).tolist(), "valid": np.ones(shape, int).tolist()}
        fake = {k: zero for k in density}
        return Layers(fake, {}, points, density_max_age=EVERY, points_max_age=1)
    raise ValueError(f"unknown variant {variant!r}")


def predict_clip(clip: dict, ckpt: str, variant: str) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """``(density, scored, ticks)``: people per m2 and the scored mask, each (ticks, rows, cols)."""
    from sentinel_ml.features import FeatureConfig
    from sentinel_ml.features.engine import FeatureEngine
    from sentinel_ml.features.units import ground_for

    cfg = FeatureConfig(window_ticks=WINDOW_TICKS)
    size = tuple(clip["frame_size"])
    ground = ground_for(size, None, cfg.assumed_altitude_m, cfg.assumed_hfov_deg)
    engine = FeatureEngine(cfg, ground, clip["fps"])
    layers = _layers(clip, ckpt, variant)
    density, scored, ticks = [], [], tick_frames(clip["n_frames"])
    for t in ticks:
        step = engine.step(t, layers)
        ok = step.tick.valid["density"]
        density.append(np.where(ok, step.tick.values["density"], 0.0))
        scored.append(engine.window.history(REQUIRED) >= WINDOW_TICKS)
    return np.stack(density), np.stack(scored), ticks


def truth_clip(clip: dict) -> np.ndarray:
    """Annotated people per m2 per zone and tick, (ticks, rows, cols)."""
    area = zone_area_m2(tuple(clip["frame_size"]))
    return np.stack([np.asarray(clip["gt_counts"][str(t)], float) for t in
                     tick_frames(clip["n_frames"])]) / area


# ------------------------------------------------------------------------------------ metrics


def counts_at(truth: np.ndarray, pred: np.ndarray, scored: np.ndarray, level: float
              ) -> tuple[int, int, int]:
    """(tp, fp, fn) over the scored zone ticks, positive at or above ``level``."""
    t, p = truth >= level, pred >= level
    return (int((t & p & scored).sum()), int((~t & p & scored).sum()),
            int((t & ~p & scored).sum()))


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def proxy_level(truths: list[np.ndarray], scoreds: list[np.ndarray]) -> float:
    """c_p from annotations of the given (val) clips only, rounded to 0.05 people per m2."""
    values = np.concatenate([t[s] for t, s in zip(truths, scoreds, strict=True)])
    if not len(values):
        raise ValueError("no scored zone tick to choose the proxy level from")
    q = float(np.quantile(values, PROXY_QUANTILE))
    return round(max(CP_STEP, round(q / CP_STEP) * CP_STEP), 2)


def score_set(clips: list[dict], ckpt: str, variant: str, level: float, seed: int = 0) -> dict:
    """Metrics over ``clips`` for one count source and level, with a bootstrap over clips."""
    per = []
    for clip in clips:
        pred, scored, _ = predict_clip(clip, ckpt, variant)
        per.append((counts_at(truth_clip(clip), pred, scored, level), int(scored.sum()),
                    scored.size, int((pred >= REAL_CRITICAL)[scored].sum())))
    total = np.sum([p[0] for p in per], axis=0)
    out = prf(*map(int, total))
    out.update(scored_zone_ticks=int(sum(p[1] for p in per)),
               zone_ticks=int(sum(p[2] for p in per)),
               predicted_at_critical=int(sum(p[3] for p in per)), clips=len(clips))
    out["coverage"] = out["scored_zone_ticks"] / out["zone_ticks"] if out["zone_ticks"] else 0.0
    rng = np.random.default_rng(seed)
    f1s = []
    for _ in range(BOOTSTRAP):
        pick = rng.integers(0, len(per), len(per))
        f1s.append(prf(*map(int, np.sum([per[i][0] for i in pick], axis=0)))["f1"])
    out["f1_ci95"] = [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))]
    return out


def positives_at(clips: list[dict], level: float) -> int:
    """Annotated positive scored zone ticks at ``level`` (the scored mask of the A or B rule)."""
    n = 0
    for clip in clips:
        _, scored, _ = predict_clip(clip, next(iter(clip["points"])), "a_or_b")
        n += int(((truth_clip(clip) >= level) & scored).sum())
    return n


# --------------------------------------------------------------------------------- the stages


def load_split(out: Path, split: str) -> list[dict]:
    path = out / f"{split}_samples.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run the extract stage for {split} first")
    return json.loads(path.read_text())["clips"]


def val_stage(out: Path) -> dict:
    clips = load_split(out, "val")
    ckpts = list(clips[0]["points"])
    truths = [truth_clip(c) for c in clips]
    scoreds = [predict_clip(c, ckpts[0], "a_or_b")[1] for c in clips]
    level = proxy_level(truths, scoreds)
    rows = []
    for ckpt in ckpts:
        for variant in VARIANTS:
            if variant == "a_only" and ckpt != ckpts[0]:
                continue  # A does not depend on the B checkpoint
            r = score_set(clips, ckpt, variant, level)
            rows.append({"checkpoint": None if variant == "a_only" else ckpt,
                         "variant": variant, "level": level, **r})
    sensitivity = []
    best = max(rows, key=lambda r: r["f1"])
    for k in SENSITIVITY:
        lv = round(max(CP_STEP, round(level * k / CP_STEP) * CP_STEP), 2)
        sensitivity.append({"factor": k, "level": lv, "positives": positives_at(clips, lv),
                            **score_set(clips, best["checkpoint"] or ckpts[0], best["variant"],
                                        lv)})
    result = {"split": "val", "clips": len(clips), "proxy_level_per_m2": level,
              "zone_area_m2": zone_area_m2(tuple(clips[0]["frame_size"])),
              "camera": "assumed 60 m, 84 degrees", "window_ticks": WINDOW_TICKS,
              "positives_at_level": positives_at(clips, level),
              "positives_at_real_critical": positives_at(clips, REAL_CRITICAL),
              "rows": rows, "best": best, "sensitivity": sensitivity}
    (out / "val_result.json").write_text(json.dumps(result, indent=1) + "\n")
    # The released B is the default; a fine tuned one is adopted only if its val F1 is higher
    # with the same count source (0027 section 9).
    released = next((r for r in rows if r["checkpoint"] == ckpts[0] and r["variant"] == "a_or_b"),
                    None)
    source = best["variant"]
    chosen = best["checkpoint"] or ckpts[0]
    same = {r["checkpoint"]: r for r in rows if r["variant"] == source and r["checkpoint"]}
    if released and source != "a_only" and ckpts[0] in same:
        top = max(same.values(), key=lambda r: r["f1"])
        chosen = top["checkpoint"] if top["f1"] > same[ckpts[0]]["f1"] else ckpts[0]
    frozen = {"level_per_m2": level, "count_source": source, "checkpoint": chosen,
              "val_f1": best["f1"], "from": "val_result.json"}
    (out / "frozen.json").write_text(json.dumps(frozen, indent=1) + "\n")
    return result


def test_stage(out: Path) -> dict:
    target = out / "test_result.json"
    if target.exists():
        raise SystemExit(f"{target} exists: test is scored once per frozen config")
    frozen_path = out / "frozen.json"
    if not frozen_path.exists():
        raise SystemExit("frozen.json is missing: run the val stage first")
    frozen = json.loads(frozen_path.read_text())
    clips = load_split(out, "test")
    if frozen["checkpoint"] not in clips[0]["points"]:
        raise SystemExit(f"the test samples hold no checkpoint {frozen['checkpoint']!r}")
    r = score_set(clips, frozen["checkpoint"], frozen["count_source"], frozen["level_per_m2"])
    result = {"split": "test", "frozen": frozen, "camera": "assumed 60 m, 84 degrees",
              "positives_at_level": positives_at(clips, frozen["level_per_m2"]), **r}
    target.write_text(json.dumps(result, indent=1) + "\n")
    return result


def extract_stage(split: str, out: Path, checkpoints: dict[str, str], device: str,
                  limit: int | None) -> None:
    """Run A and each B checkpoint on the frames the ticks read, with the annotated counts."""
    import cv2
    import yaml
    from sentinel_ml.density import (
        DensityLayerConfig,
        DensityModule,
        DMCount,
        DMCountConfig,
    )
    from sentinel_ml.localization import data as D
    from sentinel_ml.localization.infer import DotDetector
    from sentinel_ml.localization.layer import PointsLayerConfig, PointsModule
    from sentinel_ml.pipeline.registry import CONFIGS, _from_repo

    cfg = yaml.safe_load((CONFIGS / "infer_b.yaml").read_text())
    for key in ("repo_dir", "checkpoint"):
        cfg[key] = _from_repo(cfg[key])
    a_cfg = DMCountConfig.from_yaml(CONFIGS / "density_dmcount.yaml")
    from dataclasses import replace
    a_cfg = replace(a_cfg, device=device, weights=_from_repo(a_cfg.weights))
    model_a = DMCount(a_cfg)
    layer_a = DensityLayerConfig.from_yaml(CONFIGS / "density_layer.yaml")
    layer_b = PointsLayerConfig.from_yaml(CONFIGS / "points_layer.yaml")
    detectors = {name: DotDetector({**cfg, "checkpoint": path}, device)
                 for name, path in checkpoints.items()}

    data = D.dataset_from_config(D.load_config(ROOT / "ml/configs/dronecrowd_data.yaml"), split)
    by_clip: dict[int, dict[int, object]] = {}
    for ref in data.refs:
        by_clip.setdefault(ref.clip, {})[ref.frame_id] = ref
    clip_ids = sorted(by_clip)[:limit]
    clips = []
    for number in clip_ids:
        refs = by_clip[number]
        n_frames = max(refs) + 1
        a_frames = [f for f in range(n_frames) if f % layer_a.every == 0]
        ticks = tick_frames(n_frames)

        def image(f, refs=refs):
            bgr = cv2.imread(str(refs[f].image_path))
            if bgr is None:
                raise FileNotFoundError(refs[f].image_path)
            return bgr

        a = DensityModule(model_a, layer_a)
        for f in a_frames:
            a.process(f, image(f))
        points = {}
        gt_counts = {}
        size = None
        for t in ticks:
            bgr = image(t)
            size = [bgr.shape[1], bgr.shape[0]]
            gt, _ = D.load_gt(refs[t].gt_path)
            gt_counts[str(t)] = bin_points(gt, tuple(size)).tolist()
        for name, detector in detectors.items():
            b = PointsModule(detector, layer_b)
            for t in ticks:
                b.process(t, image(t))
            points[name] = b.samples
        clips.append({"clip_id": f"clip_{number:03d}", "n_frames": n_frames, "fps": 25.0,
                      "frame_size": size, "density": a.samples, "points": points,
                      "gt_counts": gt_counts})
        print(f"{clips[-1]['clip_id']}: {n_frames} frames", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{split}_samples.json").write_text(json.dumps(
        {"split": split, "checkpoints": checkpoints, "clips": clips}) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="stage", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--split", choices=["val", "test", "train"], required=True)
    e.add_argument("--checkpoint", action="append", default=[], help="name=path, released first; none for A only")
    e.add_argument("--device", default="cuda")
    e.add_argument("--limit", type=int, default=None, help="only the first n clips (a smoke run)")
    for name in ("val", "test"):
        sub.add_parser(name)
    for s in sub.choices.values():
        s.add_argument("--out", type=Path, default=ROOT / "data/outputs/risk_proxy")
    a = p.parse_args()
    sys.path.insert(0, str(ROOT / "ml/src"))
    if a.stage == "extract":
        ckpts = dict(item.partition("=")[::2] for item in a.checkpoint)
        extract_stage(a.split, a.out, ckpts, a.device, a.limit)
    else:
        result = val_stage(a.out) if a.stage == "val" else test_stage(a.out)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
