"""Sanity check of the stop-and-go feature on saved Model E tracks of real clips (not a score).

DroneCrowd has no stop-and-go labels, so nothing here is accuracy. It reports what the feature
does on real tracks: the distribution of 1 s track speeds (m/s, assumed camera), how many zones
it could judge, and the shares it gives. Use the val split only. With ``--gt-root`` the same is
run on the ground-truth tracks as a reference: where the two differ, tracker errors and point
jitter are the cause.

    PYTHONPATH=ml/src python eval/stop_go_check.py --tracks data/outputs/tracks/val \
        --points data/outputs/points/val --shifts data/outputs/camera_shifts/val \
        --out data/outputs/stop_go_check/val [--gt-root /srv/sentinel/datasets/dronecrowd]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sentinel_ml.features import FeatureConfig
from sentinel_ml.features.units import Ground, ground_for
from sentinel_ml.features.zones import stop_go
from sentinel_ml.localization import data as D

CONFIGS = Path(__file__).resolve().parents[1] / "ml" / "configs"
CONFIG, DATA_CONFIG = CONFIGS / "risk.yaml", CONFIGS / "dronecrowd_data.yaml"


def step_shifts(shifts: dict, ends: list[int], step: int) -> dict[int, tuple[float, float]]:
    """Camera shift (dx, dy) in px over each step ending in ``ends``; missing frames: no entry."""
    out = {}
    for f in ends:
        rows = [shifts.get(str(k)) for k in range(f - step + 1, f + 1)]
        if f - step >= 0 and all(r is not None for r in rows):
            out[f] = (float(sum(r[0] for r in rows)), float(sum(r[1] for r in rows)))
    return out


def clip_check(tracks_doc: dict, points_doc: dict, shifts_doc: dict, cfg: FeatureConfig,
               ground: Ground, people_score: float) -> dict:
    """Speeds and zone shares at every risk tick of one clip that has a full look-back."""
    fps, sg = float(tracks_doc["fps"]), cfg.stop_go
    step = max(1, round(sg.step_s * fps))
    tracks = {int(k): v for k, v in tracks_doc["frames"].items()}
    shifts = shifts_doc["frames"]
    w, h = ground.frame_size
    speeds, shares, eligible_zones, people_zones, ticks = [], [], 0, 0, 0
    grids: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for f in sorted(tracks):  # 1 s speeds, non-overlapping, camera shift removed
        if f % step or f < step:
            continue
        cam = step_shifts(shifts, [f], step).get(f)
        if cam is None:
            continue
        old = {int(r[0]): (r[1], r[2]) for r in tracks.get(f - step, [])}
        for tid, x, y, _ in tracks[f]:
            if int(tid) in old:
                px, py = old[int(tid)]
                d = np.hypot(x - px - cam[0], y - py - cam[1])
                speeds.append(float(d * ground.gsd_m / (step / fps)))
    for t in range(sg.steps * step, max(tracks) + 1, cfg.every):
        ends = [t - i * step for i in range(sg.steps + 1)]
        pts = np.asarray(points_doc["frames"].get(str(t), []), float).reshape(-1, 3)
        pts = pts[pts[:, 2] >= people_score]
        people = np.zeros((cfg.rows, cfg.cols))
        if len(pts):
            r = np.clip((pts[:, 1] * cfg.rows // h).astype(int), 0, cfg.rows - 1)
            c = np.clip((pts[:, 0] * cfg.cols // w).astype(int), 0, cfg.cols - 1)
            np.add.at(people, (r, c), 1)
        value, valid = stop_go(tracks, step_shifts(shifts, ends, step), t, ground, cfg.rows,
                               cfg.cols, fps, people, np.ones(people.shape, bool), sg)
        ticks += 1
        grids[t] = (value, valid)
        shares += value[valid].tolist()
        eligible_zones += int(valid.sum())
        people_zones += int((people >= sg.min_tracks).sum())
    return {"grids": grids, "ticks": ticks, "speeds": speeds, "shares": shares,
            "valid_zones": eligible_zones,
            "zones_with_enough_people": people_zones}


def gt_docs(tracks_doc: dict, clip: str, root: Path) -> tuple[dict, dict]:
    """Ground truth of the same frames as a tracks document and a points document."""
    cfg = {**D.load_config(DATA_CONFIG), "root": str(root)}
    ids = sorted(int(k) for k in tracks_doc["frames"])
    gt = D.clip_gt_frames(cfg, "val", int(clip.removeprefix("clip_")), ids)
    rows = {str(f): [[int(i), float(x), float(y), 1.0] for (x, y), i in zip(p, n, strict=True)]
            for f, (p, n) in gt.items()}
    points = {f: [r[1:] for r in v] for f, v in rows.items()}
    return {**tracks_doc, "frames": rows}, {"frames": points}


def agreement(a: dict, b: dict) -> tuple[list[float], list[float]]:
    """Shares of both sources at the zone-ticks that both could judge."""
    xs, ys = [], []
    for t in sorted(set(a) & set(b)):
        both = a[t][1] & b[t][1]
        xs += a[t][0][both].tolist()
        ys += b[t][0][both].tolist()
    return xs, ys


def plot_tracks(tracks_doc: dict, shifts_doc: dict, ground: Ground, sg, path: Path,
                n: int = 4) -> None:
    """1 s speed over time of the ``n`` tracks that change state most often."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fps = float(tracks_doc["fps"])
    step = max(1, round(sg.step_s * fps))
    pos: dict[int, dict[int, tuple[float, float]]] = {}
    for f, rows in tracks_doc["frames"].items():
        for tid, x, y, _ in rows:
            pos.setdefault(int(tid), {})[int(f)] = (x, y)
    series = []
    for tid, p in pos.items():
        pts, state, changes = [], None, 0
        for f in range(step, max(p) + 1, step):
            cam = step_shifts(shifts_doc["frames"], [f], step).get(f)
            if f not in p or f - step not in p or cam is None:
                state = None
                continue
            (x, y), (px, py) = p[f], p[f - step]
            v = float(np.hypot(x - px - cam[0], y - py - cam[1])) * ground.gsd_m / (step / fps)
            pts.append((f / fps, v))
            if v < sg.stop_speed or v > sg.move_speed:
                moving = v > sg.move_speed
                changes += state is not None and state != moving
                state = moving
        series.append((changes, len(pts), tid, pts))
    series.sort(reverse=True)
    fig, axes = plt.subplots(n, 1, figsize=(8, 1.8 * n), sharex=True)
    for ax, (changes, _, tid, pts) in zip(axes, series[:n], strict=False):
        ax.plot(*zip(*pts, strict=True), marker="o")
        ax.axhline(sg.stop_speed, color="red", linestyle="--", linewidth=1)
        ax.axhline(sg.move_speed, color="green", linestyle="--", linewidth=1)
        ax.set_title(f"track {tid}: {changes} state changes", fontsize=9)
        ax.set_ylabel("m/s")
    axes[-1].set_xlabel("time (s); red: stopped below, green: moving above")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def summarise(r: dict, sg) -> dict:
    v, s = np.asarray(r["speeds"]), np.asarray(r["shares"])
    q = (lambda a, p: round(float(np.percentile(a, p)), 3)) if len(v) else (lambda a, p: None)
    return {
        "ticks": r["ticks"], "speed_samples": len(v),
        "speed_m_s": {f"p{p}": q(v, p) for p in (10, 25, 50, 75, 90)},
        "share_stopped": round(float((v < sg.stop_speed).mean()), 3) if len(v) else None,
        "share_moving": round(float((v > sg.move_speed).mean()), 3) if len(v) else None,
        "valid_zone_ticks": r["valid_zones"],
        "zone_ticks_with_enough_people": r["zones_with_enough_people"],
        "mean_stop_go_share": round(float(s.mean()), 3) if len(s) else None,
        "zone_ticks_share_above_half": int((s > 0.5).sum()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("tracks", "points", "shifts", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--people-score", type=float, default=0.35,
                   help="B score a point needs to count as a person (tracker's threshold)")
    p.add_argument("--gt-root", type=Path, help="DroneCrowd folder; adds the reference run")
    a = p.parse_args()
    cfg = FeatureConfig.from_yaml(CONFIG)
    sources = ["model_e"] + (["ground_truth"] if a.gt_root else [])
    keys = ("ticks", "speeds", "shares", "valid_zones", "zones_with_enough_people")
    pred, truth = [], []
    a.out.mkdir(parents=True, exist_ok=True)
    total = {s: {k: 0 if k not in ("speeds", "shares") else [] for k in keys} for s in sources}
    clips: dict = {}
    for path in sorted(a.tracks.glob("*_tracks.json")):
        clip = path.name.removesuffix("_tracks.json")
        doc = json.loads(path.read_text())
        ground = ground_for(tuple(doc["frame_size"]), None, cfg.assumed_altitude_m,
                            cfg.assumed_hfov_deg)
        shifts = json.loads((a.shifts / f"{clip}_shifts.json").read_text())
        grids: dict = {}
        for source in sources:
            if source == "model_e":
                t, pts = doc, json.loads((a.points / f"{clip}_points.json").read_text())
                score = a.people_score
            else:
                (t, pts), score = gt_docs(doc, clip, a.gt_root), 0.0
            r = clip_check(t, pts, shifts, cfg, ground, score)
            grids[source] = r["grids"]
            if source == "model_e":
                plot_tracks(doc, shifts, ground, cfg.stop_go, a.out / f"{clip}_speeds.png")
            clips.setdefault(clip, {})[source] = summarise(r, cfg.stop_go)
            for k in keys:
                total[source][k] += r[k]
        if a.gt_root:
            xs, ys = agreement(grids["model_e"], grids["ground_truth"])
            pred += xs
            truth += ys
    if not clips:
        raise SystemExit(f"no *_tracks.json in {a.tracks}")
    report = {"camera": "assumed", "settings": asdict(cfg.stop_go),
              "all": {s: summarise(total[s], cfg.stop_go) for s in sources}, "clips": clips}
    if pred:
        x, y = np.asarray(pred), np.asarray(truth)
        report["agreement"] = {
            "zone_ticks_judged_by_both": len(x),
            "mean_abs_difference": round(float(np.abs(x - y).mean()), 3),
            "pearson_r": round(float(np.corrcoef(x, y)[0, 1]), 3)
            if x.std() > 0 and y.std() > 0 else None,
            "zone_ticks_both_nonzero": int(((x > 0) & (y > 0)).sum()),
            "zone_ticks_e_nonzero": int((x > 0).sum()),
            "zone_ticks_gt_nonzero": int((y > 0).sum()),
        }
        print(json.dumps(report["agreement"], indent=1))
    (a.out / "stop_go_check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["all"], indent=1))
    for c, by in clips.items():
        for source, s in by.items():
            print(c, source, "median", s["speed_m_s"]["p50"], "stopped", s["share_stopped"],
                  "valid", s["valid_zone_ticks"], "share", s["mean_stop_go_share"])


if __name__ == "__main__":
    main()
