"""Real drone footage, phase 1 (roadmap "Plan from 2026.12.02 night"): runs and a first report.

The four real clips (real01 to real04) have no labels, so this script measures what can be
measured without them: counts per frame from A and B, B with a second checkpoint, the camera
motion per flow sample (the input of a "drone holds still" gate), time per frame per model and
GPU memory. The model layers themselves come from ``manage.py run_models``; this script reads
them back.

    # B with another checkpoint, counts per frame (GPU; inside a gpu-job.sh window)
    python eval/real_footage.py points --clip real01 --checkpoint /srv/sentinel/checkpoints/b_finetune_e5.ckpt \\
        --tag e5 --out data/outputs/real_footage
    # camera motion per flow sample (CPU)
    python eval/real_footage.py camera --clip real01 --out data/outputs/real_footage
    # summary of every clip (CPU, reads the layers and the two files above)
    python eval/real_footage.py report --clips real01,real02,real03,real04 --out data/outputs/real_footage

Clips are read from ``CLIPS_ROOT`` (default ``data/samples``).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CLIPS_ROOT = Path(os.environ.get("CLIPS_ROOT", REPO / "data" / "samples"))
KEEP_POINTS_EVERY = 25  # points are kept on these frames (for crops and overlays later)


def clip_meta(clip_id: str) -> tuple[dict, Path]:
    d = CLIPS_ROOT / clip_id
    return json.loads((d / "clip.json").read_text()), d


def read_layer(clip_dir: Path, name: str) -> dict | None:
    p = clip_dir / "layers" / f"{name}.json"
    return json.loads(p.read_text()) if p.is_file() else None


def cmd_points(a: argparse.Namespace) -> None:
    import torch
    from sentinel_ml.flow.sources import open_frames
    from sentinel_ml.pipeline.registry import BUILDERS

    clip, d = clip_meta(a.clip)
    module = BUILDERS["points"](a.device, checkpoint=a.checkpoint)
    frames, _, _ = open_frames(d / "video.mp4")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    counts, ms, kept = {}, [], {}
    for fid, frame in zip(range(clip["n_frames"]), frames, strict=False):
        t = time.perf_counter()
        module.process(fid, frame)
        ms.append((time.perf_counter() - t) * 1000)
        rows = module.rows(fid) or []
        counts[str(fid)] = len(rows)
        if fid % KEEP_POINTS_EVERY == 0:
            kept[str(fid)] = rows
    out = {"clip_id": a.clip, "tag": a.tag, "checkpoint": Path(a.checkpoint).name,
           "score_thr": module.cfg.score_thr, "net_size": list(module.detector.net_size),
           "frame_size": clip["frame_size"], "counts": counts, "points": kept,
           "ms_per_frame_median": float(np.median(ms)), "ms_per_frame_p95": float(np.percentile(ms, 95)),
           "peak_gpu_mib": (torch.cuda.max_memory_allocated() / 2**20
                            if torch.cuda.is_available() else None)}
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.clip}_points_{a.tag}.json"
    path.write_text(json.dumps(out))
    print(f"{a.clip} {a.tag}: {len(counts)} frames, mean count {np.mean(list(counts.values())):.1f}, "
          f"{out['ms_per_frame_median']:.1f} ms per frame, peak {out['peak_gpu_mib']} MiB -> {path}")


def cmd_camera(a: argparse.Namespace) -> None:
    from sentinel_ml.flow.layer import FlowModule, load_flow_config
    from sentinel_ml.flow.sources import open_frames
    from sentinel_ml.pipeline.registry import CONFIGS

    clip, d = clip_meta(a.clip)
    cfg, farneback = load_flow_config(CONFIGS / "flow_layer.yaml")
    m = FlowModule(cfg, farneback, clip["fps"])
    frames, _, _ = open_frames(d / "video.mp4")
    for fid, frame in zip(range(clip["n_frames"]), frames, strict=False):
        if m.wants(fid):
            m.process(fid, frame)
    samples = {}
    for at, (cam, reliable) in m.camera.items():
        info = cam.per_second(cfg.gap, clip["fps"])
        info["shift_px_per_frame"] = float(np.hypot(info["shift_x_px_per_frame"],
                                                    info["shift_y_px_per_frame"]))
        info["reliable"] = bool(reliable)
        info["flow_kept"] = at in m.samples
        samples[at] = info
    out = {"clip_id": a.clip, "fps": clip["fps"], "every": m.every, "gap": cfg.gap,
           "min_inliers": cfg.min_inliers, "samples": samples,
           "raw_speed_px_per_frame": m.speeds_raw, "flow_ms_median": float(np.median(m.flow_ms))}
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.clip}_camera.json"
    path.write_text(json.dumps(out, indent=1))
    shift = [s["shift_px_per_frame"] for s in samples.values()]
    print(f"{a.clip}: {len(samples)} flow samples, withheld {sum(not s['flow_kept'] for s in samples.values())}, "
          f"camera shift median {np.median(shift):.2f} px per frame, max {np.max(shift):.2f} -> {path}")


def window_jitter(counts: dict[int, float], fps: float) -> float:
    """Mean over one second windows of the standard deviation of the count inside the window."""
    per = {}
    for f, c in counts.items():
        per.setdefault(int(f // fps), []).append(c)
    stds = [np.std(v) for v in per.values() if len(v) > 1]
    return float(np.mean(stds)) if stds else 0.0


def summarise_clip(clip_id: str, out_dir: Path) -> dict:
    clip, d = clip_meta(clip_id)
    fps, n = clip["fps"], clip["n_frames"]
    made = clip.get("produced_by", {})
    s: dict = {"clip_id": clip_id, "name": clip["name"], "frame_size": clip["frame_size"],
               "fps": round(fps, 2), "n_frames": n, "seconds": round(n / fps, 1)}

    dens = read_layer(d, "density")
    a_tot = {}
    if dens:
        a_tot = {int(f): float(np.sum(v["density"])) for f, v in dens["frames"].items()}
        vals = list(a_tot.values())
        s["A"] = {"samples": len(vals), "mean": round(np.mean(vals), 1), "min": round(min(vals), 1),
                  "max": round(max(vals), 1),
                  "ms_per_sample": round(made["density"]["seconds"] * 1000 / len(vals), 1)}

    pts = read_layer(d, "points")
    b_cnt = {}
    if pts:
        b_cnt = {int(f): len(v) for f, v in pts["frames"].items()}
        vals = list(b_cnt.values())
        s["B_released"] = {"frames": len(vals), "mean": round(np.mean(vals), 1), "min": min(vals),
                           "max": max(vals), "jitter_1s": round(window_jitter(b_cnt, fps), 2),
                           "ms_per_frame": round(made["points"]["seconds"] * 1000 / len(vals), 1)}
    e5_path = out_dir / f"{clip_id}_points_e5.json"
    e5 = {}
    if e5_path.is_file():
        doc = json.loads(e5_path.read_text())
        e5 = {int(f): c for f, c in doc["counts"].items()}
        vals = list(e5.values())
        s["B_e5"] = {"frames": len(vals), "mean": round(np.mean(vals), 1), "min": min(vals),
                     "max": max(vals), "jitter_1s": round(window_jitter(e5, fps), 2),
                     "ms_per_frame": round(doc["ms_per_frame_median"], 1),
                     "peak_gpu_mib": round(doc["peak_gpu_mib"] or 0)}
    ticks = [f for f in sorted(a_tot) if f in b_cnt]
    if ticks:
        ratio = [a_tot[f] / b_cnt[f] for f in ticks if b_cnt[f] > 0]
        s["A_over_B_released_median"] = round(float(np.median(ratio)), 2) if ratio else None
        if e5:
            r5 = [a_tot[f] / e5[f] for f in ticks if e5.get(f)]
            s["A_over_B_e5_median"] = round(float(np.median(r5)), 2) if r5 else None
    if b_cnt and e5:
        common = [f for f in b_cnt if f in e5]
        s["B_e5_over_released_mean"] = round(
            float(np.sum([e5[f] for f in common]) / max(1, np.sum([b_cnt[f] for f in common]))), 3)

    tracks = read_layer(d, "tracks")
    if tracks:
        ids = {row[0] for rows in tracks["frames"].values() for row in rows}
        s["tracks"] = {"ids": len(ids), "seconds_run": made.get("tracks", {}).get("seconds")}

    flow = read_layer(d, "flow")
    cam_path = out_dir / f"{clip_id}_camera.json"
    if flow:
        every = made.get("flow", {}).get("every") or 25
        expected = len([f for f in range(0, n, every) if f + 5 < n])
        speeds = [float(np.mean(np.asarray(v["speed"])[np.asarray(v["valid"], bool)]))
                  for v in flow["frames"].values() if np.asarray(v["valid"]).any()]
        s["D_flow"] = {"units": flow["units"], "samples": len(flow["frames"]),
                       "expected": expected,
                       "withheld_share": round(1 - len(flow["frames"]) / max(1, expected), 3),
                       "median_cell_speed": round(float(np.median(speeds)), 3) if speeds else None}
    if cam_path.is_file():
        cam = json.loads(cam_path.read_text())["samples"].values()
        shift = np.array([c["shift_px_per_frame"] for c in cam])
        zoom = np.array([abs(c["zoom_percent_per_s"]) for c in cam])
        rot = np.array([abs(c["rotation_deg_per_s"]) for c in cam])
        inl = np.array([c["inlier_fraction"] for c in cam])
        s["camera"] = {"samples": len(shift),
                       "shift_px_per_frame_median": round(float(np.median(shift)), 2),
                       "shift_px_per_frame_max": round(float(shift.max()), 2),
                       "zoom_pct_per_s_median": round(float(np.median(zoom)), 2),
                       "rotation_deg_per_s_median": round(float(np.median(rot)), 2),
                       "inliers_median": round(float(np.median(inl)), 2),
                       "share_shift_over_1px": round(float(np.mean(shift > 1.0)), 3)}

    risk = read_layer(d, "risk")
    if risk:
        flags = [int(np.sum(np.asarray(v["flag"]))) for v in risk["frames"].values()]
        top = [float(np.max(np.where(np.asarray(v["valid"], bool), np.asarray(v["risk"]), 0)))
               for v in risk["frames"].values()]
        s["risk"] = {"samples": len(flags), "flagged_zone_samples": int(sum(flags)),
                     "samples_with_flag": int(sum(f > 0 for f in flags)),
                     "max_risk": round(max(top), 3) if top else None,
                     "scorer": risk.get("scorer")}

    infra = read_layer(d, "infrastructure")
    if infra:
        by_cls: dict[str, int] = {}
        for dets in infra["frames"].values():
            for det in dets:
                by_cls[det["cls"]] = by_cls.get(det["cls"], 0) + 1
        s["C_infrastructure"] = {"samples": len(infra["frames"]), "detections_by_class": by_cls}
    s["seconds_by_module"] = {k: v.get("seconds") for k, v in made.items()}
    return s


def cmd_report(a: argparse.Namespace) -> None:
    rows = [summarise_clip(c, a.out) for c in a.clips.split(",")]
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "phase1_report.json"
    path.write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        print(json.dumps(r))
    print(f"-> {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("points")
    pp.add_argument("--clip", required=True)
    pp.add_argument("--checkpoint", required=True)
    pp.add_argument("--tag", required=True)
    pp.add_argument("--device", default="cuda")
    pp.add_argument("--out", type=Path, required=True)
    pc = sub.add_parser("camera")
    pc.add_argument("--clip", required=True)
    pc.add_argument("--out", type=Path, required=True)
    pr = sub.add_parser("report")
    pr.add_argument("--clips", required=True)
    pr.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    {"points": cmd_points, "camera": cmd_camera, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
