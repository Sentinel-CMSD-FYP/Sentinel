"""From simulated positions to Tier 1 layers and ground truth (decision 0033).

A virtual camera looks straight down from 40 m with an 84 degree field of view on 1920 x 1080
pixels at 25 fps. The layers are the ones the real pipeline writes: ``density`` (9 x 16, people
per cell), ``flow`` (6 x 10, m/s), ``points`` (every frame) and ``tracks`` (the real Model E
tracker run on those points). ``truth.json`` holds the true zone density at every risk tick and
is never made from noisy data.

The noisy version imitates Tier 1 errors. The sizes of the errors are in ``Noise``; where they
were not measured they are marked as assumptions.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from sentinel_ml.geometry import NadirCamera
from sentinel_ml.tracking.tracker import PointTracker, TrackerConfig, resolve_config

from .engine import FPS, Frame

FRAME = (1920, 1080)
ALTITUDE_M, HFOV_DEG = 60.0, 84.0  # the project geometry (decision 0027, 12.2)
GSD = NadirCamera(ALTITUDE_M, HFOV_DEG, FRAME[0]).gsd  # metres per pixel
ZONES, FLOW_CELLS = (9, 16), (6, 10)
EVERY, TICK_OFFSET, FLOW_GAP = 25, 5, 5
ZONE_AREA_M2 = FRAME[0] / ZONES[1] * FRAME[1] / ZONES[0] * GSD ** 2


@dataclass(frozen=True)
class Noise:
    """Per-run error levels; each ``(low, high)`` is drawn once per run."""

    # B, MEASURED on DroneCrowd val (released weights, thr 0.22, 10 px, eval/b_noise_measure.py,
    # decision 0027 section 12.4): per-clip ranges of the missed and false shares, the SD of the
    # position offset, and the mean length of a miss run. Val is part of the weights' training
    # data, so unseen footage is probably worse.
    miss: tuple[float, float] = (0.060, 0.193)
    false_share: tuple[float, float] = (0.082, 0.180)
    miss_run_frames: float = 6.0  # measured mean; real runs: median 2, long tail
    jitter_px: tuple[float, float] = (2.2, 2.2)  # measured pooled SD; per clip not measured
    # A, MEASURED on the same val clips (eval/a_d_noise_measure.py zone, zones with at least 5
    # annotated heads, 1369 zones): per-clip range of the bias (prediction / annotation) and of the
    # SD of that ratio. Zones with fewer heads were not measured.
    density_sd: tuple[float, float] = (0.18, 0.41)
    density_bias: tuple[float, float] = (0.60, 1.17)
    # D, MEASURED (eval/a_d_noise_measure.py speed, 1829 cells): D's mean cell speed over the mean
    # speed of the annotated people in the cell, per-clip median range; D averages over all pixels
    # of a cell, ground included, so it recovers about a fifth. flow_sd: SD of the residual after
    # that scaling, 0.164 px/frame, x 25 fps x 0.05625 m/px (60 m camera) = 0.23 m/s
    flow_scale: tuple[float, float] = (0.15, 0.28)
    flow_sd: tuple[float, float] = (0.23, 0.23)


def to_pixels(xy_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(pixels, inside)``: positions in frame pixels and which are on the picture."""
    px = np.asarray(xy_m, float).reshape(-1, 2) / GSD
    inside = ((px >= 0) & (px < np.array(FRAME) - 0.05)).all(axis=1)
    return px, inside


def cells(px: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    rows = np.clip((px[:, 1] * shape[0] // FRAME[1]).astype(int), 0, shape[0] - 1)
    cols = np.clip((px[:, 0] * shape[1] // FRAME[0]).astype(int), 0, shape[1] - 1)
    return rows, cols


def zone_counts(xy_m: np.ndarray) -> np.ndarray:
    px, inside = to_pixels(xy_m)
    out = np.zeros(ZONES)
    np.add.at(out, cells(px[inside], ZONES), 1)
    return out


CRITICAL_DENSITY = 5.0  # people/m2 (decision 0023); the pilot may lower it once (0027, 12.3)
MIN_ADMISSIBLE_SPACING_M = 0.27  # 90 % of the 0.30 m contact distance (assumed, 0027 12.3)


def critical_spacings(xy_m: np.ndarray, critical: float) -> list[float]:
    """Median nearest-neighbour distance (m) in each zone at or above ``critical`` people/m2.

    Args:
        xy_m: (N, 2) people positions, metres.
        critical: density in people/m2 that makes a zone critical.
    The simulator has no body contact force, so a very dense zone may hold people closer than a
    body allows; this is the number that shows it. Zones with fewer than 2 people give nothing.
    """
    px, inside = to_pixels(xy_m)
    rows, cols = cells(px[inside], ZONES)
    counts = zone_counts(xy_m)
    pos = np.asarray(xy_m, float).reshape(-1, 2)[inside]
    out = []
    for r, c in zip(*np.where(counts / ZONE_AREA_M2 >= critical), strict=True):
        here = pos[(rows == r) & (cols == c)]
        if len(here) < 2:
            continue
        d = np.hypot(here[:, None, 0] - here[None, :, 0], here[:, None, 1] - here[None, :, 1])
        np.fill_diagonal(d, np.inf)
        out.append(float(np.median(d.min(axis=1))))
    return out


def flow_sample(now: Frame, later: Frame) -> dict[str, np.ndarray]:
    """True movement per flow cell between two frames ``FLOW_GAP`` apart, m/s.

    A cell without people is still and valid, as a camera would see bare ground.
    """
    _, a, b = np.intersect1d(now.ids, later.ids, return_indices=True)
    px, inside = to_pixels(now.xy[a])
    v = (later.xy[b] - now.xy[a])[inside] / (FLOW_GAP / FPS)
    where = cells(px[inside], FLOW_CELLS)
    n, u, w, s, s2 = (np.zeros(FLOW_CELLS) for _ in range(5))
    speed = np.hypot(v[:, 0], v[:, 1])
    for target, values in ((n, 1), (u, v[:, 0]), (w, v[:, 1]), (s, speed), (s2, speed ** 2)):
        np.add.at(target, where, values)
    d = np.maximum(n, 1)
    mean = s / d
    return {"u": u / d, "v": w / d, "speed": mean,
            "speed_var": np.maximum(s2 / d - mean ** 2, 0)}


class PointNoise:
    """Misses that last, position jitter and false points, as Model B might make them."""

    def __init__(self, noise: Noise, rng: np.random.Generator) -> None:
        self.rng, self.noise = rng, noise
        self.miss = float(rng.uniform(*noise.miss))
        self.false_share = float(rng.uniform(*noise.false_share))
        self.jitter = float(rng.uniform(*noise.jitter_px))
        self.hidden: dict[int, bool] = {}

    def __call__(self, ids: np.ndarray, px: np.ndarray) -> np.ndarray:
        """(N, 3) x, y, score of one frame."""
        stay = 1 - 1 / self.noise.miss_run_frames
        enter = (1 - stay) * self.miss / (1 - self.miss)
        draws = self.rng.random(len(ids))
        seen = np.ones(len(ids), bool)
        for i, tid in enumerate(ids.tolist()):
            was = self.hidden.get(tid)
            limit = self.miss if was is None else (stay if was else enter)
            self.hidden[tid] = bool(draws[i] < limit)
            seen[i] = not self.hidden[tid]
        found = px[seen] + self.rng.normal(0, self.jitter, (int(seen.sum()), 2))
        n_false = self.rng.poisson(len(found) * self.false_share / (1 - self.false_share))
        if n_false:  # near real people, not on one: where a detector is most often fooled
            near = px[self.rng.integers(0, len(px), n_false)] if len(px) else np.zeros((0, 2))
            found = np.vstack([found, near + self.rng.normal(0, 40.0, near.shape)])
        found = np.clip(found, 0, np.array(FRAME) - 0.1)
        return np.column_stack([found, self.rng.uniform(0.4, 0.95, len(found))])


def _grid(layer: str, shape: tuple[int, int], units: str, fields: list[str], frames: dict,
          clip_id: str) -> dict:
    return {"schema_version": 1, "clip_id": clip_id, "layer": layer, "type": "grid",
            "frame_size": list(FRAME), "grid": {"rows": shape[0], "cols": shape[1]},
            "units": units, "fields": fields, "max_age_frames": EVERY, "frames": frames}


def build(frames: Iterable[Frame], clip_id: str, tracker_cfg: TrackerConfig, seed: int,
          noise: Noise | None) -> dict:
    """``{"layers": {...}, "truth": {...}, "noise": {...}, "n_frames": N}`` of one run.

    ``noise`` None gives the clean version.
    """
    rng = np.random.default_rng(seed)
    point_noise = PointNoise(noise, rng) if noise else None
    run = {}
    if noise:
        run = {k: float(rng.uniform(*getattr(noise, k)))
               for k in ("density_sd", "density_bias", "flow_scale", "flow_sd")}
        run |= {"miss": point_noise.miss, "false_share": point_noise.false_share,
                "jitter_px": point_noise.jitter}
    tracker = PointTracker(FRAME, resolve_config(tracker_cfg, FPS, 1, ALTITUDE_M))
    density, flow, points, tracks, truth = {}, {}, {}, {}, {}
    spacing: list[float] = []
    waiting: dict[int, Frame] = {}
    n = 0
    for f, frame in enumerate(frames):
        n = f + 1
        px, inside = to_pixels(frame.xy)
        if noise:
            pts = point_noise(frame.ids[inside], px[inside])
        else:
            pts = np.column_stack([px[inside], np.ones(int(inside.sum()))])
        points[str(f)] = [[round(float(x), 1), round(float(y), 1), round(float(s), 3)]
                          for x, y, s in pts]
        tracks[str(f)] = [[int(i), round(float(x), 1), round(float(y), 1), round(float(s), 3)]
                          for i, x, y, s in tracker.update(np.asarray(pts).reshape(-1, 3))]
        if f % EVERY == 0:
            waiting[f] = frame
            counts = zone_counts(frame.xy)
            if noise:
                counts = np.maximum(counts * run["density_bias"]
                                    * rng.normal(1, run["density_sd"], ZONES), 0)
            density[str(f)] = {"valid": np.ones(ZONES, int).tolist(),
                               "density": np.round(counts, 2).tolist()}
        start = f - FLOW_GAP
        if start in waiting:
            sample = flow_sample(waiting.pop(start), frame)
            if noise:
                k = run["flow_scale"]
                for name in ("u", "v"):
                    sample[name] = sample[name] * k + rng.normal(0, run["flow_sd"], FLOW_CELLS)
                sample["speed"] = np.abs(sample["speed"] * k
                                         + rng.normal(0, run["flow_sd"], FLOW_CELLS))
                sample["speed_var"] = sample["speed_var"] * k ** 2
            flow[str(start)] = {"valid": np.ones(FLOW_CELLS, int).tolist(),
                                **{key: np.round(v, 4).tolist() for key, v in sample.items()}}
        if f >= TICK_OFFSET and (f - TICK_OFFSET) % EVERY == 0:
            truth[str(f)] = np.round(zone_counts(frame.xy) / ZONE_AREA_M2, 4).tolist()
            spacing += critical_spacings(frame.xy, CRITICAL_DENSITY)
    head = {"schema_version": 1, "clip_id": clip_id, "frame_size": list(FRAME)}
    layers = {
        "density": _grid("density", ZONES, "people_per_cell", ["density"], density, clip_id),
        "flow": _grid("flow", FLOW_CELLS, "m_per_s", ["u", "v", "speed", "speed_var"], flow,
                      clip_id),
        "points": {**head, "layer": "points", "type": "points", "max_age_frames": 1,
                   "frames": points},
        "tracks": {**head, "layer": "tracks", "type": "tracks", "max_age_frames": 1,
                   "frames": tracks},
    }
    return {"layers": layers, "n_frames": n, "noise": run, "spacing": spacing,
            "truth": {"clip_id": clip_id, "unit": "people_per_m2",
                      "zone_area_m2": ZONE_AREA_M2, "frames": truth}}


def write_clip(folder: Path, made: dict, clip_id: str, about: dict) -> None:
    """A clip folder (clip.json, layers/, truth.json) that docs/layers/validate.py accepts."""
    (folder / "layers").mkdir(parents=True, exist_ok=True)
    entries = []
    for name, layer in made["layers"].items():
        (folder / "layers" / f"{name}.json").write_text(json.dumps(layer, separators=(",", ":")))
        entry = {"layer": name, "type": layer["type"], "label": name.title()}
        if "units" in layer:
            entry["units"] = layer["units"]
        entries.append(entry)
    clip = {"schema_version": 1, "clip_id": clip_id, "fps": FPS, "frame_size": list(FRAME),
            "n_frames": made["n_frames"], "layers": entries,
            "camera": {"altitude_m": ALTITUDE_M, "hfov_deg": HFOV_DEG,
                       "altitude_source": "stated"},
            "simulation": {**about, "noise": made["noise"], "settings": asdict(Noise())
                           if made["noise"] else None}}
    (folder / "clip.json").write_text(json.dumps(clip, indent=1))
    (folder / "truth.json").write_text(json.dumps(made["truth"], separators=(",", ":")))
