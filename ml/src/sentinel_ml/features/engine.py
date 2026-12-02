"""From the Tier 1 layer samples to feature ticks, the same way for replay and live.

``step`` is called once per tick frame with the samples made so far (the ``samples`` mapping of
each pipeline module, or ``frames`` of a saved layer). It only reads samples that existed at
that frame (``timing.latest_usable``) and pushes one ``Tick`` into the window.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from . import zones as Z
from .config import FeatureConfig
from .timing import is_tick, latest_usable
from .units import POOL_BELOW_M2, Ground, flow_in_si
from .window import DENSITY_ONLY, Tick, WindowBuffer

A_DENSE_COUNT = 200  # Tier 1 step-10 rule: above this frame total the zone counts come from A


@dataclass(frozen=True)
class Layers:
    """What the engine reads. Samples are keyed by frame number as a string."""

    density: Mapping[str, Mapping]
    flow: Mapping[str, Mapping]
    points: Mapping[str, list] | None = None  # None: no B running (live), counts come from A
    flow_units: str = "px_per_frame"
    density_max_age: int = 25
    flow_max_age: int = 25
    flow_gap: int = 5  # D's gap: a flow sample stored at k exists only from frame k + gap
    points_max_age: int = 1
    # E's rows by frame, and D's camera shift in px per frame at each flow sample key. stop_go is
    # computed only when both are given: without a camera estimate it stays invalid.
    tracks: Mapping[str, list] | None = None
    camera: Mapping[str, tuple[float, float]] | None = None


@dataclass(frozen=True)
class Step:
    tick: Tick
    scored: np.ndarray  # (rows, cols) bool: zones with a full window
    count_source: np.ndarray  # (rows, cols) 0 = B's points, 1 = A, -1 = no count


class FeatureEngine:
    def __init__(self, cfg: FeatureConfig, ground: Ground, fps: float) -> None:
        if not fps > 0:
            raise ValueError("fps must be positive")
        self.cfg, self.ground, self.fps = cfg, ground, fps
        self.window = WindowBuffer(cfg)
        # (frame, density, valid) of the latest ticks, for the trend
        self._density: deque[tuple[int, np.ndarray, np.ndarray]] = deque(maxlen=cfg.window_ticks)

    def _counts(self, layers: Layers, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """People per zone, validity and source at frame ``t``."""
        shape = (self.cfg.rows, self.cfg.cols)
        none = np.zeros(shape), np.zeros(shape, bool), np.full(shape, -1)
        key = latest_usable(map(int, layers.density), t, layers.density_max_age)
        if key is None:
            return none  # without A the dense rule cannot be applied
        sample = layers.density[str(key)]
        a, a_ok = np.asarray(sample["density"], float), np.asarray(sample["valid"], bool)
        if a.shape != shape:
            raise ValueError(f"density grid {a.shape} is not the risk grid {shape}")
        if layers.points is None or a[a_ok].sum() > A_DENSE_COUNT:
            # A's counts: the dense rule, or the only counts there are when B does not run
            return np.where(a_ok, a, 0.0), a_ok, np.where(a_ok, 1, -1)
        key = latest_usable(map(int, layers.points), t, layers.points_max_age)
        if key is None:
            return none
        w, h = self.ground.frame_size
        pts = np.asarray(layers.points[str(key)], float).reshape(-1, 3)
        people = np.zeros(shape)
        if len(pts):
            r = np.clip((pts[:, 1] * shape[0] // h).astype(int), 0, shape[0] - 1)
            c = np.clip((pts[:, 0] * shape[1] // w).astype(int), 0, shape[1] - 1)
            np.add.at(people, (r, c), 1)
        return people, np.ones(shape, bool), np.zeros(shape, int)

    def _stop_go(self, layers: Layers, t: int, people: np.ndarray, ok: np.ndarray,
                 source: np.ndarray, ground: Ground) -> Z.Grid:
        cfg, sg = self.cfg, self.cfg.stop_go
        step = max(1, round(sg.step_s * self.fps))
        ends = [t - i * step for i in range(sg.steps + 1)]
        tracks = {f: layers.tracks[str(f)] for f in ends if str(f) in layers.tracks}
        keys = [int(k) for k in layers.camera]
        camera = {}
        for f in ends:
            # the newest estimate that exists at t and started inside this step
            k = latest_usable(keys, min(f, t - layers.flow_gap), step)
            if k is not None:
                dx, dy = layers.camera[str(k)]
                camera[f] = (dx * step, dy * step)
        # the coverage rule needs B's counts; where counts come from A it uses A's
        return Z.stop_go(tracks, camera, t, ground, cfg.rows, cfg.cols, self.fps,
                         people, ok & (source >= 0), sg)

    def step(self, t: int, layers: Layers) -> Step:
        """Features at tick frame ``t``. ``t`` must be a tick frame, later than the last one."""
        cfg = self.cfg
        if not is_tick(t, cfg.every, cfg.tick_offset):
            raise ValueError(f"frame {t} is not a tick frame")
        shape = (cfg.rows, cfg.cols)
        values: dict[str, np.ndarray] = {}
        valid: dict[str, np.ndarray] = {}

        def put(name: str, result: Z.Grid) -> None:
            values[name], valid[name] = result

        people, ok, source = self._counts(layers, t)
        ground = self.ground.for_frame(t)  # a measured scale can change along the clip
        zone_w, zone_h = ground.cell_size_m(*shape)
        put("density", Z.density(people, ok, ground.zone_area_m2(*shape),
                                 POOL_BELOW_M2 if ground.fit is not None else 0.0))
        if self._density and t - self._density[-1][0] != cfg.every:
            self._density.clear()
        self._density.append((t, values["density"], valid["density"]))
        put("density_trend", Z.density_trend(np.stack([d for _, d, _ in self._density]),
                                             np.stack([m for _, _, m in self._density]),
                                             cfg.every / self.fps))
        put("density_gradient", Z.density_gradient(values["density"], valid["density"],
                                                   zone_w, zone_h))

        key = latest_usable(map(int, layers.flow), t, layers.flow_max_age, layers.flow_gap)
        if key is not None:
            f = flow_in_si(layers.flow[str(key)], layers.flow_units, ground, self.fps)
            cell_w, cell_h = ground.cell_size_m(*f["valid"].shape)
            cover = cfg.min_cover
            put("speed_mean", Z.speed_mean(f["speed"], f["valid"], *shape, cover))
            put("speed_var", Z.speed_var(f["speed"], f["speed_var"], f["valid"], *shape, cover))
            put("convergence", Z.resample_to_zones(
                *Z.convergence(f["u"], f["v"], f["valid"], cell_w, cell_h), *shape, cover))
            put("counter_flow", Z.resample_to_zones(
                *Z.counter_flow(f["u"], f["v"], f["valid"], cfg.counter_flow_min_speed),
                *shape, cover))

        if layers.tracks is not None and layers.camera is not None:
            put("stop_go", self._stop_go(layers, t, people, ok, source, ground))

        tick = Tick(t, values, valid)  # features without input are absent, so invalid
        self.window.push(tick)
        scored = self.window.scored()
        if cfg.flow_optional:  # zones with full density history but no flow: density alone
            scored = scored | self.window.scored(DENSITY_ONLY)
        return Step(tick, scored, source)
