"""The ``risk`` grid layer behind the common pipeline interface (decision 0022, section 8).

It reads the samples of the density, flow, points and tracks modules, which must run before it
on every frame. It scores a zone only after a full window of valid inputs. Offline runs only: the
live scheduler cannot yet run a module that reads several model chains.

Known limit: the check "A sees people where B sees almost none" is not implemented yet, so when
A's frame total is at most 200 the counts come from B, and B missing people lowers the risk.
"""

from __future__ import annotations

import numpy as np

from sentinel_ml.features import FEATURE_NAMES, FeatureConfig, is_tick
from sentinel_ml.features.engine import FeatureEngine, Layers
from sentinel_ml.features.units import ground_for

from .persistence import AlertPersistence
from .rule import RuleConfig, rule_score

FIELDS = ["risk", "flag", "count_source", "stop_go_valid",
          *(f"why_{n}" for n in FEATURE_NAMES)]


class RiskModule:
    name = "risk"
    needs = ("density", "flow", "points", "tracks")

    def __init__(self, density, flow, points, tracks, cfg: FeatureConfig | None = None,
                 rule: RuleConfig | None = None, fps: float | None = None,
                 camera: dict | None = None) -> None:
        if not fps or fps <= 0:
            raise ValueError("the risk module needs the clip's fps")
        self.density, self.flow, self.points = density, flow, points
        self.tracks = tracks
        self.cfg, self.rule, self.fps = cfg or FeatureConfig(), rule or RuleConfig(), fps
        self.camera = camera
        if flow.every != self.cfg.every or flow.cfg.gap > self.cfg.tick_offset:
            raise ValueError("flow must sample every tick, with its gap at most tick_offset")
        self._engine: FeatureEngine | None = None
        self._alert = AlertPersistence(self.cfg.rows, self.cfg.cols, self.rule.threshold,
                                       self.rule.persist_ticks, self.cfg.every)
        self._frame_size: list[int] | None = None
        self._geometry = "assumed"
        self._frames: dict[str, dict] = {}

    def wants(self, frame_id: int) -> bool:
        return is_tick(frame_id, self.cfg.every, self.cfg.tick_offset)

    @property
    def samples(self) -> dict:
        return self._frames

    def _camera_shifts(self) -> dict[str, tuple[float, float]] | None:
        """D's trusted camera shift in px per frame at each of its samples, or None."""
        fits = getattr(self.flow, "camera", None)
        if fits is None:
            return None
        gap = self.flow.cfg.gap
        return {k: (cam.tx / gap, cam.ty / gap) for k, (cam, ok) in fits.items() if ok}

    def process(self, frame_id: int, frame: np.ndarray) -> None:
        if not self.wants(frame_id):
            return
        if self._engine is None:
            self._frame_size = [frame.shape[1], frame.shape[0]]
            ground = ground_for(tuple(self._frame_size), self.camera,
                                self.cfg.assumed_altitude_m, self.cfg.assumed_hfov_deg)
            self._geometry = "assumed" if ground.assumed else "stated"
            self._engine = FeatureEngine(self.cfg, ground, self.fps)
        layers = Layers(self.density.samples, self.flow.samples, self.points.samples,
                        flow_units=self.flow.units,
                        density_max_age=self.density.cfg.max_age_frames,
                        flow_max_age=self.flow.every, flow_gap=self.flow.cfg.gap,
                        points_max_age=self.points.cfg.max_age_frames,
                        tracks=self.tracks.samples, camera=self._camera_shifts())
        step = self._engine.step(frame_id, layers)
        shape = (self.cfg.rows, self.cfg.cols)
        none = np.zeros(shape), np.zeros(shape, bool)

        def feature(name: str) -> tuple[np.ndarray, np.ndarray]:
            if name not in step.tick.values:
                return none
            return step.tick.values[name], step.tick.valid[name]

        risk, why = rule_score(*feature("density"), *feature("convergence"), self.rule)
        scored = step.scored
        flag = self._alert.update(frame_id, risk, scored)

        def grid(a: np.ndarray, decimals: int = 4) -> list:
            return np.round(np.where(scored, a, 0), decimals).tolist()

        sample = {"valid": scored.astype(int).tolist(), "risk": grid(risk),
                  "flag": flag.astype(int).tolist(),
                  "count_source": step.count_source.astype(int).tolist(),
                  "stop_go_valid": feature("stop_go")[1].astype(int).tolist()}
        for n in FEATURE_NAMES:
            sample[f"why_{n}"] = grid(why.get(n, np.zeros(shape)))
        self._frames[str(frame_id)] = sample

    def layer(self, clip_id: str) -> dict:
        if self._frame_size is None:
            raise ValueError(f"the clip has no tick frame (first is {self.cfg.tick_offset})")
        return {"schema_version": 1, "clip_id": clip_id, "layer": self.name, "type": "grid",
                "frame_size": self._frame_size,
                "grid": {"rows": self.cfg.rows, "cols": self.cfg.cols}, "units": "risk_0_1",
                "fields": list(FIELDS), "max_age_frames": self.cfg.every,
                "scorer": "rule", "geometry": self._geometry,
                "window_ticks": self.cfg.window_ticks, "threshold": self.rule.threshold,
                "persist_ticks": self.rule.persist_ticks,
                "critical_density": self.rule.critical_density, "frames": self._frames}
