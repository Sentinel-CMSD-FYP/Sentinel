"""The ``risk`` grid layer behind the common pipeline interface (decisions 0022, 0023, 0008).

It reads the samples of the density and flow modules, and of the points and tracks modules when
they run, and scores a zone only after a full window of valid inputs. Everything else is
"not enough history" (``valid`` 0), never "low risk".

Offline it runs last on every frame. Live it runs in its own thread (it has no ``needs``): on a
tick it waits up to ``wait_s`` for the slower models' samples, then scores with what exists, so a
late model makes zones unscored instead of stalling the stream. Ticks lost live are gaps, which
empty the window and reset the alert count, so no score is stretched over missing time.

Which inputs run decides what is scored:

* density and flow only (the live site engine): zone counts come from A (``count_rule`` is
  ``a_only`` in the layer), stop and go is invalid. Its flags are labelled that way.
* with points: the Tier 1 rule, A where its frame total is above 200, otherwise B's points.
* with tracks too: the stop and go feature (optional, it never blocks a score).

Known limit: the check "A sees people where B sees almost none" is not implemented yet, so when
A's frame total is at most 200 the counts come from B, and B missing people lowers the risk.
"""

from __future__ import annotations

import time

import numpy as np

from sentinel_ml.features import FEATURE_NAMES, FeatureConfig, is_tick, latest_usable
from sentinel_ml.features.engine import FeatureEngine, Layers
from sentinel_ml.features.units import ground_for

from .persistence import AlertPersistence
from .rule import RuleConfig, rule_score, smooth_density

FIELDS = ["risk", "flag", "history", "count_source", "stop_go_valid",
          *(f"why_{n}" for n in FEATURE_NAMES)]


def _recent(samples: dict, n: int | None = None) -> dict:
    """A copy of ``samples`` (the newest ``n``): another thread may be adding to the original."""
    items = list(samples.items())
    return dict(items if n is None else items[-n:])


class RiskModule:
    name = "risk"
    live = False  # run_live sets True: then wait up to ``wait_s`` for slower models' samples

    def __init__(self, density, flow, points=None, tracks=None, cfg: FeatureConfig | None = None,
                 rule: RuleConfig | None = None, fps: float | None = None,
                 camera: dict | None = None, scorer=None, wait_s: float = 1.0,
                 extras: dict | None = None) -> None:
        if not fps or fps <= 0:
            raise ValueError("the risk module needs the clip's fps")
        if tracks is not None and points is None:
            raise ValueError("tracks need the points layer")
        self.density, self.flow, self.points, self.tracks = density, flow, points, tracks
        self.cfg, self.rule, self.fps = cfg or FeatureConfig(), rule or RuleConfig(), fps
        self.camera, self.scorer, self.wait_s = camera, scorer, wait_s
        # trained scorers run beside the main one live, so the site can switch its display
        # between them without a restart (decision 0039); they never drive the alert counter here
        self.extras = dict(extras or {})
        self.scorer_name = getattr(scorer, "name", "rule") if scorer is not None else "rule"
        if flow.every != self.cfg.every or flow.cfg.gap > self.cfg.tick_offset:
            raise ValueError("flow must sample every tick, with its gap at most tick_offset")
        self._engine: FeatureEngine | None = None
        self._alert = AlertPersistence(self.cfg.rows, self.cfg.cols, self.rule.threshold,
                                       self.rule.persist_ticks, self.cfg.every)
        self._frame_size: list[int] | None = None
        self._geometry = "assumed"
        self._frames: dict[str, dict] = {}
        sg = self.cfg.stop_go  # frames of per frame samples that stop and go looks back over
        self._span = int(sg.steps * sg.step_s * fps) + self.cfg.every + 10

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
        return {k: (cam.tx / gap, cam.ty / gap) for k, (cam, ok) in list(fits.items()) if ok}

    def _layers(self) -> Layers:
        points = _recent(self.points.samples, self._span) if self.points is not None else None
        tracks = _recent(self.tracks.samples, self._span) if self.tracks is not None else None
        return Layers(_recent(self.density.samples), _recent(self.flow.samples), points,
                      flow_units=self.flow.units,
                      density_max_age=self.density.cfg.max_age_frames,
                      flow_max_age=self.flow.every, flow_gap=self.flow.cfg.gap,
                      points_max_age=self.points.cfg.max_age_frames if self.points else 1,
                      tracks=tracks, camera=self._camera_shifts())

    @staticmethod
    def _inputs_ready(layers: Layers, t: int) -> bool:
        """Every running input has the sample a tick at frame ``t`` may use."""
        if latest_usable(map(int, layers.density), t, layers.density_max_age) is None:
            return False
        if latest_usable(map(int, layers.flow), t, layers.flow_max_age, layers.flow_gap) is None:
            return False
        if layers.points is not None and latest_usable(
                map(int, layers.points), t, layers.points_max_age) is None:
            return False
        return layers.tracks is None or str(t) in layers.tracks

    def _wait_for_inputs(self, t: int) -> Layers:
        deadline = time.monotonic() + (self.wait_s if self.live else 0.0)
        while True:
            layers = self._layers()
            if self._inputs_ready(layers, t) or time.monotonic() >= deadline:
                return layers
            time.sleep(0.02)

    def process(self, frame_id: int, frame: np.ndarray) -> None:
        if not self.wants(frame_id):
            return
        size = [frame.shape[1], frame.shape[0]]
        if self._frame_size is None:
            self._frame_size = size
        elif size != self._frame_size:
            raise ValueError(f"frame {frame_id} is {size}, earlier frames are {self._frame_size}")
        if self._engine is None:
            ground = ground_for(tuple(size), self.camera, self.cfg.assumed_altitude_m,
                                self.cfg.assumed_hfov_deg)
            self._geometry = ("measured" if ground.fits else
                              "assumed" if ground.assumed else "stated")
            self._engine = FeatureEngine(self.cfg, ground, self.fps)
        step = self._engine.step(frame_id, self._wait_for_inputs(frame_id))
        shape = (self.cfg.rows, self.cfg.cols)
        none = np.zeros(shape), np.zeros(shape, bool)

        def feature(name: str) -> tuple[np.ndarray, np.ndarray]:
            if name not in step.tick.values:
                return none
            return step.tick.values[name], step.tick.valid[name]

        scored = step.scored
        if self.scorer is None:
            density = feature("density")
            if self.rule.smooth_ticks > 1:  # decision 0045: less of A's noise from tick to tick
                density = smooth_density(*self._engine.window.stack("density"),
                                         self.rule.smooth_ticks)
            risk, why = rule_score(*density, *feature("convergence"), self.rule,
                                   *feature("density_trend"))
        else:
            lags = getattr(self.scorer, "lags", 0)
            history = self._engine.window.stack("density")[0][-lags:] if lags else None
            risk, why = (self.scorer(step.tick.values, step.tick.valid, history) if lags
                         else self.scorer(step.tick.values, step.tick.valid))
            scored = scored & np.isfinite(risk)  # a model that cannot score a zone: unscored
            risk = np.nan_to_num(risk)
            why = {n: np.nan_to_num(v) for n, v in why.items()}
        flag = self._alert.update(frame_id, risk, scored)

        def grid(a: np.ndarray, decimals: int = 4) -> list:
            return np.round(np.where(scored, a, 0), decimals).tolist()

        sample = {"valid": scored.astype(int).tolist(), "risk": grid(risk),
                  "flag": flag.astype(int).tolist(),
                  "history": self._engine.window.history().tolist(),
                  "count_source": step.count_source.astype(int).tolist(),
                  "stop_go_valid": feature("stop_go")[1].astype(int).tolist()}
        if self.live:
            for name, extra in self.extras.items():
                lags = getattr(extra, "lags", 0)
                hist = self._engine.window.stack("density")[0][-lags:] if lags else None
                e_risk, _ = extra(step.tick.values, step.tick.valid, hist) if lags else extra(
                    step.tick.values, step.tick.valid)
                e_ok = step.scored & np.isfinite(e_risk)
                sample[f"risk_{name}"] = np.round(np.where(e_ok, np.nan_to_num(e_risk), 0),
                                                  4).tolist()
                sample[f"valid_{name}"] = e_ok.astype(int).tolist()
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
                "scorer": self.scorer_name, "geometry": self._geometry,
                "count_rule": "a_above_200_else_b" if self.points is not None else "a_only",
                "stop_go": self.tracks is not None,
                "window_ticks": self.cfg.window_ticks, "threshold": self.rule.threshold,
                "persist_ticks": self.rule.persist_ticks,
                "critical_density": self.rule.critical_density,
                "horizon_s": self.rule.horizon_s, "frames": self._frames}
