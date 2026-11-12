"""The ``risk`` grid layer: Tier 2 behind the common module interface (decision 0008).

Once per second (``every`` frames) the module reads the density, flow and tracks samples of
that second, pushes them into a ``WindowBuffer`` and scores every zone that is *ready* (valid
for the whole window). Other zones get ``valid`` 0, so the viewer draws them grey ("not enough
history"); a score is never carried over from an earlier second.

The layer is a plain ``grid`` layer (schema unchanged). Fields, all ``rows x cols``:

* ``risk``    0 to 1, only meaningful where ``valid`` is 1
* ``flag``    1 where risk >= ``flag_at``
* ``history`` ticks of valid history, 0 to ``window`` (drives the grey "filling up" display)
* ``top1`` ... ``topK``  index into the layer's ``feature_names`` of the features that
  pushed the zone up most, -1 where none (FR5, explanation of a flag)

Extra layer keys (readers ignore what they do not know): ``feature_names``, ``window``,
``flag_at``, ``scorer``.

The module reads other modules' ``samples`` and is not in their chain, so it needs no change to
``run_clip`` (modules run in order, risk last) and runs in its own thread live. Flow stores a
sample under the first frame of its pair, so a tick is scored ``lag`` frames after it.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from sentinel_ml.features import FEATURES, WindowBuffer, compute, layers_needed
from sentinel_ml.risk.rule import RuleConfig, rule_score
from sentinel_ml.risk.scorer import ScorerConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RiskConfig:
    rows: int = 9
    cols: int = 16
    every: int = 25
    window: int = 10
    lag: int = 5
    wait_s: float = 3.0
    features: tuple[str, ...] = ("density_mean", "density_trend", "density_gradient")
    rule: RuleConfig = RuleConfig()
    scorer: ScorerConfig = ScorerConfig()

    def __post_init__(self) -> None:
        if min(self.rows, self.cols, self.every, self.window) < 1 or self.window < 2:
            raise ValueError("rows, cols, every must be positive and window at least 2")
        if not 0 <= self.lag < self.every:
            raise ValueError("lag must be in [0, every)")

    @classmethod
    def from_yaml(cls, path: str | Path) -> RiskConfig:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        raw["rule"] = RuleConfig(**raw.get("rule", {}))
        raw["scorer"] = ScorerConfig(**(raw.get("scorer") or {}))
        raw["features"] = tuple(raw.get("features", cls.features))
        return cls(**raw)


class RiskModule:
    """Risk per zone from the Tier 1 samples. ``sources`` maps layer name to its module."""

    name = "risk"
    live = False  # run_live sets True: then wait up to cfg.wait_s for a slower model's sample

    def __init__(self, sources: dict, cfg: RiskConfig | None = None, fps: float | None = None,
                 zone_area_m2: float | None = None, scorer=None) -> None:
        self.cfg = cfg or RiskConfig()
        self.sources = sources
        self.fps = fps
        names = [n for n in self.cfg.features if n in FEATURES]
        for n in self.cfg.features:
            if n not in FEATURES:
                logger.warning("risk: feature %r is not registered, skipped", n)
        if not names:
            raise ValueError("no registered features to score with")
        self.feature_names = names
        self.layers = layers_needed(names)
        missing = [n for n in self.layers if n not in sources]
        if missing:
            raise ValueError(f"risk needs the {missing} layers, which were not given")
        self.zone_area_m2 = zone_area_m2
        self.scorer = scorer or self._rule
        self.scorer_name = getattr(self.scorer, "name", "rule")
        self._buf: WindowBuffer | None = None
        self._frame_size: list[int] | None = None
        self._last_tick: int | None = None
        self._frames: dict[str, dict] = {}

    # -- module interface -------------------------------------------------------------------
    def wants(self, frame_id: int) -> bool:
        return frame_id % self.cfg.every == self.cfg.lag

    @property
    def samples(self) -> dict:
        return self._frames

    def process(self, frame_id: int, frame: np.ndarray) -> None:
        cfg = self.cfg
        if not self.wants(frame_id):
            return
        size = [frame.shape[1], frame.shape[0]]
        if self._frame_size is None:
            self._frame_size = size
        elif size != self._frame_size:
            raise ValueError(f"frame {frame_id} is {size}, earlier frames are {self._frame_size}")
        tick = frame_id - cfg.lag
        if self._buf is None:
            dt = cfg.every / self.fps if self.fps else 1.0
            units = getattr(self.sources.get("flow"), "units", "px_per_frame")
            self._buf = WindowBuffer(cfg.rows, cfg.cols, cfg.window, self.layers, dt=dt,
                                     frame_size=(size[0], size[1]), flow_units=units,
                                     zone_area_m2=self.zone_area_m2)
        buf = self._buf
        if self._last_tick is not None:  # ticks lost live are gaps, so the dwell stays honest
            for missed in range(self._last_tick + cfg.every, tick, cfg.every):
                buf.push(missed, {})
        self._last_tick = tick
        samples = {n: self._wait_for(n, tick) for n in self.layers if n != "tracks"}
        tracks = self._tracks_of(tick) if "tracks" in self.layers else ()
        buf.push(tick, samples, tracks)
        self._frames[str(tick)] = self._score(buf)

    def layer(self, clip_id: str) -> dict:
        if self._frame_size is None:
            raise ValueError(f"no frame id is {self.cfg.lag} past a multiple of {self.cfg.every}")
        cfg = self.cfg
        return {"schema_version": 1, "clip_id": clip_id, "layer": self.name, "type": "grid",
                "frame_size": self._frame_size, "grid": {"rows": cfg.rows, "cols": cfg.cols},
                "units": "risk_0_1", "fields": self._fields(), "max_age_frames": cfg.every,
                "feature_names": self.feature_names, "window": cfg.window,
                "flag_at": cfg.rule.flag_at, "scorer": self.scorer_name,
                "frames": self._frames}

    # -- internals --------------------------------------------------------------------------
    def _fields(self) -> list[str]:
        return ["risk", "flag", "history"] + [f"top{i + 1}" for i in range(self.cfg.rule.top_k)]

    def _wait_for(self, layer: str, tick: int) -> dict | None:
        samples = self.sources[layer].samples
        key = str(tick)
        deadline = time.monotonic() + (self.cfg.wait_s if self.live else 0.0)
        while key not in samples and time.monotonic() < deadline:
            time.sleep(0.02)
        return samples.get(key)

    def _tracks_of(self, tick: int) -> tuple:
        out = []
        samples = self.sources["tracks"].samples
        for f in range(tick - self.cfg.every + 1, tick + 1):
            rows = samples.get(str(f))
            if rows is not None:
                out.append((f, np.asarray(rows, dtype=float).reshape(-1, 4)))
        return tuple(out)

    def _rule(self, feats: dict[str, np.ndarray], w) -> tuple[np.ndarray, dict]:
        return rule_score(feats, self.cfg.rule, w.zone_area_m2)

    def _score(self, buf: WindowBuffer) -> dict:
        cfg, k = self.cfg, self.cfg.rule.top_k
        ready = buf.ready()
        shape = (cfg.rows, cfg.cols)
        risk, flag = np.zeros(shape), np.zeros(shape, dtype=int)
        top = np.full((k, *shape), -1, dtype=int)
        if ready.any():
            w = buf.view()
            feats = compute(self.feature_names, w)
            score, parts = self.scorer(feats, w)
            ok = ready & np.isfinite(score)
            ready = ok
            risk = np.where(ok, score, 0.0)
            flag = (ok & (risk >= cfg.rule.flag_at)).astype(int)
            names = [n for n in self.feature_names if n in parts]
            if names:
                contrib = np.stack([np.nan_to_num(parts[n]) for n in names])  # (F, R, C)
                order = np.argsort(-contrib, axis=0)[:k]  # best first
                best = np.take_along_axis(contrib, order, axis=0)
                idx = np.array([self.feature_names.index(n) for n in names])[order]
                top[: len(order)] = np.where((best > 0) & flag.astype(bool), idx, -1)
        sample = {"valid": ready.astype(int).tolist(), "risk": np.round(risk, 4).tolist(),
                  "flag": flag.tolist(), "history": buf.history().tolist()}
        for i in range(k):
            sample[f"top{i + 1}"] = top[i].tolist()
        return sample
