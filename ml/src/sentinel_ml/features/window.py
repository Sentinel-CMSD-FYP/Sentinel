"""The window of recent feature ticks, and the rule for when a zone may be scored.

One ``Tick`` holds every feature as a ``rows x cols`` array with its own validity mask. A zone is
scored only if all required features are valid in each of the last ``window_ticks`` ticks. A
missing tick (a gap in time) empties the window: old data is never stretched over a gap, and an
unscored zone is "unknown", never "low risk".
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .config import FeatureConfig

# The fixed feature order (decision 0022, section 5). Trained models must be loaded only if the
# order they were trained with equals this one.
FEATURE_NAMES = ("density", "density_trend", "density_gradient", "speed_mean", "speed_var",
                 "convergence", "counter_flow", "stop_go")
OPTIONAL = frozenset({"stop_go"})  # may be invalid in a scored zone (it has its own flag)
REQUIRED = tuple(n for n in FEATURE_NAMES if n not in OPTIONAL)
FLOW_FEATURES = frozenset({"speed_mean", "speed_var", "convergence", "counter_flow"})
DENSITY_ONLY = tuple(n for n in REQUIRED if n not in FLOW_FEATURES)  # with flow_optional


@dataclass(frozen=True)
class Tick:
    """Values of one tick. Every array is (rows, cols); ``valid`` arrays are boolean."""

    frame_id: int
    values: Mapping[str, np.ndarray]
    valid: Mapping[str, np.ndarray]


class WindowBuffer:
    """Keeps the last ``window_ticks`` ticks, which must be exactly ``every`` frames apart."""

    def __init__(self, cfg: FeatureConfig | None = None) -> None:
        self.cfg = cfg or FeatureConfig()
        self._ticks: deque[Tick] = deque(maxlen=self.cfg.window_ticks)

    def __len__(self) -> int:
        return len(self._ticks)

    def push(self, tick: Tick) -> None:
        """Add the next tick. A later frame than expected empties the window first.

        Raises ``ValueError`` for a frame that is not later than the last one, or for a missing
        or wrongly shaped array. Values in invalid cells are ignored; valid ones must be finite.
        """
        shape = (self.cfg.rows, self.cfg.cols)
        unknown = (set(tick.values) | set(tick.valid)) - set(FEATURE_NAMES)
        if unknown:
            raise ValueError(f"unknown features {sorted(unknown)}")
        for name in tick.values.keys() | tick.valid.keys():
            if name not in tick.values or name not in tick.valid:
                raise ValueError(f"{name}: needs both values and valid")
            v, m = np.asarray(tick.values[name]), np.asarray(tick.valid[name])
            if v.shape != shape or m.shape != shape:
                raise ValueError(f"{name}: arrays must be {shape}")
            if m.dtype != bool:
                raise ValueError(f"{name}: valid must be boolean")
            if not np.isfinite(v[m]).all():
                raise ValueError(f"{name}: a valid zone holds a non-finite value")
        if self._ticks:
            last = self._ticks[-1].frame_id
            if tick.frame_id <= last:
                raise ValueError(f"tick {tick.frame_id} is not after the last tick {last}")
            if tick.frame_id - last != self.cfg.every:
                self._ticks.clear()
        self._ticks.append(tick)

    def _valid(self, name: str) -> np.ndarray:
        """(ticks held, rows, cols) validity of ``name``; a tick without it is all invalid."""
        none = np.zeros((self.cfg.rows, self.cfg.cols), bool)
        return np.stack([np.asarray(t.valid.get(name, none)) for t in self._ticks])

    def history(self, required: Sequence[str] = REQUIRED) -> np.ndarray:
        """Per zone: how many of the newest ticks in a row have every required feature valid."""
        count = np.zeros((self.cfg.rows, self.cfg.cols), int)
        if not self._ticks:
            return count
        ok = np.logical_and.reduce([self._valid(n) for n in required])  # (ticks, rows, cols)
        return np.logical_and.accumulate(ok[::-1], axis=0).sum(axis=0)

    def scored(self, required: Sequence[str] = REQUIRED) -> np.ndarray:
        """Boolean (rows, cols): the zones that may be scored at the newest tick."""
        return self.history(required) >= self.cfg.window_ticks

    def stack(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """``(values, valid)`` of one feature, each (ticks held, rows, cols), oldest first.

        Values in invalid cells are returned as NaN so they cannot be used by mistake.
        """
        if name not in FEATURE_NAMES:
            raise ValueError(f"unknown feature {name!r}")
        if not self._ticks:
            empty = (0, self.cfg.rows, self.cfg.cols)
            return np.empty(empty), np.empty(empty, bool)
        nan = np.full((self.cfg.rows, self.cfg.cols), np.nan)
        values = np.stack([np.asarray(t.values.get(name, nan), float) for t in self._ticks])
        valid = self._valid(name)
        return np.where(valid, values, np.nan), valid
