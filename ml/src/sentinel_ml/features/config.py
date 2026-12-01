"""Settings shared by the Tier 2 features (``ml/configs/risk.yaml``, decision 0022)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class FeatureConfig:
    rows: int = 9  # zones down the frame
    cols: int = 16  # zones across the frame
    every: int = 25  # frames between ticks
    tick_offset: int = 5  # first tick frame; D's gap, so D's sample of that period exists
    window_ticks: int = 10  # ticks a zone must be valid before it is scored
    assumed_altitude_m: float = 60.0  # used only when a clip states no altitude
    assumed_hfov_deg: float = 84.0  # used only when a clip states no field of view
    min_cover: float = 0.5  # share of a zone that valid flow cells must cover
    counter_flow_min_speed: float = 0.1  # m/s

    def __post_init__(self) -> None:
        if min(self.rows, self.cols, self.every, self.window_ticks) < 1:
            raise ValueError("rows, cols, every and window_ticks must be at least 1")
        if not 0 <= self.tick_offset < self.every:
            raise ValueError("tick_offset must be from 0 to every - 1")
        if not (self.assumed_altitude_m > 0 and 0 < self.assumed_hfov_deg < 180):
            raise ValueError("assumed camera values are out of range")
        if not 0 < self.min_cover <= 1 or self.counter_flow_min_speed < 0:
            raise ValueError("min_cover must be in (0, 1] and the minimum speed not negative")

    @classmethod
    def from_yaml(cls, path: str | Path) -> FeatureConfig:
        return cls(**(yaml.safe_load(Path(path).read_text()) or {}))
