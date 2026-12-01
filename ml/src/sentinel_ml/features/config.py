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

    def __post_init__(self) -> None:
        if min(self.rows, self.cols, self.every, self.window_ticks) < 1:
            raise ValueError("rows, cols, every and window_ticks must be at least 1")
        if not 0 <= self.tick_offset < self.every:
            raise ValueError("tick_offset must be from 0 to every - 1")

    @classmethod
    def from_yaml(cls, path: str | Path) -> FeatureConfig:
        return cls(**(yaml.safe_load(Path(path).read_text()) or {}))
