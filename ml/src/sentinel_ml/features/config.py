"""Settings shared by the Tier 2 features (``ml/configs/risk.yaml``, decision 0022)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class StopGoConfig:
    """Settings of the stop-and-go feature (decision 0029). Speeds in m/s. Not tuned."""

    stop_speed: float = 0.2  # slower is "stopped"
    move_speed: float = 0.5  # faster is "moving"; in between a track keeps its state
    step_s: float = 1.0  # time over which one speed is measured
    steps: int = 10  # steps looked back over
    min_steps: int = 5  # speeds a track needs to count
    min_changes: int = 2  # state changes that make a track "alternating"
    min_tracks: int = 3  # eligible tracks a zone needs
    min_share: float = 0.5  # eligible tracks as a share of B's points in the zone

    def __post_init__(self) -> None:
        if not 0 <= self.stop_speed < self.move_speed:
            raise ValueError("need 0 <= stop_speed < move_speed")
        if not self.step_s > 0 or min(self.steps, self.min_changes, self.min_tracks) < 1:
            raise ValueError("step_s, steps, min_changes and min_tracks must be positive")
        if not 1 <= self.min_steps <= self.steps or not 0 <= self.min_share <= 1:
            raise ValueError("min_steps must be in [1, steps] and min_share in [0, 1]")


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
    stop_go: StopGoConfig = field(default_factory=StopGoConfig)
    # a zone may be scored on its density features alone when D has no valid flow there (a fast
    # drone whose flow is gated, decision 0035 section 11); risk then misses convergence only
    flow_optional: bool = False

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
        data = yaml.safe_load(Path(path).read_text()) or {}
        if "stop_go" in data:
            data["stop_go"] = StopGoConfig(**data["stop_go"])
        return cls(**data)
