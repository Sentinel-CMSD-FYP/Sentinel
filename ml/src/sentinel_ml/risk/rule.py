"""Rule based risk score: the baseline the learned models must beat, and the first scorer wired
into the pipeline (so the wiring is tested before any model exists).

risk = clip(projected_density / critical_density, 0, 1), where projected_density is the window
mean plus the trend times the horizon. A filling zone therefore scores high before it reaches
the critical value. The density gradient adds a smaller term for zones beside a dense front.

Contributions (for the explanation) are the three terms of the sum, so top features are exact
for this scorer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RuleConfig:
    critical_per_m2: float = 4.0
    zone_area_m2: float | None = None
    area_assumed_m2: float = 100.0
    horizon_s: float = 10.0
    flag_at: float = 0.7
    top_k: int = 3

    def __post_init__(self) -> None:
        if self.critical_per_m2 <= 0 or self.area_assumed_m2 <= 0 or self.horizon_s < 0:
            raise ValueError("critical density, area and horizon must be positive")
        if not 0 < self.flag_at <= 1:
            raise ValueError("flag_at must be in (0, 1]")


GRADIENT_WEIGHT = 0.25  # share of the score the gradient term can add, before clipping


def rule_score(feats: dict[str, np.ndarray], cfg: RuleConfig, area_m2: float | None
               ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """``(risk in [0,1], contribution per feature)`` for the zone grid. NaN stays NaN."""
    area = area_m2 or cfg.zone_area_m2 or cfg.area_assumed_m2
    crit = cfg.critical_per_m2 * area  # people per zone at the critical density
    parts = {
        "density_mean": feats["density_mean"] / crit,
        "density_trend": feats["density_trend"] * cfg.horizon_s / crit,
        "density_gradient": GRADIENT_WEIGHT * feats["density_gradient"] / crit,
    }
    total = sum(parts.values())
    return np.clip(total, 0.0, 1.0), parts
