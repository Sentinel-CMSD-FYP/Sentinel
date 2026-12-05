"""The rule-based risk score: how close a zone's density is to the critical density.

``risk = min(1, d * (1 + w * c))`` with ``d = clip(density / critical, 0, 1)`` and
``c = clip(convergence / reference, 0, 1)``. The convergence weight ``w`` is 0 by default, so
the score is the density term alone. Convergence can only raise a score, never create one.

Optional projection (``horizon_s`` above 0, off by default, baseline B2 of decision 0027): the
density is first replaced by ``density + trend * horizon_s``, so a filling zone scores before it
reaches the critical value. It needs a valid trend; a zone without one scores 0 (unscored).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class RuleConfig:
    critical_density: float = 5.0  # people per m2
    threshold: float = 1.0  # flag when risk >= threshold
    persist_ticks: int = 3
    convergence_weight: float = 0.0
    convergence_ref: float | None = None  # 1/s
    horizon_s: float = 0.0  # seconds of density trend added before scoring; 0 = no projection
    smooth_ticks: int = 1  # mean of the zone's density over this many latest ticks; 1 = none (0045)

    def __post_init__(self) -> None:
        if not self.critical_density > 0:
            raise ValueError("critical_density must be positive")
        if not 0 < self.threshold <= 1 or self.persist_ticks < 1:
            raise ValueError("threshold must be in (0, 1] and persist_ticks at least 1")
        if self.smooth_ticks < 1:
            raise ValueError("smooth_ticks must be at least 1")
        if self.convergence_weight < 0 or self.horizon_s < 0:
            raise ValueError("convergence_weight and horizon_s cannot be negative")
        if self.convergence_weight > 0 and not (self.convergence_ref or 0) > 0:
            raise ValueError("a convergence weight needs a positive convergence_ref")

    @classmethod
    def from_yaml(cls, path: str | Path) -> RuleConfig:
        data = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown settings {sorted(unknown)}")
        return cls(**data)


def smooth_density(values: np.ndarray, valid: np.ndarray,
                   ticks: int) -> tuple[np.ndarray, np.ndarray]:
    """Trailing mean of each zone's valid density over the latest ``ticks`` ticks (decision 0045).

    ``values`` and ``valid`` are (ticks held, rows, cols), oldest first, as ``WindowBuffer.stack``
    gives them. A zone stays valid only where its newest tick is valid.
    """
    values, valid = np.asarray(values, float)[-ticks:], np.asarray(valid, bool)[-ticks:]
    n = valid.sum(axis=0)
    mean = np.where(valid, np.nan_to_num(values), 0.0).sum(axis=0) / np.maximum(n, 1)
    return mean, valid[-1]


def rule_score(density: np.ndarray, density_valid: np.ndarray, convergence: np.ndarray,
               convergence_valid: np.ndarray, cfg: RuleConfig,
               trend: np.ndarray | None = None, trend_valid: np.ndarray | None = None
               ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """``(risk, why)`` per zone, 0 to 1. ``why[feature]`` is the part of the score it caused.

    Zones without a valid density get 0 here; the caller must treat them as unscored, not safe.
    """
    if cfg.horizon_s > 0:
        if trend is None or trend_valid is None:
            raise ValueError("a projection (horizon_s above 0) needs the density trend")
        density_valid = density_valid & trend_valid
        density = density + np.where(trend_valid, trend, 0.0) * cfg.horizon_s
    d = np.where(density_valid, np.clip(density / cfg.critical_density, 0.0, 1.0), 0.0)
    c = np.zeros(d.shape)
    if cfg.convergence_weight > 0:
        c = np.where(convergence_valid, np.clip(convergence / cfg.convergence_ref, 0.0, 1.0), 0.0)
    risk = np.minimum(1.0, d * (1.0 + cfg.convergence_weight * c))
    return risk, {"density": d, "convergence": risk - d}
