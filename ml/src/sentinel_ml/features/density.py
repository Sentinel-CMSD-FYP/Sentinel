"""Density features (Ahmar): level, trend and spatial gradient of people per zone."""

from __future__ import annotations

import numpy as np

from sentinel_ml.features.api import feature
from sentinel_ml.features.window import Window


@feature("density_mean", needs=("density",), owner="ahmar")
def density_mean(w: Window) -> np.ndarray:
    """Mean people per zone over the window (people / zone)."""
    return np.nanmean(w.density, axis=0)


@feature("density_trend", needs=("density",), owner="ahmar")
def density_trend(w: Window) -> np.ndarray:
    """Least squares slope of people per zone over the window (people / zone / s).

    Positive means the zone is filling. This is what lets a score rise before the density
    itself is critical.
    """
    t = (np.arange(w.size) - (w.size - 1) / 2.0) * w.dt
    d = w.density
    ok = np.isfinite(d).all(axis=0)
    slope = np.tensordot(t, np.nan_to_num(d), axes=(0, 0)) / np.sum(t * t)
    return np.where(ok, slope, np.nan)


@feature("density_gradient", needs=("density",), owner="ahmar")
def density_gradient(w: Window) -> np.ndarray:
    """Spatial gradient magnitude of the window mean density (people / zone / zone).

    A zone beside a much denser one (a crowd front, the mouth of a funnel) scores high even
    when its own count is moderate. Zones on the grid edge use one sided differences.
    Computed on the mean over the window, so one noisy second does not move it.
    """
    m = np.nanmean(w.density, axis=0)
    ok = np.isfinite(w.density).all(axis=0)
    filled = np.where(ok, m, m[ok].mean() if ok.any() else 0.0)
    gy, gx = np.gradient(filled)
    g = np.hypot(gy, gx)
    return np.where(ok, g, np.nan)
