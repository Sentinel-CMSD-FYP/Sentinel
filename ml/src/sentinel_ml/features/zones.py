"""Feature functions, one per row of decision 0022 section 5. SIGNATURES ONLY, not implemented.

Every function returns ``(values, valid)``, two (rows, cols) arrays (``valid`` boolean). Zone
(row, col) has row 0 at the top. Distances are metres on the ground and times seconds; the
conversion from pixels uses ``sentinel_ml.geometry`` and assumes a straight-down camera. A
function must mark a zone invalid when its input is missing; it must never fill in a value.
Windowed arrays are (ticks, rows, cols), oldest first, as ``WindowBuffer.stack`` returns them.
"""

from __future__ import annotations

import numpy as np

Grid = tuple[np.ndarray, np.ndarray]


def resample_to_zones(values: np.ndarray, valid: np.ndarray, rows: int, cols: int,
                      min_cover: float = 0.5) -> Grid:
    """Area-weighted resampling of a source grid (for example D's 6 x 10) onto rows x cols.

    A zone is valid when valid source cells cover at least ``min_cover`` of its area.
    """
    raise NotImplementedError


def density(people: np.ndarray, people_valid: np.ndarray, zone_area_m2: float) -> Grid:
    """People per square metre from a count per zone."""
    raise NotImplementedError


def density_trend(window: np.ndarray, window_valid: np.ndarray, tick_s: float) -> Grid:
    """Least-squares slope of density over the window, people/m2 per second."""
    raise NotImplementedError


def density_gradient(values: np.ndarray, valid: np.ndarray, zone_w_m: float,
                     zone_h_m: float) -> Grid:
    """Size of the density difference to the neighbouring zones, people/m2 per metre."""
    raise NotImplementedError


def speed_mean(u: np.ndarray, v: np.ndarray, valid: np.ndarray) -> Grid:
    """Speed in m/s from the mean flow components (u right, v down), already resampled."""
    raise NotImplementedError


def speed_var(u: np.ndarray, v: np.ndarray, valid: np.ndarray) -> Grid:
    """Variance of speed over a zone and its 8 neighbours, (m/s)^2."""
    raise NotImplementedError


def convergence(u: np.ndarray, v: np.ndarray, valid: np.ndarray, zone_w_m: float,
                zone_h_m: float) -> Grid:
    """Negative divergence of the flow field, 1/s. Positive means movement inward."""
    raise NotImplementedError


def counter_flow(u: np.ndarray, v: np.ndarray, valid: np.ndarray) -> Grid:
    """Disagreement of flow directions around a zone: 0 one direction, 1 opposing."""
    raise NotImplementedError


def stop_go(tracks: dict[int, list[list[float]]], frame_size: tuple[int, int], rows: int,
            cols: int, fps: float) -> Grid:
    """Share of a zone's tracks that alternate between stopped and moving, 0 to 1.

    ``tracks`` is ``{frame_id: [[track_id, x, y, score], ...]}`` in original frame pixels, only
    frames up to the tick.
    """
    raise NotImplementedError
