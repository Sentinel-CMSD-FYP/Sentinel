"""Sliding window over the zone grid, with the dwell check (Tier 2, decision 0008).

Tier 1 layers arrive at different rates and on different grids (density 9 x 16, flow 6 x 10,
tracks every frame). The window puts them on one grid, the *zone grid* (density's 9 x 16), and
keeps the last ``size`` one second ticks. A zone is **ready** only when every layer the features
need was valid in it for ``size`` ticks in a row (the dwell rule). Not ready means "not enough
history": the risk layer shows it grey and never reuses an old score as a new one.

One code path serves replay and live: both call ``WindowBuffer.push`` once per tick.

    buf = WindowBuffer(rows=9, cols=16, size=10, layers=("density", "flow"))
    buf.push(tick_id, {"density": density_sample, "flow": flow_sample})
    if buf.ready().any():
        w = buf.view()          # w.density is (10, 9, 16), NaN where invalid
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

FLOW_FIELDS = ("u", "v", "speed")


def resample_nearest(a: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Nearest neighbour resample of a 2D array onto ``rows x cols`` (by zone centre)."""
    r, c = a.shape
    ri = np.minimum(((np.arange(rows) + 0.5) * r / rows).astype(int), r - 1)
    ci = np.minimum(((np.arange(cols) + 0.5) * c / cols).astype(int), c - 1)
    return a[np.ix_(ri, ci)]


def sample_to_zones(sample: dict | None, field_names: tuple[str, ...], rows: int, cols: int
                    ) -> dict[str, np.ndarray] | None:
    """One grid sample (``valid`` plus value matrices) as float arrays on the zone grid.

    Cells with ``valid`` 0 become NaN. Returns None for a missing sample (a gap).
    """
    if sample is None:
        return None
    valid = resample_nearest(np.asarray(sample["valid"], dtype=float), rows, cols) > 0.5
    out = {}
    for name in field_names:
        if name not in sample:
            continue
        a = resample_nearest(np.asarray(sample[name], dtype=float), rows, cols)
        out[name] = np.where(valid & np.isfinite(a), a, np.nan)
    return out


@dataclass(frozen=True)
class Window:
    """What a feature function gets: the last ``size`` ticks on the zone grid.

    Arrays are ``(size, rows, cols)``, oldest tick first, NaN where the layer was not valid.
    ``density`` is people per zone, ``u``/``v``/``speed`` the flow in the layer's units
    (``flow_units``). ``tracks[i]`` holds the track rows ``[id, x, y, score]`` seen between tick
    ``i - 1`` and tick ``i``, as ``(frame_id, rows)`` pairs. ``dt`` is seconds between ticks.
    """

    ticks: tuple[int, ...]
    rows: int
    cols: int
    dt: float
    frame_size: tuple[int, int]
    density: np.ndarray | None = None
    u: np.ndarray | None = None
    v: np.ndarray | None = None
    speed: np.ndarray | None = None
    flow_units: str = "px_per_frame"
    tracks: tuple[tuple[tuple[int, np.ndarray], ...], ...] = ()
    zone_area_m2: float | None = None  # ground area of one zone, when the camera is known
    extra: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.ticks)

    def zone_of(self, x: float, y: float) -> tuple[int, int]:
        """Zone (row, col) holding the pixel (x, y)."""
        w, h = self.frame_size
        return (min(max(int(y * self.rows / h), 0), self.rows - 1),
                min(max(int(x * self.cols / w), 0), self.cols - 1))


class WindowBuffer:
    """The last ``size`` ticks plus a per zone, per layer count of ticks valid in a row."""

    def __init__(self, rows: int, cols: int, size: int, layers: tuple[str, ...] = ("density",),
                 dt: float = 1.0, frame_size: tuple[int, int] = (1920, 1080),
                 flow_units: str = "px_per_frame", zone_area_m2: float | None = None) -> None:
        if size < 2:
            raise ValueError("a window needs at least 2 ticks")
        if rows < 1 or cols < 1:
            raise ValueError("rows and cols must be positive")
        self.rows, self.cols, self.size, self.layers = rows, cols, size, tuple(layers)
        self.dt, self.frame_size = dt, tuple(frame_size)
        self.flow_units, self.zone_area_m2 = flow_units, zone_area_m2
        self._ticks: deque[int] = deque(maxlen=size)
        self._data: deque[dict[str, dict[str, np.ndarray] | None]] = deque(maxlen=size)
        self._tracks: deque[tuple] = deque(maxlen=size)
        self.run = {name: np.zeros((rows, cols), dtype=int) for name in self.layers}

    def push(self, tick: int, samples: dict[str, dict | None], tracks: tuple = ()) -> None:
        """Add one tick. ``samples[layer]`` is the layer's grid sample for this tick, or None
        for a gap; a missing layer counts as a gap. ``tracks`` are ``(frame_id, rows)`` pairs."""
        if self._ticks and tick <= self._ticks[-1]:
            raise ValueError(f"tick {tick} is not after tick {self._ticks[-1]}")
        converted: dict[str, dict[str, np.ndarray] | None] = {}
        for name in self.layers:
            if name == "tracks":
                converted[name] = {}
                continue
            names = FLOW_FIELDS if name == "flow" else (name,)
            converted[name] = sample_to_zones(samples.get(name), names, self.rows, self.cols)
        for name in self.layers:
            if name == "tracks":
                self.run[name] = self.run[name] + 1 if tracks else np.zeros_like(self.run[name])
                continue
            c = converted[name]
            ok = np.zeros((self.rows, self.cols), dtype=bool)
            if c:
                ok = np.isfinite(next(iter(c.values())))
            self.run[name] = np.where(ok, self.run[name] + 1, 0)
        self._ticks.append(tick)
        self._data.append(converted)
        self._tracks.append(tuple(tracks))

    def ready(self) -> np.ndarray:
        """Zones valid in every needed layer for ``size`` ticks in a row (bool ``rows x cols``)."""
        ok = np.ones((self.rows, self.cols), dtype=bool)
        for name in self.layers:
            ok &= self.run[name] >= self.size
        return ok

    def history(self) -> np.ndarray:
        """Ticks of valid history per zone (the smallest over the layers, capped at ``size``)."""
        h = np.full((self.rows, self.cols), self.size)
        for name in self.layers:
            h = np.minimum(h, self.run[name])
        return h

    def view(self) -> Window:
        """The window as arrays; needs ``size`` ticks pushed (earlier ticks are padded NaN)."""
        n = len(self._ticks)

        def stack(layer: str, name: str) -> np.ndarray | None:
            if layer not in self.layers:
                return None
            gap = np.full((self.rows, self.cols), np.nan)
            frames = [(d.get(layer) or {}).get(name, gap) if d.get(layer) else gap
                      for d in self._data]
            frames = [gap] * (self.size - n) + frames
            return np.stack(frames)

        pad = ((),) * (self.size - n)
        return Window(
            ticks=tuple(self._ticks), rows=self.rows, cols=self.cols, dt=self.dt,
            frame_size=self.frame_size, density=stack("density", "density"),
            u=stack("flow", "u"), v=stack("flow", "v"), speed=stack("flow", "speed"),
            flow_units=self.flow_units, tracks=pad + tuple(self._tracks),
            zone_area_m2=self.zone_area_m2)
