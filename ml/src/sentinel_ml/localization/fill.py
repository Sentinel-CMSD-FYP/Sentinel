"""Fill the zones where Model B misses people with points from Model A's density peaks.

B (DOT) was trained on DroneCrowd, where a person is a few pixels seen from above. On footage
filmed lower or at an angle it finds almost nobody (decision 0035: 96 % missed), while A (with the
QNRF model, section 8) still counts well. Density peaks place people less precisely than B
(DroneCrowd val point F1 at 10 px: 0.55 against B's 0.87), so they are used only where B clearly
fails: per zone, when A sees at least ``min_people`` and B finds fewer than ``ratio`` times A's
count. In such a zone B's points are replaced by A's ``round(count)`` strongest peaks, taken from
whichever of A's two models gave the zone its count. Filled points carry ``score`` (0.5), so they
pass the tracker's 0.35 cut and can be told apart from B's own scores.

The decision is made every ``check_every`` frames (A runs on that frame) and held until the next
check; while any zone is filled, A also runs on the frames in between to place its peaks.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FillConfig:
    ratio: float = 0.5  # a zone is filled when B finds fewer than ratio x A's people in it
    min_people: float = 3.0  # and A sees at least this many there
    check_every: int = 25  # frames between decisions (A's own sampling interval)
    score: float = 0.5  # score given to a filled point
    rows: int = 9  # zone grid, as the density layer's
    cols: int = 16

    def __post_init__(self) -> None:
        if not 0 < self.ratio <= 1 or self.min_people < 0 or self.check_every < 1:
            raise ValueError("ratio must be in (0, 1], min_people >= 0, check_every >= 1")


def zone_of(xy: np.ndarray, size: tuple[int, int], rows: int, cols: int) -> np.ndarray:
    """(N,) zone index (row major) of each (x, y) point in a frame of ``size`` = (w, h)."""
    w, h = size
    r = np.clip((xy[:, 1] * rows // h).astype(int), 0, rows - 1)
    c = np.clip((xy[:, 0] * cols // w).astype(int), 0, cols - 1)
    return r * cols + c


def map_peaks(density: np.ndarray, size: tuple[int, int], wanted: np.ndarray) -> np.ndarray:
    """(N, 2) peak positions in source pixels, ``wanted[z]`` of them in each zone ``z``.

    ``density`` covers the whole frame of ``size`` = (w, h) at any resolution; ``wanted`` is a
    (rows, cols) array of whole numbers. In each zone the local maxima (3 x 3) come first, by
    value; if a zone wants more points than it has maxima, its other cells follow by value. A
    point sits at its cell centre, moved by the centre of mass of the 3 x 3 window around it.
    """
    rows, cols = wanted.shape
    if not wanted.any():
        return np.zeros((0, 2))
    d = np.asarray(density, np.float32)
    h, w = d.shape
    sx, sy = size[0] / w, size[1] / h
    rr, cc = np.mgrid[0:h, 0:w]
    centres = np.stack([(cc.ravel() + 0.5) * sx, (rr.ravel() + 0.5) * sy], axis=1)
    zone = zone_of(centres, size, rows, cols)
    is_max = (d >= cv2.dilate(d, np.ones((3, 3), np.uint8))).ravel() & (d.ravel() > 0)
    vals = d.ravel()
    pad = np.pad(d, 1)
    kernel = np.array([-1.0, 0.0, 1.0])
    out = []
    for z in np.flatnonzero(wanted.ravel() > 0):
        n = int(wanted.ravel()[z])
        cells = np.flatnonzero(zone == z)
        if not len(cells):
            continue
        # maxima first (key 0), then the rest (key 1), each by falling value
        order = np.lexsort((-vals[cells], ~is_max[cells]))
        for i in cells[order][:n]:
            r, c = divmod(int(i), w)
            win = pad[r:r + 3, c:c + 3]
            s = float(win.sum())
            dy = float(win.sum(1) @ kernel) / s if s > 0 else 0.0
            dx = float(win.sum(0) @ kernel) / s if s > 0 else 0.0
            out.append(((c + 0.5 + dx) * sx, (r + 0.5 + dy) * sy))
    return np.asarray(out, float).reshape(-1, 2)


class DensityFill:
    """Replace B's points in the zones where it clearly misses people (see the module text).

    ``base`` is A's DroneCrowd model and ``wide`` its QNRF model (or None), run on the frame
    resized by ``wide_scale``, exactly as the density layer does.
    """

    def __init__(self, base, wide=None, wide_scale: float = 0.5,
                 cfg: FillConfig | None = None) -> None:
        self.base, self.wide, self.wide_scale = base, wide, wide_scale
        self.cfg = cfg or FillConfig()
        self._flag: np.ndarray | None = None  # (rows, cols) zones being filled
        self.filled: dict[str, int] = {}  # frame id -> number of filled points

    def _a_maps(self, frame: np.ndarray):
        """[(density map, people per zone)] of A's models on ``frame``."""
        from sentinel_ml.density.layer import resize_for, zone_grid

        cfg = self.cfg
        dm = self.base.predict(frame)
        maps = [(dm.density, zone_grid(dm, cfg.rows, cfg.cols)[0])]
        if self.wide is not None:
            dw = self.wide.predict(resize_for(frame, self.wide_scale))
            maps.append((dw.density, zone_grid(dw, cfg.rows, cfg.cols)[0]))
        return maps

    def __call__(self, frame_id: int, frame: np.ndarray, points: np.ndarray) -> np.ndarray:
        """B's (N, 3) points for ``frame`` (BGR), with the failing zones filled from A."""
        cfg = self.cfg
        h, w = frame.shape[:2]
        check = frame_id % cfg.check_every == 0 or self._flag is None
        if not check and not self._flag.any():
            return points
        maps = self._a_maps(frame)
        people = np.max([z for _, z in maps], axis=0)
        zones = (zone_of(points[:, :2], (w, h), cfg.rows, cfg.cols) if len(points)
                 else np.zeros(0, int))
        if check:
            b = np.bincount(zones, minlength=cfg.rows * cfg.cols).reshape(cfg.rows, cfg.cols)
            self._flag = (people >= cfg.min_people) & (b < cfg.ratio * people)
        if not self._flag.any():
            return points
        keep = points[~self._flag.ravel()[zones]] if len(points) else points
        source = np.argmax([z for _, z in maps], axis=0)  # which model gave each zone its count
        wanted = np.where(self._flag, np.rint(people), 0).astype(int)
        added = [map_peaks(d, (w, h), np.where(source == k, wanted, 0))
                 for k, (d, _) in enumerate(maps)]
        xy = np.concatenate(added) if added else np.zeros((0, 2))
        xy = np.clip(xy, 0, [w - 0.1, h - 0.1])
        filled = np.column_stack([xy, np.full(len(xy), cfg.score)])
        self.filled[str(frame_id)] = len(filled)
        return np.concatenate([keep.reshape(-1, 3), filled]) if len(filled) else keep
