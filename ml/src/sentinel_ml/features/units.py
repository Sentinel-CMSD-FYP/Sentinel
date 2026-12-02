"""From a clip's pixels to metres and seconds (decision 0022, section 3).

Straight-down camera over flat ground (``sentinel_ml.geometry``). Camera values that are not
stated by the clip are assumed, and every result says so.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from sentinel_ml.geometry import NadirCamera
from sentinel_ml.geometry.scale_estimate import ScaleFit

POOL_BELOW_M2 = 9.0  # with a measured scale, zones smaller than this are pooled 3 x 3 for density


@dataclass(frozen=True)
class Ground:
    """Metres per pixel of one clip, and whether the camera values were ``assumed``.

    With ``fits`` (decision 0035 section 11) the scale was measured from objects of known size,
    per stretch of footage: ``(first frame, ScaleFit)`` in order. ``for_frame`` picks the one in
    force, and then zone areas and metres per pixel follow the perspective of the view.
    """

    gsd_m: float
    frame_size: tuple[int, int]  # (width, height) in pixels
    assumed: bool
    fits: tuple[tuple[int, ScaleFit], ...] = ()
    fit: ScaleFit | None = None

    def for_frame(self, frame_id: int) -> Ground:
        """This ground with the scale fit in force at ``frame_id`` (itself without fits)."""
        if not self.fits:
            return self
        chosen = self.fits[0][1]
        for start, f in self.fits:
            if start <= frame_id:
                chosen = f
        return replace(self, fit=chosen)

    def cell_size_m(self, rows: int, cols: int) -> tuple[float, float]:
        """(width, height) in metres of one cell of a rows x cols grid over the frame.

        With a measured scale it is the size at the middle row, for features that need one
        spacing (gradients); densities use ``zone_area_m2``.
        """
        w, h = self.frame_size
        if self.fit is None:
            return w / cols * self.gsd_m, h / rows * self.gsd_m
        mid = self._mid_row()
        s = float(self.fit.px_per_m(mid))
        return w / cols / s, h / rows / (s * float(self.fit.depth_factor(mid)))

    def _mid_row(self) -> float:
        """The middle of the rows where the measured scale holds (the frame's middle row when
        that is inside them)."""
        h = self.frame_size[1]
        lo, hi = max(0.0, self.fit.y_lo), min(float(h), self.fit.y_hi)
        return min(max(h / 2, lo), hi) if lo < hi else h / 2

    def zone_area_m2(self, rows: int, cols: int) -> np.ndarray:
        """(rows, cols) ground area of each zone in m2; NaN where it is not known."""
        if self.fit is None:
            w, h = self.cell_size_m(rows, cols)
            return np.full((rows, cols), w * h)
        return self.fit.zone_area_m2(self.frame_size, rows, cols)

    def gsd_at(self, y: float) -> float:
        """Metres per pixel (across the image) at image row ``y``; NaN where not known."""
        if self.fit is None:
            return self.gsd_m
        return float(1.0 / self.fit.px_per_m(y))

    def gsd_table(self) -> np.ndarray:
        """(height,) metres per pixel at each pixel row (NaN where not known), for fast lookups."""
        h = self.frame_size[1]
        if self.fit is None:
            return np.full(h, self.gsd_m)
        return _gsd_table(self.fit, h)

    def gsd_rows(self, rows: int) -> np.ndarray:
        """(rows,) metres per pixel at the middle of each band of a rows-high grid."""
        h = self.frame_size[1]
        return np.array([self.gsd_at((i + 0.5) * h / rows) for i in range(rows)])


@lru_cache(maxsize=16)
def _gsd_table(fit: ScaleFit, height: int) -> np.ndarray:
    table = 1.0 / fit.px_per_m(np.arange(height) + 0.5)
    table.flags.writeable = False
    return table


def ground_for(frame_size: tuple[int, int], camera: Mapping | None, assumed_altitude_m: float,
               assumed_hfov_deg: float) -> Ground:
    """``camera`` is the ``camera`` block of clip.json (``altitude_m``, ``hfov_deg``).

    If either value is missing from the block, the assumed value is used and the result is
    marked ``assumed``; a block whose ``altitude_source`` is "assumed" is marked so as well.
    """
    camera = camera or {}
    altitude, hfov = camera.get("altitude_m"), camera.get("hfov_deg")
    assumed = altitude is None or hfov is None or camera.get("altitude_source") == "assumed"
    cam = NadirCamera(assumed_altitude_m if altitude is None else altitude,
                      assumed_hfov_deg if hfov is None else hfov, frame_size[0])
    size = (int(frame_size[0]), int(frame_size[1]))
    if uses_measured_scale(camera):  # measured from objects: better than an assumed altitude
        fits = sorted(((int(f["start"]), ScaleFit.from_dict(f)) for f in camera["scale_fits"]),
                      key=lambda x: x[0])
        return Ground(cam.gsd, size, False, tuple(fits))
    return Ground(cam.gsd, size, assumed)


def uses_measured_scale(camera: Mapping | None) -> bool:
    """True when a clip.json camera block's measured ``scale_fits`` take the place of its
    altitude: they exist, and the altitude is missing or only assumed."""
    camera = camera or {}
    return bool(camera.get("scale_fits")) and (
        camera.get("altitude_m") is None or camera.get("altitude_source") == "assumed")


def flow_in_si(sample: Mapping, units: str, ground: Ground, fps: float
               ) -> dict[str, np.ndarray]:
    """One sample of D's layer as arrays in m/s (``speed_var`` in (m/s)^2), plus ``valid``.

    ``units`` is the layer's: "px_per_frame" is converted, "m_per_s" is taken as it is (D already
    used the clip's camera). A sample without ``speed_var`` (an older layer) raises ``KeyError``.
    """
    if units not in ("px_per_frame", "m_per_s"):
        raise ValueError(f"unknown flow units {units!r}")
    if units == "px_per_frame" and not fps > 0:
        raise ValueError("fps must be positive")
    if units == "px_per_frame" and ground.fit is not None:  # scale changes down the frame
        rows = np.asarray(sample["speed"]).shape[0]
        k = (ground.gsd_rows(rows) * fps)[:, None]
    else:
        k = ground.gsd_m * fps if units == "px_per_frame" else 1.0
    out = {n: np.asarray(sample[n], float) * k for n in ("u", "v", "speed")}
    out["speed_var"] = np.asarray(sample["speed_var"], float) * k ** 2
    out["valid"] = np.asarray(sample["valid"], bool) & np.isfinite(out["speed"])
    return out
