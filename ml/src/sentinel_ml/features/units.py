"""From a clip's pixels to metres and seconds (decision 0022, section 3).

Straight-down camera over flat ground (``sentinel_ml.geometry``). Camera values that are not
stated by the clip are assumed, and every result says so.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from sentinel_ml.geometry import NadirCamera


@dataclass(frozen=True)
class Ground:
    """Metres per pixel of one clip, and whether the camera values were ``assumed``."""

    gsd_m: float
    frame_size: tuple[int, int]  # (width, height) in pixels
    assumed: bool

    def cell_size_m(self, rows: int, cols: int) -> tuple[float, float]:
        """(width, height) in metres of one cell of a rows x cols grid over the frame."""
        w, h = self.frame_size
        return w / cols * self.gsd_m, h / rows * self.gsd_m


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
    return Ground(cam.gsd, (int(frame_size[0]), int(frame_size[1])), assumed)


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
    k = ground.gsd_m * fps if units == "px_per_frame" else 1.0
    out = {n: np.asarray(sample[n], float) * k for n in ("u", "v", "speed")}
    out["speed_var"] = np.asarray(sample["speed_var"], float) * k ** 2
    out["valid"] = np.asarray(sample["valid"], bool)
    return out
