"""Ground scale of footage without camera facts, measured from objects of known size.

Footage imported by a user, like the four real clips (decision 0035), comes without altitude or
field of view, and much of it is filmed at an angle. The assumed nadir camera (60 m, 84 degrees)
then gives every zone far too much ground. Here the scale is measured instead: each detected
person (box width about ``PERSON_M``) or car (longer box side about ``CAR_M``) tells how many
pixels a metre spans at its image row. For a pinhole camera over flat ground that horizontal scale
is linear in the row, ``s(y) = a + b y`` pixels per metre, zero at the horizon row ``-a / b``.
Ground depth is foreshortened by ``sin`` of the angle below the horizon, which needs a focal length
in pixels: it comes from the field of view (assumed 84 degrees when unknown, as elsewhere).

The fit is robust (medians in row bands, then a weighted line) and is refused when it rests on too
few objects or on too narrow a band of rows; the caller then keeps the assumed camera.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PERSON_M = 0.5  # width of a person's box, shoulders and arms, seen from above or at an angle
CAR_M = 4.6  # length of a car (the longer side of its box seen from above)
KNOWN_SIZE_M = {"person": PERSON_M, "car": CAR_M}
# quantile of the measured pixels per metre taken as the typical one; below the median because a
# detector finds the large (near, raised, isolated) objects more readily than the small ones
SIZE_QUANTILE = 0.5


@dataclass(frozen=True)
class ScaleFit:
    """Horizontal pixels per metre ``a + b y`` at image row ``y``, for one stretch of footage."""

    a: float
    b: float
    focal_px: float  # from the field of view; sets the depth foreshortening
    n: int  # objects the fit rests on
    min_scale: float  # lowest pixels per metre accepted (a quarter of the smallest one measured)
    y_lo: float = -np.inf  # rows the scale may be used in: those measured, plus a margin
    y_hi: float = np.inf

    def px_per_m(self, y: np.ndarray | float) -> np.ndarray:
        """Horizontal pixels per metre at row ``y``; NaN near the horizon or too far from the
        rows where objects were measured (no long extrapolation)."""
        y = np.asarray(y, float)
        s = self.a + self.b * y
        return np.where((s >= self.min_scale) & (y >= self.y_lo) & (y <= self.y_hi), s, np.nan)

    def depth_factor(self, y: np.ndarray | float) -> np.ndarray:
        """Vertical over horizontal pixels per metre at row ``y`` (1 looking straight down)."""
        y = np.asarray(y, float)
        if self.b <= 0:  # no measurable perspective: a camera looking straight down
            return np.ones_like(y)
        below = y + self.a / self.b  # rows below the horizon
        return np.where(below > 0, below / np.hypot(below, self.focal_px), np.nan)

    def zone_area_m2(self, frame_size: tuple[int, int], rows: int, cols: int) -> np.ndarray:
        """(rows, cols) ground area of each zone in m2.

        A zone whose pixel rows are mostly beyond the accepted scale (near or above the horizon)
        gets NaN: no density is scored there. Otherwise the valid rows are summed and scaled up
        to the whole zone height.
        """
        w, h = frame_size
        ys = np.arange(h) + 0.5
        s = self.px_per_m(ys)
        per_row = (w / cols) / s * (1.0 / (s * self.depth_factor(ys)))  # m2 of one pixel row
        edges = np.linspace(0, h, rows + 1).astype(int)
        area = []
        for i in range(rows):
            part = per_row[edges[i]:edges[i + 1]]
            ok = np.isfinite(part)
            area.append(part[ok].sum() * len(part) / ok.sum() if ok.mean() >= 0.5 else np.nan)
        area = np.asarray(area)
        return np.repeat(area[:, None], cols, axis=1)

    def to_dict(self) -> dict:
        out = {"a": round(self.a, 5), "b": round(self.b, 7), "focal_px": round(self.focal_px, 2),
               "n": self.n, "min_scale": round(self.min_scale, 4)}
        for name in ("y_lo", "y_hi"):  # unbounded rows are left out: JSON has no infinity
            if np.isfinite(getattr(self, name)):
                out[name] = round(float(getattr(self, name)), 1)
        return out

    @classmethod
    def from_dict(cls, d: dict) -> ScaleFit:
        return cls(float(d["a"]), float(d["b"]), float(d["focal_px"]), int(d["n"]),
                   float(d["min_scale"]), float(d.get("y_lo", -np.inf)),
                   float(d.get("y_hi", np.inf)))


def focal_from_hfov(width_px: int, hfov_deg: float) -> float:
    return (width_px / 2) / math.tan(math.radians(hfov_deg) / 2)


def fit_scale(rows_y: np.ndarray, px_per_m: np.ndarray, frame_size: tuple[int, int],
              hfov_deg: float = 84.0, min_objects: int = 15, bands: int = 8,
              min_span: float = 0.15, reach: float = 0.25) -> ScaleFit | None:
    """Fit ``a + b y`` to objects' (row, pixels per metre); None when the evidence is too thin.

    ``min_span`` is the share of the frame height the objects must spread over for the slope to
    be used; with less, the scale is taken as constant (median), with no perspective. The scale
    is used only from ``reach`` of the frame height above the measured rows (5 % quantile) to the
    same distance below them (95 %).
    """
    y = np.asarray(rows_y, float)
    s = np.asarray(px_per_m, float)
    keep = np.isfinite(y) & np.isfinite(s) & (s > 0)
    y, s = y[keep], s[keep]
    if len(s) < min_objects:
        return None
    w, h = frame_size
    focal = focal_from_hfov(w, hfov_deg)
    floor = 0.25 * float(np.min(s))  # extrapolate towards the horizon, but not up to it
    lo, hi = float(np.quantile(y, 0.05)) - reach * h, float(np.quantile(y, 0.95)) + reach * h
    if np.quantile(y, 0.9) - np.quantile(y, 0.1) < min_span * h:
        return ScaleFit(float(np.quantile(s, SIZE_QUANTILE)), 0.0, focal, len(s), floor, lo, hi)
    bands = max(3, min(bands, len(s) // 3))  # at least 3 objects a band where possible
    edges = np.quantile(y, np.linspace(0, 1, bands + 1))
    my, ms, cn = [], [], []
    for i in range(bands):
        k = (y >= edges[i]) & (y <= edges[i + 1])
        if k.sum() >= 3:
            my.append(np.median(y[k]))
            ms.append(np.quantile(s[k], SIZE_QUANTILE))
            cn.append(k.sum())
    if len(my) < 3:
        return ScaleFit(float(np.quantile(s, SIZE_QUANTILE)), 0.0, focal, len(s), floor, lo, hi)
    b, a = np.polyfit(my, ms, 1, w=np.sqrt(cn))
    if b < 0:  # scale growing towards the top is not a camera over flat ground: no perspective
        return ScaleFit(float(np.quantile(s, SIZE_QUANTILE)), 0.0, focal, len(s), floor, lo, hi)
    return ScaleFit(float(a), float(b), focal, len(s), floor, lo, hi)


def objects_to_scale(boxes_xyxy: np.ndarray, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(rows, pixels per metre) of the detections whose kind has a known size."""
    ys, ss = [], []
    for (x0, y0, x1, y1), name in zip(boxes_xyxy, names, strict=True):
        size = KNOWN_SIZE_M.get(name)
        if size is None:
            continue
        px = (x1 - x0) if name == "person" else max(x1 - x0, y1 - y0)
        ys.append((y0 + y1) / 2)
        ss.append(px / size)
    return np.asarray(ys, float), np.asarray(ss, float)


def fit_objects(dets: list[tuple[float, float, float, float, str]], frame_size: tuple[int, int],
                hfov_deg: float = 84.0, min_objects: int = 15, min_kind: int = 10,
                bound: float = 0.5, prior_horizon: float | None = None) -> ScaleFit | None:
    """Scale from detections of known size: size from people, perspective from every kind.

    The absolute scale comes from people, or from cars when too few people were found: a car
    seen at an angle shows its width, not its length, as the longer box side, so cars are
    trusted for size only in high, near nadir views with few people (real01). The horizon row
    (where the scale reaches zero) does not depend on the size assumed, so people and vehicles
    (cars, with trucks and buses when cars are few), each with at least ``min_kind`` objects,
    propose one, and the lowest horizon (the strongest perspective) is kept: missed detections
    only flatten a fit, since small and far objects are the ones a detector misses. The scale
    is then used down to ``bound`` times the scale at the highest measured objects (5 % row
    quantile), so it is not extrapolated close to the horizon.
    ``prior_horizon`` (from the whole clip) is used when these objects give none of their own.
    """
    by_kind = {k: [d for d in dets if d[4] == k] for k in KNOWN_SIZE_M}
    size_kind = next((k for k in ("person", "car") if len(by_kind[k]) >= min_objects), None)
    if size_kind is None:
        return None
    w, h = frame_size
    focal = focal_from_hfov(w, hfov_deg)

    def measured(kind: str) -> tuple[np.ndarray, np.ndarray]:
        sel = by_kind[kind]
        return objects_to_scale(np.array([d[:4] for d in sel], float), [d[4] for d in sel])

    y, s = measured(size_kind)
    base = fit_scale(y, s, frame_size, hfov_deg, min_objects)
    # for the horizon only, trucks and buses may count as cars: the horizon does not depend on
    # size; they are pooled only when there are too few cars, since they vary more in size
    vehicles = by_kind["car"]
    if len(vehicles) < min_kind:  # too few cars: trucks and buses join them
        vehicles = [(*d[:4], "car") for d in dets if d[4] in ("car", "truck", "bus")]
    groups = {"person": by_kind["person"], "vehicle": vehicles}
    horizons = []
    for sel in groups.values():
        if len(sel) < min_kind:
            continue
        ky, ks = objects_to_scale(np.array([d[:4] for d in sel], float), [d[4] for d in sel])
        f = fit_scale(ky, ks, frame_size, hfov_deg, min_kind)
        if f is not None and f.b > 0 and -f.a / f.b < np.quantile(ky, 0.1):
            horizons.append(-f.a / f.b)
    if not horizons and prior_horizon is not None and prior_horizon < np.min(y):
        horizons.append(prior_horizon)
    if base is None or not horizons:
        return base
    y_h = max(horizons)
    below = y - y_h
    if (below <= 0).any():
        return base
    c = float(np.quantile(s / below, SIZE_QUANTILE))
    rows_used = np.concatenate([[(d[1] + d[3]) / 2 for d in v] for v in groups.values()
                                if len(v) >= min_kind])
    top = float(np.quantile(rows_used, 0.05))
    return ScaleFit(-c * y_h, c, focal, len(dets), bound * c * (top - y_h))


def mid_scale(fit: ScaleFit, height: int) -> float:
    """Pixels per metre at the frame's middle row, or at the nearest row where it holds."""
    y = min(max(height / 2, fit.y_lo), fit.y_hi)
    return float(fit.a + fit.b * y)


def scale_fits(detections: dict[int, list], frame_size: tuple[int, int], fps: float,
               window_s: float = 10.0, change: float = 0.15, hfov_deg: float = 84.0,
               min_objects: int = 15) -> list[dict]:
    """The ``scale_fits`` of a clip.json camera block from detections per sampled frame.

    ``detections`` is ``{frame_id: [(x0, y0, x1, y1, kind), ...]}``. One fit over the whole clip;
    then each ``window_s`` stretch with enough objects of its own gets its own fit when its scale
    at the middle row differs from the whole clip's by more than ``change`` (a drone that climbs
    or descends). Empty when the clip shows too few objects of known size.
    """
    every = [d for v in detections.values() for d in v]
    whole = fit_objects(every, frame_size, hfov_deg, min_objects)
    if whole is None:
        return []
    span = max(1, round(window_s * fps))
    ref = mid_scale(whole, frame_size[1])
    out: list[dict] = []
    current = None
    for start in range(0, max(detections) + 1, span):
        part = [d for f, v in detections.items() if start <= f < start + span for d in v]
        f = fit_objects(part, frame_size, hfov_deg, min_objects,
                        prior_horizon=-whole.a / whole.b if whole.b > 0 else None)
        chosen = whole
        if (f is not None and (f.b > 0 or whole.b == 0)  # never trade perspective for none
                and abs(mid_scale(f, frame_size[1]) / ref - 1) > change):
            chosen = f
        if chosen is not current:
            out.append({"start": start, **chosen.to_dict()})
            current = chosen
    return out
