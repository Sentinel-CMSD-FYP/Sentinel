"""Feature functions, one per row of decision 0022 section 5.

Every function returns ``(values, valid)``, two 2-D arrays (``valid`` boolean). Row 0 is the top
of the frame. Distances are metres on the ground and times seconds (``units.py`` converts from
pixels). A cell is invalid when its input is missing; nothing is ever filled in, and values in
invalid cells are 0 and must not be used. Windowed arrays are (ticks, rows, cols), oldest
first, as ``WindowBuffer.stack`` returns them.

The flow features that compare neighbours (``convergence``, ``counter_flow``) are meant to run
on D's own grid with that grid's cell size, and then be resampled onto the zones.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .config import StopGoConfig
from .units import Ground

Grid = tuple[np.ndarray, np.ndarray]
EPS = 1e-9


def _result(values: np.ndarray, valid: np.ndarray) -> Grid:
    return np.where(valid, values, 0.0), valid


def _inputs(valid: np.ndarray, *arrays: np.ndarray) -> list[np.ndarray]:
    """The arrays as float with invalid cells set to 0; a valid cell must be finite."""
    valid = np.asarray(valid, bool)
    out = []
    for a in arrays:
        a = np.asarray(a, float)
        if a.shape != valid.shape:
            raise ValueError(f"array {a.shape} does not match valid {valid.shape}")
        if not np.isfinite(a[valid]).all():
            raise ValueError("a valid cell holds a non-finite value")
        out.append(np.where(valid, a, 0.0))
    return out


def overlap_weights(src: tuple[int, int], dst: tuple[int, int]) -> np.ndarray:
    """(dst_rows, dst_cols, src_rows, src_cols): share of each zone's area in each source cell.

    Both grids cover the whole frame; the shares of one zone sum to 1.
    """
    def axis(n_src: int, n_dst: int) -> np.ndarray:
        s, d = np.arange(n_src + 1) / n_src, np.arange(n_dst + 1) / n_dst
        lo = np.maximum(d[:-1, None], s[None, :-1])
        hi = np.minimum(d[1:, None], s[None, 1:])
        return np.clip(hi - lo, 0, None) * n_dst

    return np.einsum("ik,jl->ijkl", axis(src[0], dst[0]), axis(src[1], dst[1]))


def resample_to_zones(values: np.ndarray, valid: np.ndarray, rows: int, cols: int,
                      min_cover: float = 0.5) -> Grid:
    """Area-weighted resampling of a source grid (for example D's 6 x 10) onto rows x cols.

    A zone is valid when valid source cells cover at least ``min_cover`` of its area; its value
    is the mean over those valid cells, weighted by area.
    """
    valid = np.asarray(valid, bool)
    (v,) = _inputs(valid, values)
    w = overlap_weights(valid.shape, (rows, cols)) * valid
    cover = w.sum(axis=(2, 3))
    ok = (cover >= min_cover - EPS) & (cover > EPS)
    return _result((w * v).sum(axis=(2, 3)) / np.where(ok, cover, 1.0), ok)


def density(people: np.ndarray, people_valid: np.ndarray,
            zone_area_m2: float | np.ndarray, pool_below_m2: float = 0.0) -> Grid:
    """People per square metre from a count per zone.

    ``zone_area_m2`` is one area for every zone or a (rows, cols) array (a measured scale,
    perspective); a zone whose area is NaN or not positive is invalid. A zone smaller than
    ``pool_below_m2`` takes the density of the valid zones around it as well (3 x 3, counts over
    areas): a few square metres hold too few heads for a stable density, and a count split at a
    zone edge would otherwise double the value.
    """
    valid = np.asarray(people_valid, bool)
    area = np.broadcast_to(np.asarray(zone_area_m2, float), valid.shape)
    if np.ndim(zone_area_m2) == 0 and not zone_area_m2 > 0:
        raise ValueError("zone_area_m2 must be positive")
    valid = valid & np.isfinite(area) & (area > 0)
    (p,) = _inputs(valid, people)
    a = np.where(valid, area, 0.0)
    if pool_below_m2 > 0 and (a[valid] < pool_below_m2).any():
        pad_p, pad_a = np.pad(p, 1), np.pad(a, 1)
        rows, cols = p.shape
        sum_p = sum(pad_p[i:i + rows, j:j + cols] for i in range(3) for j in range(3))
        sum_a = sum(pad_a[i:i + rows, j:j + cols] for i in range(3) for j in range(3))
        out = np.where(a < pool_below_m2, sum_p / np.maximum(sum_a, EPS), p / np.maximum(a, EPS))
    else:
        out = p / np.maximum(a, EPS)
    return _result(out, valid)


def density_trend(window: np.ndarray, window_valid: np.ndarray, tick_s: float) -> Grid:
    """Least-squares slope of density over the window, people/m2 per second.

    Valid only with at least 2 ticks, all of them valid in that zone.
    """
    if not tick_s > 0:
        raise ValueError("tick_s must be positive")
    window_valid = np.asarray(window_valid, bool)
    (w,) = _inputs(window_valid, window)
    n = w.shape[0]
    if n < 2:
        return np.zeros(w.shape[1:]), np.zeros(w.shape[1:], bool)
    t = np.arange(n) * tick_s
    t = t - t.mean()
    slope = np.tensordot(t, w, axes=(0, 0)) / (t ** 2).sum()
    return _result(slope, window_valid.all(axis=0))


def _derivative(v: np.ndarray, valid: np.ndarray, spacing: float, axis: int) -> Grid:
    """d(v)/d(axis): central difference, or one-sided where only one neighbour is valid."""
    if not spacing > 0:
        raise ValueError("cell size must be positive")
    v, valid = np.moveaxis(v, axis, 0), np.moveaxis(valid, axis, 0)
    d, ok = np.zeros(v.shape), np.zeros(v.shape, bool)
    n = v.shape[0]
    for i in range(n):
        before = valid[i - 1] if i > 0 else np.zeros(v.shape[1:], bool)
        after = valid[i + 1] if i < n - 1 else np.zeros(v.shape[1:], bool)
        prev = v[i - 1] if i > 0 else v[i]
        nxt = v[i + 1] if i < n - 1 else v[i]
        central = before & after
        d[i] = np.select([central, after, before],
                         [(nxt - prev) / (2 * spacing), (nxt - v[i]) / spacing,
                          (v[i] - prev) / spacing], 0.0)
        ok[i] = valid[i] & (before | after)
    return np.moveaxis(d, 0, axis), np.moveaxis(ok, 0, axis)


def density_gradient(values: np.ndarray, valid: np.ndarray, zone_w_m: float,
                     zone_h_m: float) -> Grid:
    """Size of the density difference to the neighbouring zones, people/m2 per metre."""
    valid = np.asarray(valid, bool)
    (v,) = _inputs(valid, values)
    gx, okx = _derivative(v, valid, zone_w_m, 1)
    gy, oky = _derivative(v, valid, zone_h_m, 0)
    return _result(np.hypot(gx, gy), okx & oky)


def speed_mean(speed: np.ndarray, valid: np.ndarray, rows: int, cols: int,
               min_cover: float = 0.5) -> Grid:
    """Mean speed per zone, m/s, from D's mean speed per cell.

    D's ``speed`` is used, not the length of the mean (u, v), which cancels for opposing flows.
    """
    return resample_to_zones(speed, valid, rows, cols, min_cover)


def speed_var(speed: np.ndarray, var: np.ndarray, valid: np.ndarray, rows: int, cols: int,
              min_cover: float = 0.5) -> Grid:
    """Variance of speed per zone, (m/s)^2: variance inside D's cells plus between them.

    Law of total variance over the covering cells, weighted by area. A zone smaller than a cell
    takes that cell as uniform, so it gets the cell's variance.
    """
    valid = np.asarray(valid, bool)
    mean, ok = resample_to_zones(speed, valid, rows, cols, min_cover)
    s, var_in = _inputs(valid, speed, var)
    # E[var + speed^2] - mean^2, which equals mean within variance plus variance of the means
    second, _ = resample_to_zones(var_in + s ** 2, valid, rows, cols, min_cover)
    return _result(np.clip(second - mean ** 2, 0, None), ok)


def convergence(u: np.ndarray, v: np.ndarray, valid: np.ndarray, cell_w_m: float,
                cell_h_m: float) -> Grid:
    """Negative divergence of the flow field, 1/s. Positive means movement inward.

    ``u`` (right) and ``v`` (down) are in m/s on a grid of ``cell_w_m`` x ``cell_h_m`` cells.
    """
    valid = np.asarray(valid, bool)
    u, v = _inputs(valid, u, v)
    du, okx = _derivative(u, valid, cell_w_m, 1)
    dv, oky = _derivative(v, valid, cell_h_m, 0)
    return _result(-(du + dv), okx & oky)


def counter_flow(u: np.ndarray, v: np.ndarray, valid: np.ndarray,
                 min_speed: float = 0.1) -> Grid:
    """Disagreement of flow directions in a cell's 3 x 3 neighbourhood, 0 to 1.

    ``1 - |sum of (u, v)| / sum of |(u, v)|`` over the valid cells moving at least ``min_speed``
    m/s: 0 when all move one way, 1 when they cancel exactly. Valid where the cell itself and at
    least one neighbour are valid; with fewer than 2 moving cells the value is 0 (nothing to
    disagree with).
    """
    valid = np.asarray(valid, bool)
    u, v = _inputs(valid, u, v)
    mag = np.hypot(u, v)
    moving = valid & (mag >= min_speed)
    out, ok = np.zeros(u.shape), np.zeros(u.shape, bool)
    for r in range(u.shape[0]):
        for c in range(u.shape[1]):
            box = (slice(max(r - 1, 0), r + 2), slice(max(c - 1, 0), c + 2))
            ok[r, c] = valid[r, c] and valid[box].sum() >= 2
            m = moving[box]
            if ok[r, c] and m.sum() >= 2:
                total = np.hypot(u[box][m].sum(), v[box][m].sum())
                out[r, c] = np.clip(1.0 - total / mag[box][m].sum(), 0.0, 1.0)
    return _result(out, ok)


def _positions(rows: list[list[float]]) -> dict[int, tuple[float, float]]:
    return {int(r[0]): (float(r[1]), float(r[2])) for r in rows}


def stop_go(tracks: Mapping[int, list[list[float]]],
            camera: Mapping[int, tuple[float, float] | None], t: int, ground: Ground,
            rows: int, cols: int, fps: float, people: np.ndarray, people_valid: np.ndarray,
            cfg: StopGoConfig) -> Grid:
    """Share of a zone's tracks that alternate between stopped and moving, 0 to 1.

    ``tracks`` is ``{frame_id: [[track_id, x, y, score], ...]}`` in original frame pixels. Only
    frames up to ``t`` are read. ``camera[f]`` is the camera's own image shift (dx, dy) in pixels
    over the step that ends at frame ``f``; where it is missing or None the step has no speed
    (camera movement is never assumed to be zero). Zoom and rotation are not removed.

    The window is ``cfg.steps`` steps of ``cfg.step_s`` seconds ending at ``t``. A track's speed
    over one step is its displacement minus the camera shift, in m/s on the ground. It is
    "stopped" below ``cfg.stop_speed``, "moving" above ``cfg.move_speed`` and keeps its state in
    between. A step without a speed forgets the state, so no change is counted across a gap. A
    track *alternates* with at least ``cfg.min_changes`` state changes; it is *eligible* with at
    least ``cfg.min_steps`` speeds and a position in frame ``t``'s newest step.

    A zone (of the track's newest position) is valid with at least ``cfg.min_tracks`` eligible
    tracks that are at least ``cfg.min_share`` of ``people``, B's point count in the zone.
    """
    if not fps > 0:
        raise ValueError("fps must be positive")
    step = max(1, round(cfg.step_s * fps))
    ends = [t - i * step for i in range(cfg.steps, -1, -1)]  # oldest first
    seen = [_positions(tracks.get(f, [])) if f >= 0 else {} for f in ends]
    state: dict[int, bool] = {}  # True = moving
    changes: dict[int, int] = {}
    speeds: dict[int, int] = {}
    table = ground.gsd_table()  # metres per pixel at each pixel row
    for i in range(1, len(ends)):
        shift = camera.get(ends[i])
        known: set[int] = set()
        if shift is not None:
            for tid, (x, y) in seen[i].items():
                if tid not in seen[i - 1]:
                    continue
                px, py = seen[i - 1][tid]
                dist = np.hypot(x - px - shift[0], y - py - shift[1])
                gsd = table[min(max(int((y + py) / 2), 0), len(table) - 1)]
                if not np.isfinite(gsd):  # near the horizon: no known scale
                    continue
                v = dist * gsd / (step / fps)
                known.add(tid)
                speeds[tid] = speeds.get(tid, 0) + 1
                if v < cfg.stop_speed or v > cfg.move_speed:
                    moving = bool(v > cfg.move_speed)
                    if tid in state and state[tid] != moving:
                        changes[tid] = changes.get(tid, 0) + 1
                    state[tid] = moving
        for tid in [k for k in state if k not in known]:
            del state[tid]

    eligible, alternating = np.zeros((rows, cols)), np.zeros((rows, cols))
    w, h = ground.frame_size
    for tid, (x, y) in seen[-1].items():
        if speeds.get(tid, 0) < cfg.min_steps:
            continue
        r = min(max(int(y * rows // h), 0), rows - 1)
        c = min(max(int(x * cols // w), 0), cols - 1)
        eligible[r, c] += 1
        alternating[r, c] += changes.get(tid, 0) >= cfg.min_changes
    (p,) = _inputs(people_valid, people)
    valid = (np.asarray(people_valid, bool) & (eligible >= cfg.min_tracks)
             & (eligible >= cfg.min_share * p))
    return _result(alternating / np.maximum(eligible, 1), valid)
