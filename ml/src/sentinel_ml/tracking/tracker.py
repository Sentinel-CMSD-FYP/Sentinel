"""Point-based SORT tracker (E-1 baseline, no camera-motion compensation yet).

Follows the no-DDCF baseline of the UP-COUNT tracker (Ptak and Kraft, repo
up-count/uav-dot-track, Apache-2.0, read at commit 505a728), re-implemented on points:
  * a detection is a point (x, y); matching uses a fixed gate of ``size_px`` pixels;
  * similarity = 1 - min(distance, gate) / gate, solved one-to-one with the Hungarian
    algorithm, and a match is kept only if it lies inside the gate;
  * a new track needs ``min_hits`` consecutive hits to be confirmed, a track dies after
    more than ``max_age`` consecutive misses or when its prediction leaves the frame;
  * only confirmed tracks matched in the current frame are reported.
Differences from the authors' code: a plain numpy Kalman filter over (x, y, vx, vy), and the
reported position is the matched detection, not the filter's prediction.

Units: pixels and processed frames. Coordinates: x = column, y = row, original frame pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
from scipy.optimize import linear_sum_assignment

from sentinel_ml.tracking.kalman import ConstantVelocityKF


class State(Enum):
    NEW = 1
    CONFIRMED = 2
    MISSING = 3
    DEAD = 4


@dataclass(frozen=True)
class TrackerConfig:
    """Tracker settings. The noise values are the authors' defaults, not tuned by us.

    size_px: matching gate in pixels; 20 is the authors' no-altitude value.
    score_thr: detections with a lower score are ignored.
    border_margin_px: a track whose predicted position comes closer than this to the frame
        border is killed. 10 is the authors' rule (half of size_px). It means heads within
        10 px of the border never get a confirmed track; 0 only kills tracks that leave.
    use_altitude: scale the gate with the clip's altitude (authors' rule
        ``size = int(ref_altitude_m / altitude_m * size_px)``). Off by default.
    ref_altitude_m: altitude at which the gate equals ``size_px`` (the authors use 100 m).
    max_age_s: if set, the miss limit in seconds; it replaces ``max_age`` (frames) once the
        clip's fps and frame_stride are known. ``resolve_config`` does the conversion.
    adaptive_r: if set, a per-stream score threshold (decision 0018): ``score_thr`` becomes the
        cap and each frame uses ``clamp(adaptive_r * m, adaptive_floor, score_thr)``, where m is
        the median score (0 to 1) of the points with score >= ``adaptive_floor`` seen in the first
        ``adaptive_frames`` frames (running median until then, frozen after). Causal. None: off.
    use_cmc: apply the per-frame camera shifts passed to ``PointTracker.update`` (the full
        translation, in original pixels) to the predicted track positions. Off by default.

    A config with ``use_altitude`` or ``max_age_s`` is "unresolved": pass it through
    :func:`resolve_config` (``run_tracker.track_clip`` does) before building a tracker.
    """

    max_age: int = 5
    min_hits: int = 3
    score_thr: float = 0.2
    size_px: int = 20
    border_margin_px: int = 10
    use_altitude: bool = False
    ref_altitude_m: float = 100.0
    max_age_s: float | None = None
    use_cmc: bool = False
    adaptive_r: float | None = None
    adaptive_floor: float = 0.2
    adaptive_frames: int = 100
    p_pos: float = 10.0
    p_vel: float = 10000.0
    q_pos: float = 1.0
    q_vel: float = 0.5
    r_meas: float = 1.0


def resolve_config(cfg: TrackerConfig, fps: float | None, frame_stride: int,
                   altitude_m: float | None) -> TrackerConfig:
    """Turn seconds and altitude into the frames and pixels the tracker works in.

    * ``max_age_s`` becomes ``max_age`` frames: ``ceil(max_age_s * fps / frame_stride)``, at
      least 1 (``frame_stride`` > 1 means each processed frame spans several video frames).
    * ``use_altitude`` becomes a new ``size_px``: ``int(ref_altitude_m / altitude_m * size_px)``.
    The result has ``max_age_s = None`` and ``use_altitude = False``, so it is applied once.
    Units: ``fps`` in frames per second, ``altitude_m`` in metres, results in frames and pixels.
    """
    out = cfg
    if cfg.max_age_s is not None:
        if not fps or fps <= 0:
            raise ValueError("max_age_s needs the clip's fps (the header has none)")
        frames = max(1, math.ceil(cfg.max_age_s * fps / max(1, frame_stride) - 1e-9))
        out = replace(out, max_age=frames, max_age_s=None)
    if cfg.use_altitude:
        if altitude_m is None or altitude_m <= 0:
            raise ValueError("use_altitude needs altitude_m > 0")
        out = replace(out, size_px=max(2, int(cfg.ref_altitude_m / altitude_m * cfg.size_px)),
                      use_altitude=False)
    return out


class Track:
    """One tracked head: a Kalman filter plus the hit/miss counters of the state machine."""

    def __init__(self, track_id: int, xy: tuple[float, float], score: float, state: State,
                 cfg: TrackerConfig) -> None:
        self.id = track_id
        self.cfg = cfg
        self.state = state
        self.kf = ConstantVelocityKF(xy, cfg.p_pos, cfg.p_vel, cfg.q_pos, cfg.q_vel, cfg.r_meas)
        self.score = score
        self.missing_counter = 0
        self.active_counter = cfg.min_hits if state is State.CONFIRMED else 1

    @property
    def xy(self) -> tuple[float, float]:
        return self.kf.xy

    def predict(self, frame_size: tuple[int, int],
                camera_shift: tuple[float, float] | None = None) -> None:
        """Move the filter one frame ahead, then apply the camera shift, if any.

        The track is marked dead if the shifted prediction leaves the frame or comes closer
        than ``border_margin_px`` to its border.
        """
        self.kf.predict()
        if camera_shift is not None:
            self.kf.shift(camera_shift[0], camera_shift[1])
        x, y = self.kf.xy
        m = self.cfg.border_margin_px
        w, h = frame_size
        if x - m < 0 or y - m < 0 or x + m >= w or y + m >= h:
            self.state = State.DEAD

    def update(self, xy: tuple[float, float], score: float) -> None:
        self.kf.update(xy)
        self.score = score
        self.missing_counter = 0
        self.active_counter += 1
        if self.state is State.NEW and self.active_counter >= self.cfg.min_hits:
            self.state = State.CONFIRMED
        elif self.state is State.MISSING:
            self.state = State.CONFIRMED

    def mark_missed(self) -> None:
        if self.state is State.CONFIRMED:
            self.state = State.MISSING
        self.missing_counter += 1
        self.active_counter = 0
        if self.missing_counter > self.cfg.max_age:
            self.state = State.DEAD


class PointTracker:
    """Tracks head points over the frames of one clip. Use one instance per clip.

    Call :meth:`update` once per processed frame, in order. Track ids are integers,
    unique within the clip and never reused.
    """

    def __init__(self, frame_size: tuple[int, int], cfg: TrackerConfig | None = None) -> None:
        self.cfg = cfg or TrackerConfig()
        if self.cfg.use_altitude or self.cfg.max_age_s is not None:
            raise ValueError("unresolved config: pass it through resolve_config first")
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        self.tracks: list[Track] = []
        self._next_id = 1
        self._initialized = False
        self._scores: list[float] = []  # adaptive threshold: scores seen in the first frames
        self._frames_seen = 0

    def _new_track(self, xy: tuple[float, float], score: float, state: State) -> None:
        self.tracks.append(Track(self._next_id, xy, score, state, self.cfg))
        self._next_id += 1

    def _threshold(self, pts: np.ndarray) -> float:
        """Score threshold for this frame: ``score_thr``, or the causal per-stream one."""
        cfg = self.cfg
        if cfg.adaptive_r is None:
            return cfg.score_thr
        if self._frames_seen < cfg.adaptive_frames:
            self._scores.extend(pts[pts[:, 2] >= cfg.adaptive_floor][:, 2].tolist())
        self._frames_seen += 1
        if not self._scores:
            return cfg.score_thr
        m = float(np.median(self._scores))
        return float(min(cfg.score_thr, max(cfg.adaptive_floor, cfg.adaptive_r * m)))

    def _gate(self) -> float:
        return float(2 * (self.cfg.size_px // 2))

    def _similarity(self, dets: np.ndarray, trks: np.ndarray) -> np.ndarray:
        """(N_det, N_trk) matrix of 1 - min(dist, gate) / gate; 0 means outside the gate.

        Only pairs within the gate can be non zero, so they are found with a KD tree and the
        rest stay 0: the same matrix as the full distance table, without its cost when a frame
        holds thousands of people (decision 0035 section 10; real01 went from 0.17 s per frame).
        """
        from scipy.spatial import cKDTree

        gate = self._gate()
        sim = np.zeros((len(dets), len(trks)))
        pairs = cKDTree(dets).query_ball_tree(cKDTree(trks), r=gate)
        d_idx = np.repeat(np.arange(len(dets)), [len(p) for p in pairs])
        if len(d_idx) == 0:
            return sim
        t_idx = np.fromiter((k for p in pairs for k in p), int, len(d_idx))
        dist = np.linalg.norm(dets[d_idx] - trks[t_idx], axis=-1)  # same formula as before
        sim[d_idx, t_idx] = 1.0 - np.minimum(dist, gate) / gate
        return sim

    def _skip(self, steps: int) -> None:
        """Move every track over ``steps`` intervals in which the detector did not run."""
        for t in self.tracks:
            for _ in range(steps):
                if t.state is State.DEAD:
                    break
                t.predict(self.frame_size)
                t.missing_counter += 1  # nothing was looked at: a new track keeps its hits
                if t.missing_counter > self.cfg.max_age:
                    t.state = State.DEAD
        self.tracks = [t for t in self.tracks if t.state is not State.DEAD]

    def update(self, points: np.ndarray, camera_shift: tuple[float, float] | None = None,
               steps: int = 1) -> list[tuple[int, float, float, float]]:
        """Process one frame.

        Args:
            points: (N, 3) array of (x, y, score), pixels and score in [0, 1]. May be empty.
            camera_shift: (dx, dy) in original pixels, how far a static point moved in the image
                since the previous frame. Used only if ``cfg.use_cmc``; ``None`` means no shift.
            steps: processed-frame intervals since the previous call. 1 when none was skipped;
                a larger value predicts across the skipped ones and counts them as time passed.

        Returns:
            Rows (track_id, x, y, score) of the confirmed tracks matched in this frame,
            with the matched detection's position.
        """
        if steps < 1:
            raise ValueError("steps must be at least 1")
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        pts = pts[pts[:, 2] >= self._threshold(pts)]

        if not self._initialized:
            if len(pts) == 0:
                return []
            for x, y, s in pts:
                self._new_track((float(x), float(y)), float(s), State.CONFIRMED)
            self._initialized = True
            return [(t.id, t.xy[0], t.xy[1], t.score) for t in self.tracks]

        if steps > 1:
            self._skip(steps - 1)
        shift = camera_shift if self.cfg.use_cmc else None
        for t in self.tracks:
            t.predict(self.frame_size, shift)
        self.tracks = [t for t in self.tracks if t.state is not State.DEAD]

        matches: list[tuple[int, int]] = []
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        if len(pts) > 0 and len(self.tracks) > 0:
            sim = self._similarity(pts[:, :2], np.array([t.xy for t in self.tracks]))
            rows, cols = linear_sum_assignment(-sim)
            for d, k in zip(rows, cols, strict=True):
                if sim[d, k] > 0:
                    matches.append((int(d), int(k)))
                    matched_d.add(int(d))
                    matched_t.add(int(k))

        out = []
        for d, k in matches:
            t = self.tracks[k]
            x, y, s = pts[d]
            t.update((float(x), float(y)), float(s))
            if t.state is State.CONFIRMED:
                out.append((t.id, float(x), float(y), float(s)))
        for k, t in enumerate(self.tracks):
            if k not in matched_t:
                t.mark_missed()
        for d in range(len(pts)):
            if d not in matched_d:
                x, y, s = pts[d]
                self._new_track((float(x), float(y)), float(s), State.NEW)
        self.tracks = [t for t in self.tracks if t.state is not State.DEAD]
        return sorted(out)
