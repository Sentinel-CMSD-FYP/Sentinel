"""The alert rule (decision 0022, section 7): flag a zone only after several high ticks in a row."""

from __future__ import annotations

import numpy as np


class AlertPersistence:
    """``flag`` is True once ``risk >= threshold`` for ``persist_ticks`` scored ticks in a row.

    An unscored zone, a score below the threshold, or a gap in time resets that zone's count.
    ``every`` is the number of frames between ticks. The threshold has no default: it must be
    chosen on validation and passed in.
    """

    def __init__(self, rows: int, cols: int, threshold: float, persist_ticks: int,
                 every: int) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if min(rows, cols, persist_ticks, every) < 1:
            raise ValueError("rows, cols, persist_ticks and every must be at least 1")
        self.threshold = threshold
        self.persist_ticks = persist_ticks
        self.every = every
        self._count = np.zeros((rows, cols), int)
        self._last: int | None = None

    def update(self, frame_id: int, risk: np.ndarray, scored: np.ndarray) -> np.ndarray:
        """Boolean (rows, cols) flags at this tick. ``risk`` is ignored where not ``scored``."""
        scored = np.asarray(scored, bool)
        risk = np.asarray(risk, float)
        if risk.shape != self._count.shape or scored.shape != self._count.shape:
            raise ValueError(f"risk and scored must be {self._count.shape}")
        if not np.isfinite(risk[scored]).all():
            raise ValueError("a scored zone has a non-finite risk")
        if self._last is not None:
            if frame_id <= self._last:
                raise ValueError(f"tick {frame_id} is not after the last tick {self._last}")
            if frame_id - self._last != self.every:
                self._count[:] = 0
        self._last = frame_id
        high = scored & (np.where(scored, risk, 0.0) >= self.threshold)
        self._count = np.where(high, self._count + 1, 0)
        return self._count >= self.persist_ticks
