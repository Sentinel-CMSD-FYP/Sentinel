"""How long a sample of an irregularly sampled layer stays on screen (decision 0031)."""

from __future__ import annotations

import math
from collections.abc import Iterable

MAX_AGE_CAP = 25  # frames; a longer silence is shown as a gap


def max_age_for(frame_ids: Iterable[int], configured: int, cap: int = MAX_AGE_CAP) -> int:
    """``max_age_frames``: the 90th percentile gap between processed frames.

    Never below ``configured`` and never above ``cap`` (unless ``configured`` is already higher).
    ``frame_ids`` are the frames that have a sample, in any order.
    """
    ids = sorted(frame_ids)
    gaps = sorted(b - a for a, b in zip(ids, ids[1:], strict=False))
    if not gaps:
        return configured
    typical = gaps[math.ceil(0.9 * len(gaps)) - 1]
    return max(configured, min(typical, cap))
