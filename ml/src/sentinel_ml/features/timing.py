"""When a risk tick happens and which input sample it may use (decision 0022, section 2).

All arguments are frame numbers (0 based). Nothing here ever uses data from a later frame.
"""

from __future__ import annotations

from collections.abc import Iterable


def is_tick(frame_id: int, every: int, offset: int) -> bool:
    """True on frames ``offset``, ``offset + every``, ``offset + 2 * every``, ..."""
    return frame_id >= offset and (frame_id - offset) % every == 0


def latest_usable(keys: Iterable[int], t: int, max_age: int, delay: int = 0) -> int | None:
    """The newest sample key a tick at frame ``t`` may use, or None.

    A sample stored under frame ``k`` is computed with data up to frame ``k + delay`` (``delay``
    is D's ``gap`` for flow, 0 for density), so it exists at ``t`` only if ``k + delay <= t``. It
    is still current only while ``t - k < max_age`` (the layer's ``max_age_frames``).
    """
    usable = [k for k in keys if k + delay <= t and 0 <= t - k < max_age]
    return max(usable) if usable else None
