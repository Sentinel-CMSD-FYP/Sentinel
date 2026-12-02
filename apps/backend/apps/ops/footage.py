"""The footage a drone can replay: the clips in the clip library (``CLIPS_ROOT``) that have a video.

A video reaches the library by an upload through the API (``views.drone_source``) or by the
``add_footage`` command on this PC. Either way it is turned into an H.264 clip first
(``apps.pipeline.ingest``), so only a readable video can become a drone's source.
"""

from __future__ import annotations

from pathlib import Path

from django.conf import settings

from apps.clips.store import ClipStore, NotFound

from .seed import DRONES

DEFAULT_SOURCE = {drone_id: clip for drone_id, _label, _zone, clip in DRONES}  # for Reset

MAX_DURATION_S = 600.0  # a drone replays at most ten minutes of footage (it loops)


def seed_camera() -> dict:
    """The assumed camera of the seeded drones (site geometry, see ``seed.py``); used by Reset."""
    from . import geometry
    from .seed import FOOTPRINT_WIDTH_M, HFOV_DEG

    return {"altitude_m": round(geometry.altitude_for_width(FOOTPRINT_WIDTH_M, HFOV_DEG), 2),
            "hfov_deg": HFOV_DEG, "altitude_source": "assumed"}


def store() -> ClipStore:
    return ClipStore(Path(settings.CLIPS_ROOT))


def library_rank(clip_id: str) -> int:
    """Where a clip goes in the library: real or imported footage first (what an operator will
    pick), then the DroneCrowd samples (``seq...``), then live sources and recordings
    (``live_...``)."""
    if clip_id.startswith("live_"):
        return 2
    return 1 if clip_id.startswith("seq") else 0


def is_demo_clip(clip_id: str) -> bool:
    """The DroneCrowd samples (``seq...``) and old live recordings (``live_...``) are test and
    evaluation data, not product footage: the library never offers them to a drone. Set
    ``SHOW_DEMO_CLIPS=1`` to list them again for development."""
    import os

    if os.environ.get("SHOW_DEMO_CLIPS") == "1":
        return False
    return clip_id.startswith(("seq", "live_"))


def library() -> list[dict]:
    """Every clip with a video, as the API shows it, in ``library_rank`` order."""
    s = store()
    out = []
    for c in s.list_clips():
        if is_demo_clip(c["clip_id"]):
            continue
        try:
            clip = s.get_clip(c["clip_id"])
        except NotFound:
            continue
        if "video_url" not in clip:
            continue
        fps = float(clip["fps"] or 0)
        out.append({"clipId": clip["clip_id"], "name": clip.get("name", clip["clip_id"]),
                    "fps": fps, "frameSize": clip["frame_size"], "frames": clip["n_frames"],
                    "durationS": round(clip["n_frames"] / fps, 1) if fps else None,
                    "camera": clip.get("camera")})
    return sorted(out, key=lambda e: library_rank(e["clipId"]))  # stable: names stay in order


def find(clip_id: str) -> dict:
    """The library entry for ``clip_id``; NotFound when it is missing or has no video."""
    for entry in library():
        if entry["clipId"] == clip_id:
            return entry
    raise NotFound(f"no footage {clip_id!r}")
