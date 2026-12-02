"""The footage a drone can replay: the clips in the clip library (``CLIPS_ROOT``) that have a video.

A video reaches the library by an upload through the API (``views.drone_source``) or by the
``add_footage`` command on this PC. Either way it is turned into an H.264 clip first
(``apps.pipeline.ingest``), so only a readable video can become a drone's source.
"""

from __future__ import annotations

from pathlib import Path

from django.conf import settings

from apps.clips.store import ClipStore, NotFound

# The four sample videos the product offers to run before anything is imported (real drone
# footage of crowds; decision 0036). Reset sends a drone back to no source.
SAMPLE_CLIPS = ("real01", "real02", "real03", "real04")

MAX_DURATION_S = 600.0  # a drone replays at most ten minutes of footage (it loops)


def seed_camera() -> dict:
    """The assumed camera of a drone that has no stated one (site geometry, see ``seed.py``)."""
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
                    "camera": clip.get("camera"), "sample": clip["clip_id"] in SAMPLE_CLIPS})
    return sorted(out, key=lambda e: library_rank(e["clipId"]))  # stable: names stay in order


def find(clip_id: str) -> dict:
    """The library entry for ``clip_id``; NotFound when it is missing or has no video."""
    for entry in library():
        if entry["clipId"] == clip_id:
            return entry
    raise NotFound(f"no footage {clip_id!r}")


PREVIEW_WIDTH = 640
PREVIEW_SECONDS = 60


def preview_path(clip_id: str) -> Path:
    """A small browser video of a library clip (640 px wide, at most a minute, no sound), made on
    first use and kept next to the clip as ``preview.mp4``. The full clips run to hundreds of MB,
    too much for a phone through the tunnel; the models still read the full clip."""
    import subprocess

    from sentinel_ml.flow.export import find_ffmpeg

    source = store().video_path(clip_id)
    out = source.with_name("preview.mp4")
    if out.exists() and out.stat().st_mtime >= source.stat().st_mtime:
        return out
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise NotFound("no ffmpeg, so no preview can be made")
    tmp = out.with_name("preview.tmp.mp4")
    cmd = [ffmpeg, "-y", "-v", "error", "-i", str(source), "-t", str(PREVIEW_SECONDS), "-an",
           "-vf", f"scale={PREVIEW_WIDTH}:-2", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise NotFound(f"preview failed: {done.stderr[-200:]}")
    tmp.replace(out)
    return out
