"""Where a drone's model outputs come from.

``StreamSource`` replays the drone's footage as a live stream (``apps.pipeline.streams``, looped,
not recorded) running the density, flow and risk models, and reads the samples the stream
worker writes. ``FakeSource`` holds samples set by a test.

DroneCrowd footage has no flight log, so a drone's position on the site comes from its zone
assignment, not from GPS; everything it reports about the crowd comes from the models.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

DRONE_MODULES = ["density", "flow", "risk"]
NAME_PREFIX = "drone "
RESTART_AFTER_S = 15.0
# A worker rewrites its status every second from its own thread, even while the models load, so
# this much silence means the process died or hung. Waiting for the pipeline's general limit
# (a minute) would leave the drone's ground unwatched that long.
SILENT_AFTER_S = 10.0
RESTART_MAX_S = 300.0  # a stream that keeps failing at once is retried less and less often


@dataclass
class Sample:
    layer: str
    frame: int
    t_capture: float  # Unix seconds
    data: object
    header: dict


class FakeSource:
    """Test double: ``put`` a sample, the engine reads it as the newest of its layer."""

    def __init__(self) -> None:
        self.samples: dict[str, Sample] = {}
        self.state = "running"
        self.late_s = 0.0
        self.stopped = False

    def put(self, layer: str, data, t_capture: float, header: dict, frame: int = 0) -> None:
        self.samples[layer] = Sample(layer, frame, t_capture, data, header)

    def poll(self) -> None:
        pass

    def latest(self, layer: str) -> Sample | None:
        return self.samples.get(layer)

    def status(self) -> dict:
        return {"state": self.state, "late_s": self.late_s, "error": None, "stage": "live",
                "stream_id": None}

    def stop(self) -> None:
        self.stopped = True


class IdleSource:
    """The source of a drone that has no footage: it never has a reading."""

    camera: dict = {}

    def poll(self) -> None:
        pass

    def latest(self, layer: str) -> Sample | None:
        return None

    def status(self) -> dict:
        return {"state": "idle", "late_s": 0.0, "error": None, "stage": None, "stream_id": None}

    def stop(self) -> None:
        pass


def _silent_s(status: dict) -> float:
    """Seconds since the worker last wrote its status (0 when it carries no time)."""
    updated = status.get("updated")
    if not updated:
        return 0.0
    return (datetime.now(UTC) - datetime.fromisoformat(updated)).total_seconds()


class StreamSource:
    """A looping, unrecorded live stream of one stored clip."""

    def __init__(self, drone_id: str, clip_id: str, camera: dict) -> None:
        self.drone_id, self.clip_id, self.camera = drone_id, clip_id, camera
        self.stream_id: str | None = None
        self.offset = 0
        self.headers: dict[str, dict] = {}
        self.newest: dict[str, Sample] = {}
        self.last_start = 0.0
        self.error: str | None = None
        self.failures = 0
        self._status: dict = {}

    def _start(self) -> None:
        from django.conf import settings

        from apps.clips.store import ClipStore
        from apps.pipeline import streams

        self.last_start = time.time()
        self.offset, self.headers, self.newest = 0, {}, {}
        try:
            store = ClipStore(Path(settings.CLIPS_ROOT))
            video = store.video_path(self.clip_id)
            status = streams.create(str(video), DRONE_MODULES, f"{NAME_PREFIX}{self.drone_id}",
                                    self.clip_id, camera=self.camera, loop=True, record=False)
            streams.spawn(status["stream_id"])
            self.stream_id, self.error = status["stream_id"], None
            logger.info("drone %s: stream %s of clip %s", self.drone_id, self.stream_id,
                        self.clip_id)
        except Exception as e:  # missing clip, stream limit, ...; retried after a pause
            self.stream_id, self.error = None, f"{type(e).__name__}: {e}"
            logger.warning("drone %s: cannot start a stream of %s: %s", self.drone_id,
                           self.clip_id, self.error)

    def poll(self) -> None:
        from apps.pipeline import streams

        status = streams.read_stream(self.stream_id) if self.stream_id else None
        silent = (status is not None and status["state"] == "running"
                  and _silent_s(status) > SILENT_AFTER_S)
        if silent:
            streams.request_stop(self.stream_id)  # a hung worker must let go of the GPU
        ended = silent or status is None or status["state"] not in ("queued", "running")
        wait = min(RESTART_MAX_S, RESTART_AFTER_S * 2 ** self.failures)
        if ended and time.time() - self.last_start >= wait:
            if status and status.get("error"):
                self.error = status["error"]
            if self.stream_id:  # it ran before: count a run that never read a frame as a failure
                self.failures = self.failures + 1 if not (status or {}).get("frames_read") else 0
            self._start()
            status = streams.read_stream(self.stream_id) if self.stream_id else None
        self._status = status or {}
        if not self.stream_id:
            return
        streams.touch_reader(self.stream_id)
        lines, self.offset = streams.read_samples(self.stream_id, self.offset)
        for line in lines:
            if "header" in line:
                self.headers[line["layer"]] = line["header"]
            header = self.headers.get(line["layer"])
            if header is not None and line.get("t_capture") is not None:
                self.newest[line["layer"]] = Sample(line["layer"], line["frame"],
                                                    line["t_capture"], line["data"], header)

    def latest(self, layer: str) -> Sample | None:
        return self.newest.get(layer)

    def status(self) -> dict:
        s = self._status
        return {"state": s.get("state") or ("failed" if self.error else "starting"),
                "late_s": float(s.get("late_s") or 0.0), "stage": s.get("stage"),
                "error": s.get("error") or self.error, "stream_id": self.stream_id}

    def stop(self) -> None:
        from apps.pipeline import streams

        if self.stream_id:
            streams.request_stop(self.stream_id)


def stop_leftover_drone_streams() -> int:
    """Stop drone streams a previous server left running (their reader is gone) and delete the
    folders of ended ones: they keep no recording and no clip, only their samples."""
    import shutil

    from apps.pipeline import jobs, streams

    n = 0
    for s in streams.list_streams():
        if not str(s.get("name", "")).startswith(NAME_PREFIX):
            continue
        if s["state"] in jobs.ACTIVE:
            streams.request_stop(s["stream_id"])
            n += 1
        elif s.get("record") is False:
            shutil.rmtree(streams.streams_dir() / s["stream_id"], ignore_errors=True)
    return n
