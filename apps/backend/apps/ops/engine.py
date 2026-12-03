"""The live site engine: Tier 3a fusion, zones, alerts, suggestions and outcomes, once a second.

Every tick (SRS 2.1, 3.2):

1. each drone that is observing (not in transit) gives the newest density, flow and risk
   samples of its stream; a sample older than the latency budget is not used;
2. every frame zone is written to the site cells under the drone's footprint (fusion by
   coordinates only: two drones on one cell give the mean density and the highest risk);
3. each cell gets its observation state, following the honesty invariant (SRS 2.3):
   ``OBSERVED`` only with a risk score and 30 s of continuous dwell, ``NOT_ENOUGH_DWELL`` while
   observed for less, ``STALE`` from 2 s to 10 s after the last observation (density with its
   age, nothing else), ``GAP`` after that or when never observed;
4. each zone gets its peak risk over its observed cells and its coverage counts;
5. a zone at or above its threshold raises an alert at its peak cell, with the feature
   attribution of that moment and up to three ranked suggestions (``ranker``); it clears once
   the zone has stayed below threshold minus 0.05 for 30 s;
6. confirmed suggestions are followed for 10 minutes (outcome and verdict);
7. ``cell.batch``, ``zone.update`` and ``drone.update`` go to every WebSocket client
   (``hub``), and every 5 s ``health.update``.

The last hour of cells, zones and drones stays in memory for cell history and replay; zone
samples, alerts, suggestions, outcomes and events are stored in the database.
"""

from __future__ import annotations

import atexit
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from . import constants as C
from . import geometry, ranker, sources
from . import models as M
from .hub import hub

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[4]
FEATURE_NAMES = {"density_mean": "density", "density_trend": "densityRateOfChange",
                 "density_gradient": "densityGradient"}

FRAME_DTYPE = np.dtype([("i", "u2"), ("s", "u1"), ("d", "f4"), ("fd", "f4"), ("fs", "f4"),
                        ("r", "f4"), ("age", "i4"), ("dw", "i4"), ("ob", "u1")])
STATE_CODES = {C.OBSERVED: 1, C.NOT_ENOUGH_DWELL: 2, C.STALE: 3}
STATE_NAMES = {v: k for k, v in STATE_CODES.items()}


def now_ms() -> float:
    return time.time() * 1000.0


def iso_ms(ms: float) -> str:
    return M.iso_ms(ms)


def risk_rule() -> dict:
    """``critical_per_m2`` and ``horizon_s`` of the Tier 2 rule (ml/configs/risk.yaml)."""
    try:
        import yaml

        cfg = yaml.safe_load((REPO / "ml" / "configs" / "risk.yaml").read_text())
        return {"critical_per_m2": float(cfg["rule"]["critical_per_m2"]),
                "horizon_s": float(cfg["rule"]["horizon_s"]), "window": int(cfg["window"])}
    except Exception:  # the defaults of decision 0008
        return {"critical_per_m2": 4.0, "horizon_s": 10.0, "window": 10}


def clip_frame_size(clip_id: str | None) -> tuple[int, int]:
    """``(width, height)`` of a library clip's video; 1920 x 1080 when it is unknown."""
    if clip_id:
        from . import footage as F

        try:
            w, h = F.find(clip_id)["frameSize"]
            return int(w), int(h)
        except Exception:  # missing clip or a broken clip.json: keep the default shape
            pass
    return 1920, 1080


def clip_scale_fits(clip_id: str | None) -> dict:
    """``{"scale_fits": [...]}`` when the library clip has a measured ground scale (decision 0035
    section 11), else ``{}``; risk then uses it in place of the drone's assumed altitude."""
    if clip_id:
        from . import footage as F

        try:
            fits = (F.find(clip_id)["camera"] or {}).get("scale_fits")
        except Exception:  # missing clip or a broken clip.json: the assumed camera
            return {}
        if fits:
            return {"scale_fits": fits}
    return {}


RISK_MODELS = ("rule", "g", "f")


@dataclass
class CellLive:
    density: float | None = None
    flow: dict | None = None
    risk: float | None = None
    risks: dict = field(default_factory=dict)  # the score of each model, rule g f (0039)
    last_ms: float | None = None  # when the engine last wrote it
    capture_ms: float | None = None  # capture time of the newest frame behind its values
    dwell_start_ms: float | None = None
    observed_by: list = field(default_factory=list)
    state: str = C.GAP
    history: deque = field(default_factory=lambda: deque(maxlen=40))  # (ms, density)


@dataclass
class DroneLive:
    drone_id: str
    label: str
    assigned_zone_id: str | None
    altitude_m: float
    hfov_deg: float
    cols: int
    rows: int
    footprint: geometry.Footprint | None
    source: object
    state: str = C.OBSERVE
    transit_until_ms: float = 0.0
    target: geometry.Footprint | None = None
    link: str = C.OFFLINE
    last_capture_ms: float | None = None
    clip_id: str = ""  # the footage this drone replays
    people_in_frame: float | None = None  # the density model's count over the whole frame


class Engine:
    def __init__(self, site_id: str, source_factory, persist: bool = True) -> None:
        self.site_id = site_id
        self.source_factory = source_factory
        self.persist = persist
        self.lock = threading.RLock()
        self.rule = risk_rule()
        self.cells: dict[str, CellLive] = {}
        self.drones: dict[str, DroneLive] = {}
        self.frames: deque = deque(maxlen=int(C.HISTORY_MS / 1000 / C.RECORD_S))
        self.latencies: deque = deque(maxlen=120)
        self.zone_live: dict[str, dict] = {}
        self.below_since: dict[str, float] = {}
        self.health: dict = {}
        self.last_tick_ms: float | None = None
        self.last_record_ms: float | None = None  # newest history frame (RECORD_S apart)
        self.last_health_ms = 0.0
        self.tick_errors = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._grounds: dict[tuple, tuple] = {}  # measured ground scale per drone source and size
        self.load_config()

    # ---------------------------------------------------------------- configuration

    def load_config(self) -> None:
        """(Re)read the site, zones, exits and thresholds; keep the drones that exist."""
        with self.lock:
            site = M.Site.objects.get(site_id=self.site_id)
            self.site = site
            self.risk_scorer = site.risk_scorer if site.risk_scorer in RISK_MODELS else "rule"
            self.origin = (site.origin_lat, site.origin_lon)
            self.grid_cols, self.grid_rows = site.cols, site.rows
            self.index = {C.cell_id(c, r): r * site.cols + c
                          for r in range(site.rows) for c in range(site.cols)}
            self.ids = sorted(self.index, key=self.index.get)
            self.zones = {z.zone_id: z.wire() for z in M.Zone.objects.filter(site=site)}
            self.zone_of: dict[str, str] = {}
            for z in self.zones.values():
                for cid in z["cellIds"]:
                    self.zone_of[cid] = z["zoneId"]
            self.exits = [e.wire() for e in M.Exit.objects.filter(site=site)]
            self.thresholds = {}
            for t in M.ThresholdSet.objects.filter(site=site).order_by("version"):
                self.thresholds[t.zone_id] = t.risk_threshold
            for d in M.Drone.objects.filter(site=site):
                if d.drone_id in self.drones:
                    continue
                cols, rows = geometry.footprint_size(d.altitude_m, d.hfov_deg,
                                                     clip_frame_size(d.source_clip))
                fp = (geometry.Footprint(d.anchor_col, d.anchor_row, cols, rows)
                      if d.anchor_col is not None else None)
                camera = {"altitude_m": d.altitude_m, "hfov_deg": d.hfov_deg,
                          "altitude_source": "assumed", **clip_scale_fits(d.source_clip)}
                self.drones[d.drone_id] = DroneLive(
                    d.drone_id, d.label, d.assigned_zone_id, d.altitude_m, d.hfov_deg, cols,
                    rows, fp, self._make_source(d.drone_id, d.source_clip, camera),
                    state=C.OBSERVE if fp or not d.source_clip else C.TRANSIT,
                    clip_id=d.source_clip)

    def set_risk_scorer(self, scorer: str) -> None:
        """Switch which model drives the map, the bands and the alerts (decision 0039)."""
        if scorer not in RISK_MODELS:
            raise ValueError(f"unknown risk model {scorer!r}")
        with self.lock:
            self.risk_scorer = scorer
            for cell in self.cells.values():  # at once, not at the next tick
                if cell.state in (C.OBSERVED, C.NOT_ENOUGH_DWELL):
                    cell.risk = cell.risks.get(scorer)
                    if cell.risk is None:
                        cell.state = C.NOT_ENOUGH_DWELL
                    elif cell.state == C.NOT_ENOUGH_DWELL and cell.dwell_start_ms is not None:
                        cell.state = C.OBSERVED if (
                            time.time() * 1000 - cell.dwell_start_ms >= C.DWELL_GATE_MS
                        ) else C.NOT_ENOUGH_DWELL

    def _make_source(self, drone_id: str, clip_id: str, camera: dict):
        """The stream of a drone's footage, or an idle source when it has none."""
        if not clip_id:
            return sources.IdleSource()
        return self.source_factory(drone_id, clip_id, camera)

    def threshold_of(self, zone_id: str) -> float:
        z = self.zones.get(zone_id, {})
        return self.thresholds.get(zone_id, z.get("riskThreshold", C.DEFAULT_ALERT_THRESHOLD))

    # ---------------------------------------------------------------- running

    def start(self) -> None:
        if self._thread:
            return
        self._thread = threading.Thread(target=self._run, name="ops_engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        for d in self.drones.values():
            try:
                d.source.stop()
            except Exception:
                logger.exception("stopping drone %s", d.drone_id)

    def _run(self) -> None:
        from django.db import close_old_connections

        next_t = time.time()
        while not self._stop.is_set():
            close_old_connections()
            try:
                self.tick(now_ms())
            except Exception:
                self.tick_errors += 1
                logger.exception("engine tick failed")
            next_t += C.TICK_S
            self._stop.wait(max(0.0, next_t - time.time()))
            if time.time() - next_t > 5:  # fell far behind (suspend): do not catch up
                next_t = time.time()

    # ---------------------------------------------------------------- one tick

    def tick(self, now: float) -> dict:
        with self.lock:
            self._move_drones(now)
            seen = self._observe(now)
            batch = self._update_cells(now, seen)
            zones = self._update_zones(now)
            drones = [self.drone_wire(d, now) for d in self.drones.values()]
            record = self.last_record_ms is None or now - self.last_record_ms >= C.RECORD_S * 900
            if record:
                self.last_record_ms = now
                self._record_frame(now, zones, drones)
            self.last_tick_ms = now
            events = self._alerts(now)
            self._outcomes(now)
        hub.publish("CELLS", {"type": "cell.batch", "payload": batch})
        for z in zones:
            hub.publish("ZONES", {"type": "zone.update", "payload": z})
        for d in drones:
            hub.publish("DRONES", {"type": "drone.update", "payload": d})
        for msg in events:
            hub.publish(msg.pop("_channel"), msg)
        if now - self.last_health_ms >= C.HEALTH_EVERY_S * 1000:
            self.last_health_ms = now
            self.health = self.compute_health(now)
            hub.publish("HEALTH", {"type": "health.update", "payload": self.health})
        if self.persist and record:
            self._persist_zones(now, zones)
        return {"cells": batch, "zones": zones, "drones": drones, "events": events}

    def _move_drones(self, now: float) -> None:
        for d in self.drones.values():
            if d.state == C.TRANSIT and d.target is not None and now >= d.transit_until_ms:
                d.footprint, d.target, d.state = d.target, None, C.OBSERVE

    def _observe(self, now: float) -> dict[str, list]:
        """Per site cell, the observations of this tick: (drone, density, flow, risk)."""
        seen: dict[str, list] = {}
        for d in self.drones.values():
            src = d.source
            try:
                src.poll()
            except Exception:
                logger.exception("drone %s: reading samples failed", d.drone_id)
            dens = src.latest("density")
            age = (now - dens.t_capture * 1000) if dens else None
            st = src.status()
            if dens is None or st["state"] not in ("running", "queued"):
                d.link = C.OFFLINE
            elif age > C.LATENCY_BUDGET_MS:
                d.link = C.DEGRADED
            else:
                d.link = C.ONLINE
            if d.state != C.OBSERVE or d.footprint is None or d.link != C.ONLINE:
                continue
            if d.last_capture_ms != dens.t_capture * 1000:
                # capture to screen delay of a reading, counted once when it first reaches the
                # map; a reading that waits for its successor is not another delay (0036)
                self.latencies.append(age)
            d.last_capture_ms = dens.t_capture * 1000
            flow = self._fresh(src.latest("flow"), now)
            risk = self._fresh(src.latest("risk"), now)
            self._write_frame(d, dens, flow, risk, seen)
        return seen

    @staticmethod
    def _fresh(sample, now: float):
        if sample is None or now - sample.t_capture * 1000 > C.LATENCY_BUDGET_MS:
            return None
        return sample

    def _measured_ground(self, d: DroneLive, size: tuple[int, int], frame: int):
        """The clip's measured ground scale at ``frame`` (decision 0035 section 11), or None
        when the drone's footage has none (then its assumed altitude gives the scale)."""
        camera = getattr(d.source, "camera", None) or {}
        key = (d.drone_id, d.clip_id, size)
        if key not in self._grounds:
            ground = None
            try:
                from sentinel_ml.features.units import ground_for, uses_measured_scale

                if uses_measured_scale(camera):
                    ground = ground_for(size, camera, d.altitude_m, d.hfov_deg)
            except ImportError:  # the API without the model package: the assumed camera
                ground = None
            frames = 0
            if ground is not None and d.clip_id:
                from . import footage as F

                try:
                    frames = int(F.find(d.clip_id)["frames"])
                except Exception:  # missing clip: fits by stream frame as it is
                    frames = 0
            self._grounds[key] = (ground, frames)
        ground, frames = self._grounds[key]
        if ground is None:
            return None
        return ground.for_frame(frame % frames if frames else frame)  # the stream loops

    def _write_frame(self, d: DroneLive, dens, flow, risk, seen: dict) -> None:
        dg = dens.header["grid"]
        shape = (dg["rows"], dg["cols"])
        width = geometry.ground_width_m(d.altitude_m, d.hfov_deg)
        fw, fh = dens.header.get("frame_size", [1920, 1080])
        zone_area = (width / dg["cols"]) * (width * fh / fw / dg["rows"])
        dvalid, dvals = dens.data.get("valid"), dens.data["density"]
        counts = np.asarray(dvals, float)
        if dvalid is not None:
            counts = np.where(np.asarray(dvalid, bool), counts, 0.0)
        d.people_in_frame = float(counts.sum())
        ground = self._measured_ground(d, (int(fw), int(fh)), int(getattr(dens, "frame", 0)))
        per_m2 = None
        if ground is not None:  # people per m2 as risk computes them, zone by zone
            from sentinel_ml.features import zones as Z
            from sentinel_ml.features.units import POOL_BELOW_M2

            ok = (np.ones(shape, bool) if dvalid is None else np.asarray(dvalid, bool))
            per_m2, ok = Z.density(np.asarray(dvals, float), ok, ground.zone_area_m2(*shape),
                                   POOL_BELOW_M2)
            dvalid = ok
        fshape = fvals = None
        if flow is not None:
            fg = flow.header["grid"]
            fshape = (fg["rows"], fg["cols"])
            fvals = flow.data
            to_mps = 1.0
            fps = float(flow.header.get("fps") or 25.0)
            if flow.header.get("units") == "px_per_frame":
                to_mps = width / fw * fps
                if ground is not None:  # metres per pixel row by row
                    to_mps = ground.gsd_rows(fshape[0]) * fps
        rvals = None
        primary = str((risk.header.get("scorer") if risk is not None else None) or "rule").lower()
        if risk is not None and tuple(
                (risk.header["grid"]["rows"], risk.header["grid"]["cols"])) == shape:
            rvals = risk.data
        for cid in d.footprint.cells(self.grid_cols, self.grid_rows):
            col, row = C.parse_cell_id(cid)
            fr, fc = d.footprint.frame_cell(col, row, shape)
            if dvalid is not None and not dvalid[fr][fc]:
                continue
            density = (float(per_m2[fr][fc]) if per_m2 is not None
                       else float(dvals[fr][fc]) / zone_area)
            f = None
            if fvals is not None:
                gr, gc = d.footprint.frame_cell(col, row, fshape)
                k = float(to_mps[gr]) if isinstance(to_mps, np.ndarray) else to_mps
                if (not fvals.get("valid") or fvals["valid"][gr][gc]) and math.isfinite(k):
                    u = float(fvals["u"][gr][gc]) * k
                    v = float(fvals["v"][gr][gc]) * k
                    f = {"dirDeg": round((math.degrees(math.atan2(u, -v)) + 360) % 360),
                         "speedMps": round(math.hypot(u, v), 3)}
            models: dict[str, float] = {}
            if rvals is not None:
                if rvals["valid"][fr][fc]:
                    models[primary] = float(rvals["risk"][fr][fc])
                for m in ("g", "f"):
                    ok = rvals.get(f"valid_{m}")
                    if ok is not None and ok[fr][fc]:
                        models[m] = float(rvals[f"risk_{m}"][fr][fc])
            r = models.get(self.risk_scorer)
            seen.setdefault(cid, []).append((d.drone_id, density, f, r, dens.t_capture * 1000,
                                             models))

    def _update_cells(self, now: float, seen: dict) -> list[dict]:
        batch = []
        for cid in self.ids:
            obs = seen.get(cid)
            cell = self.cells.get(cid)
            if obs:
                if cell is None:
                    cell = self.cells[cid] = CellLive()
                continuing = (cell.last_ms is not None and cell.dwell_start_ms is not None
                              and now - cell.last_ms <= 2.5 * C.RECORD_S * 1000
                              and cell.state in (C.OBSERVED, C.NOT_ENOUGH_DWELL))
                if not continuing:
                    cell.dwell_start_ms = now
                    cell.history.clear()
                cell.last_ms = now
                cell.capture_ms = min(o[4] for o in obs)
                scored = [o for o in obs if o[3] is not None]
                # Where drones overlap, the scored reading and its density come from the same
                # drone, so a cell never shows a risk of 1.0 beside the density of another drone.
                lead = max(scored, key=lambda o: o[3]) if scored else None
                cell.density = lead[1] if lead else sum(o[1] for o in obs) / len(obs)
                flows = [o[2] for o in obs if o[2] is not None]
                cell.flow = (lead[2] if lead and lead[2] is not None else
                             (flows[0] if flows else None))
                cell.risk = lead[3] if lead else None
                per = [o[5] if len(o) > 5 else {} for o in obs]
                cell.risks = {m: max(p[m] for p in per if m in p)
                              for m in RISK_MODELS if any(m in p for p in per)}
                cell.observed_by = sorted({o[0] for o in obs})
                cell.history.append((now, cell.density))
                dwell = now - cell.dwell_start_ms
                cell.state = (C.OBSERVED if cell.risk is not None and dwell >= C.DWELL_GATE_MS
                              else C.NOT_ENOUGH_DWELL)
                batch.append(self.cell_wire(cid, cell, now))
            elif cell is not None and cell.state != C.GAP:
                age = now - cell.capture_ms
                if age > C.STALE_MAX_AGE_MS:
                    self.cells[cid] = CellLive()
                    batch.append(self.cell_wire(cid, self.cells[cid], now))
                    continue
                if age > C.FRESH_MAX_AGE_MS and cell.state != C.STALE:
                    cell.state, cell.flow, cell.risk = C.STALE, None, None
                    cell.dwell_start_ms = None
                batch.append(self.cell_wire(cid, cell, now))
        return batch

    def cell_wire(self, cid: str, cell: CellLive | None, now: float) -> dict:
        ts = iso_ms(now)
        if cell is None or cell.state == C.GAP:
            return {"cellId": cid, "ts": ts, "observationState": C.GAP, "densityPerSqM": None,
                    "flow": None, "risk": None, "ageMs": 0, "dwellMs": 0, "observedBy": []}
        age = max(0, int(now - cell.capture_ms))
        dwell = int(now - cell.dwell_start_ms) if cell.dwell_start_ms is not None else 0
        observed = cell.state == C.OBSERVED
        return {"cellId": cid, "ts": ts, "observationState": cell.state,
                "densityPerSqM": round(cell.density, 3),
                "flow": cell.flow if cell.state != C.STALE else None,
                "risk": ({"score": round(cell.risk, 3), "band": C.band_of(cell.risk)}
                         if observed else None),
                "ageMs": age, "dwellMs": dwell if cell.state != C.STALE else 0,
                "observedBy": list(cell.observed_by)}

    def _update_zones(self, now: float) -> list[dict]:
        out = []
        for zid, z in self.zones.items():
            counts = {C.OBSERVED: 0, C.NOT_ENOUGH_DWELL: 0, C.STALE: 0, C.GAP: 0}
            peak, peak_cell = None, None
            by_model: dict[str, float] = {}
            for cid in z["cellIds"]:
                cell = self.cells.get(cid)
                state = cell.state if cell else C.GAP
                counts[state] += 1
                if state == C.OBSERVED and (peak is None or cell.risk > peak):
                    peak, peak_cell = cell.risk, cid
                if state in (C.OBSERVED, C.NOT_ENOUGH_DWELL):
                    for m, v in cell.risks.items():
                        by_model[m] = max(by_model.get(m, 0.0), v)
            upd = {"zoneId": zid, "ts": iso_ms(now),
                   "risk": ({"score": round(peak, 3), "band": C.band_of(peak)}
                            if peak is not None else None),
                   "coverage": {"observed": counts[C.OBSERVED],
                                "notEnoughDwell": counts[C.NOT_ENOUGH_DWELL],
                                "stale": counts[C.STALE], "gap": counts[C.GAP],
                                "total": len(z["cellIds"])},
                   "peakCellId": peak_cell,
                   "riskModels": {m: round(by_model[m], 3) if m in by_model else None
                                  for m in RISK_MODELS}}
            self.zone_live[zid] = upd
            out.append(upd)
        return out

    # ---------------------------------------------------------------- drones

    def drone_wire(self, d: DroneLive, now: float, full: bool = False) -> dict:
        fp = d.footprint if d.state == C.OBSERVE else None
        if fp is not None:
            east, north = fp.centre_m(self.site.cell_size_m)
        elif d.target is not None:
            east, north = d.target.centre_m(self.site.cell_size_m)
        else:
            east, north = 0.0, 0.0
        pose = geometry.ground_to_lat_lon(self.origin, east, north)
        out = {"droneId": d.drone_id, "ts": iso_ms(now), "state": d.state, "link": d.link,
               "pose": {"lat": pose["lat"], "lon": pose["lon"], "altM": round(d.altitude_m, 1),
                        "headingDeg": 0},
               "footprintCells": fp.cells(self.grid_cols, self.grid_rows) if fp else [],
               "batteryPct": None, "registration": None}
        if full:
            out.update(label=d.label, assignedZoneId=d.assigned_zone_id, sourceClipId=d.clip_id,
                       peopleInFrame=(None if d.people_in_frame is None
                                      else round(d.people_in_frame)),
                       source=self._source_status(d))
        return out

    @staticmethod
    def _source_status(d: DroneLive) -> dict:
        try:
            s = d.source.status()
        except Exception:
            return {"state": "failed", "error": "the source did not answer"}
        return {"state": s.get("state"), "stage": s.get("stage"), "error": s.get("error")}

    def set_source(self, drone_id: str, clip_id: str, camera: dict | None, now: float) -> dict:
        """Make ``drone_id`` replay ``clip_id``: stop its stream, start one of the new footage.

        The ground the clip covers becomes the drone's zone (``_derive_zone``). ``camera`` (a
        clip.json camera block) replaces the drone's altitude and field of view, and so the size
        of that ground. Without it the drone keeps its camera, which is flagged as assumed. An
        empty ``clip_id`` clears the drone: no source, no zone (decision 0036).
        """
        with self.lock:
            d = self.drones[drone_id]
            d.source.stop()
            if not clip_id:
                return self._clear_source(d, now)
            altitude, hfov = d.altitude_m, d.hfov_deg
            if camera and camera.get("hfov_deg") is not None:
                altitude, hfov = float(camera["altitude_m"]), float(camera["hfov_deg"])
            used = {"altitude_m": altitude, "hfov_deg": hfov,
                    "altitude_source": (camera or {}).get("altitude_source", "assumed")}
            if used["altitude_source"] == "assumed":
                used.update(clip_scale_fits(clip_id))
            d.source = self._make_source(drone_id, clip_id, used)
            d.clip_id = clip_id
            d.people_in_frame = None
            self._grounds = {k: v for k, v in self._grounds.items() if k[0] != drone_id}
            M.Drone.objects.filter(drone_id=drone_id).update(
                source_clip=clip_id, altitude_m=altitude, hfov_deg=hfov)
            d.altitude_m, d.hfov_deg = altitude, hfov
            # a portrait clip covers a tall footprint, a landscape one a wide footprint
            d.cols, d.rows = geometry.footprint_size(altitude, hfov, clip_frame_size(clip_id))
            return self._derive_zone(d, clip_id, now)

    def _footprints_of_others(self, d: DroneLive) -> set[str]:
        taken: set[str] = set()
        for o in self.drones.values():
            fp = o.footprint or o.target
            if o is not d and fp is not None:
                taken.update(fp.cells(self.grid_cols, self.grid_rows))
        return taken

    def _derive_zone(self, d: DroneLive, clip_id: str, now: float) -> dict:
        """The zone of a drone is the ground its footage covers: a footprint of the grid that no
        other drone holds, named after the clip. The drone starts observing it at once."""
        zone_id = f"zone-{d.drone_id.lower()}"
        taken = self._footprints_of_others(d)
        fp = None
        mid_c, mid_r = self.grid_cols / 2, self.grid_rows / 2
        spots = sorted(((c, r) for r in range(max(1, self.grid_rows - d.rows + 1))
                        for c in range(max(1, self.grid_cols - d.cols + 1))),
                       key=lambda p: (p[0] + d.cols / 2 - mid_c) ** 2
                       + (p[1] + d.rows / 2 - mid_r) ** 2)
        for col0, row0 in spots:  # the free spot nearest the middle of the grid
            cand = geometry.Footprint(col0, row0, d.cols, d.rows)
            if not taken.intersection(cand.cells(self.grid_cols, self.grid_rows)):
                fp = cand
                break
        if fp is None:  # the grid is full: share the middle with the others
            fp = geometry.footprint_at(self.grid_cols / 2, self.grid_rows / 2, d.cols, d.rows,
                                       self.grid_cols, self.grid_rows)
        try:
            from . import footage as F
            name = str(F.find(clip_id)["name"])
        except Exception:
            name = clip_id
        old = self.zones.get(zone_id)
        for cid in (old["cellIds"] if old else []):
            self.cells.pop(cid, None)
        M.Zone.objects.update_or_create(
            site=self.site, zone_id=zone_id,
            defaults={"name": name, "cell_ids": fp.cells(self.grid_cols, self.grid_rows)})
        if not M.ThresholdSet.objects.filter(site=self.site, zone_id=zone_id).exists():
            M.ThresholdSet.objects.create(
                site=self.site, zone_id=zone_id, risk_threshold=C.DEFAULT_ALERT_THRESHOLD,
                density_threshold=C.DEFAULT_DENSITY_THRESHOLD, version=1, changed_by="system",
                changed_at=datetime.fromtimestamp(now / 1000, UTC))
        d.assigned_zone_id, d.footprint, d.target, d.state = zone_id, fp, None, C.OBSERVE
        M.Drone.objects.filter(drone_id=d.drone_id).update(
            assigned_zone_id=zone_id, anchor_col=fp.col0, anchor_row=fp.row0)
        self.load_config()
        return self.drone_wire(d, now, full=True)

    def _clear_source(self, d: DroneLive, now: float) -> dict:
        """No footage: close the drone's alerts, remove its derived zone and leave it idle."""
        zone_id = d.assigned_zone_id
        events: list[dict] = []
        if zone_id and zone_id in self.zones:
            when = datetime.fromtimestamp(now / 1000, UTC)
            for alert in M.Alert.objects.filter(site_id=self.site_id, zone_id=zone_id,
                                                status__in=("OPEN", "ACKNOWLEDGED")):
                events += self._clear(alert, when)
            for cid in self.zones[zone_id]["cellIds"]:
                self.cells.pop(cid, None)
            self.zone_live.pop(zone_id, None)
            self.below_since.pop(zone_id, None)
            M.Zone.objects.filter(site=self.site, zone_id=zone_id).delete()
            M.ThresholdSet.objects.filter(site=self.site, zone_id=zone_id).delete()
        d.source, d.clip_id, d.people_in_frame = sources.IdleSource(), "", None
        d.assigned_zone_id, d.footprint, d.target, d.state = None, None, None, C.OBSERVE
        d.link, d.last_capture_ms = C.OFFLINE, None
        self._grounds = {k: v for k, v in self._grounds.items() if k[0] != d.drone_id}
        M.Drone.objects.filter(drone_id=d.drone_id).update(
            source_clip="", assigned_zone_id=None, anchor_col=None, anchor_row=None)
        self.load_config()
        for msg in events:
            hub.publish(msg.pop("_channel"), msg)
        return self.drone_wire(d, now, full=True)

    def assign(self, drone_id: str, zone_id: str, now: float) -> dict:
        with self.lock:
            d = self.drones[drone_id]
            z = self.zones[zone_id]
            cx, cy = geometry.zone_centre(z["cellIds"])
            others = [o for o in self.drones.values() if o is not d and o.assigned_zone_id ==
                      zone_id and o.footprint is not None]
            if others:  # a second drone of a zone looks at the part the first one does not
                taken = {c for o in others for c in o.footprint.cells()}
                free = [c for c in z["cellIds"] if c not in taken]
                if free:
                    cx, cy = geometry.zone_centre(free)
            target = geometry.footprint_at(cx, cy, d.cols, d.rows, self.grid_cols, self.grid_rows)
            start = d.footprint or d.target or target
            (x0, y0), (x1, y1) = start.centre_m(), target.centre_m()
            seconds = max(C.TRANSIT_MIN_S, math.hypot(x1 - x0, y1 - y0) / C.TRANSIT_SPEED_MPS)
            d.assigned_zone_id, d.target, d.state = zone_id, target, C.TRANSIT
            d.footprint = None
            d.transit_until_ms = now + seconds * 1000
            M.Drone.objects.filter(drone_id=drone_id).update(
                assigned_zone_id=zone_id, anchor_col=target.col0, anchor_row=target.row0)
            return self.drone_wire(d, now, full=True)

    # ---------------------------------------------------------------- alerts

    def attribution(self, cid: str) -> list[dict]:
        """Feature values of a cell over the Tier 2 window and their share of the rule score.

        The rule (ml/configs/risk.yaml) is clip((mean + trend * horizon) / critical), so the
        density term contributes mean / critical and the trend term trend * horizon /
        critical; the gradient is computed but is not part of the rule.
        """
        cell = self.cells.get(cid)
        crit, horizon = self.rule["critical_per_m2"], self.rule["horizon_s"]
        hist = list(cell.history)[-self.rule["window"]:] if cell else []
        if not hist:
            return []
        t = np.array([h[0] for h in hist]) / 1000.0
        y = np.array([h[1] for h in hist])
        mean = float(y.mean())
        trend = float(np.polyfit(t - t[0], y, 1)[0]) if len(hist) >= 2 and np.ptp(t) > 0 else 0.0
        col, row = C.parse_cell_id(cid)
        grads = []
        for c, r in ((col - 1, row), (col + 1, row), (col, row - 1), (col, row + 1)):
            other = self.cells.get(C.cell_id(c, r)) if 0 <= c < self.grid_cols and \
                0 <= r < self.grid_rows else None
            if other is not None and other.density is not None and other.state != C.GAP:
                grads.append(abs(cell.density - other.density))
        out = [{"feature": "density", "contribution": round(mean / crit, 3),
                "value": round(mean, 3)},
               {"feature": "densityRateOfChange", "contribution": round(trend * horizon / crit, 3),
                "value": round(trend, 4)}]
        if grads:
            out.append({"feature": "densityGradient", "contribution": 0.0,
                        "value": round(max(grads), 3)})
        return sorted(out, key=lambda a: -abs(a["contribution"]))

    def _view(self, cid: str) -> ranker.CellView:
        cell = self.cells.get(cid)
        if cell is None or cell.state == C.GAP:
            return ranker.CellView(C.GAP, None, None, None)
        return ranker.CellView(cell.state, cell.risk if cell.state == C.OBSERVED else None,
                               cell.density, (cell.flow or {}).get("speedMps"))

    def _alerts(self, now: float) -> list[dict]:
        events = []
        active = {a.zone_id: a for a in M.Alert.objects.filter(
            site_id=self.site_id, status__in=("OPEN", "ACKNOWLEDGED"))}
        when = datetime.fromtimestamp(now / 1000, UTC)
        for zid, upd in self.zone_live.items():
            threshold = self.threshold_of(zid)
            score = upd["risk"]["score"] if upd["risk"] else None
            alert = active.get(zid)
            if alert is None:
                if score is not None and score >= threshold:
                    events += self._raise(zid, upd, threshold, when)
                continue
            if score is not None and score > alert.score and C.band_of(score) != alert.band:
                alert.score, alert.band = score, C.band_of(score)
                alert.save(update_fields=["score", "band"])
                events.append({"_channel": "ALERTS", "type": "alert.updated",
                               "payload": alert.wire()})
            if score is not None and score < threshold - C.ALERT_CLEAR_HYSTERESIS:
                since = self.below_since.setdefault(zid, now)
                if now - since >= C.ALERT_CLEAR_HOLD_MS:
                    events += self._clear(alert, when)
            else:
                self.below_since.pop(zid, None)
        return events

    def _raise(self, zid: str, upd: dict, threshold: float, when: datetime) -> list[dict]:
        cid = upd["peakCellId"]
        score = upd["risk"]["score"]
        alert = M.Alert.objects.create(
            alert_id=f"A-{next_number('alert', 1000):04d}", raised_at=when,
            site_id=self.site_id, zone_id=zid, cell_id=cid, score=score, threshold=threshold,
            band=C.band_of(score), attribution=self.attribution(cid),
            risk_model=self.risk_scorer)
        zone = self.zones[zid]
        record_event("ALERT", self.site_id, zid,
                     f"{alert.band.title()} risk {score:.2f} in {zone['name']} at {cid}"
                     + ("" if self.risk_scorer == "rule"
                        else f" (model {self.risk_scorer.upper()})"),
                     alert.alert_id, when)
        options = ranker.rank(alert.wire(), zone, self.exits, self._view)
        rows = []
        for o in options:
            rows.append(M.Suggestion.objects.create(
                suggestion_id=f"SG-{next_number('suggestion', 0):04d}", alert=alert,
                rank=o["rank"], status=o["status"], action=o["action"],
                target_exit_id=o["targetExitId"], route_cells=o["routeCells"], text=o["text"],
                text_source=o["textSource"], rationale=o["rationale"],
                safeguards=o["safeguards"]))
        if rows:
            record_event("SUGGESTION", self.site_id, zid,
                         f"{len(rows)} suggestion(s) for {alert.alert_id}, "
                         f"{sum(r.status == 'PROPOSED' for r in rows)} passed the safeguards",
                         rows[0].suggestion_id, when)
        return [{"_channel": "ALERTS", "type": "alert.raised", "payload": alert.wire()},
                {"_channel": "SUGGESTIONS", "type": "suggestion.created",
                 "payload": [r.wire() for r in rows]}]

    def _clear(self, alert: M.Alert, when: datetime) -> list[dict]:
        alert.status, alert.cleared_at = "CLEARED", when
        alert.save(update_fields=["status", "cleared_at"])
        self.below_since.pop(alert.zone_id, None)
        expired = list(alert.suggestions.filter(status="PROPOSED"))
        for s in expired:
            s.status = "EXPIRED"
            s.save(update_fields=["status"])
        record_event("ALERT", self.site_id, alert.zone_id,
                     f"{alert.alert_id} cleared: {self.zones[alert.zone_id]['name']} below "
                     f"{alert.threshold - C.ALERT_CLEAR_HYSTERESIS:.2f} for 30 s",
                     alert.alert_id, when)
        out = [{"_channel": "ALERTS", "type": "alert.cleared", "payload": alert.wire()}]
        if expired:
            out.append({"_channel": "SUGGESTIONS", "type": "suggestion.updated",
                        "payload": [s.wire() for s in alert.suggestions.all()]})
        return out

    # ---------------------------------------------------------------- outcomes

    def peak_risk(self, cell_ids: list[str]) -> float | None:
        """The highest risk among the observed cells, None when none of them is observed."""
        risks = [self.cells[c].risk for c in cell_ids
                 if c in self.cells and self.cells[c].state == C.OBSERVED]
        return round(max(risks), 3) if risks else None

    def start_outcome(self, suggestion: M.Suggestion, when: datetime) -> M.Outcome:
        with self.lock:
            cells = suggestion.route_cells or [suggestion.alert.cell_id]
            risk = self.peak_risk(cells)
        # nothing observed right now: start from the risk the alert recorded, never from zero
        trajectory = [] if risk is None else [{"ts": M.iso(when), "risk": risk}]
        risk = suggestion.alert.score if risk is None else risk
        return M.Outcome.objects.create(
            suggestion=suggestion, confirmed_at=when,
            window_ends_at=when + timedelta(milliseconds=C.OUTCOME_WINDOW_MS),
            affected_cells=cells, risk_at_confirm=risk, peak_risk_in_window=None,
            trajectory=trajectory)

    def _outcomes(self, now: float) -> None:
        """FR8.6: the verdict compares the highest risk read in the final two minutes of the
        window with the risk at confirm. Without a reading there it stays pending."""
        when = datetime.fromtimestamp(now / 1000, UTC)
        for o in M.Outcome.objects.filter(verdict="PENDING"):
            # a reading taken after the window (the server was off) says nothing about it
            risk = self.peak_risk(o.affected_cells) if when <= o.window_ends_at else None
            if risk is not None:
                if o.window_ends_at - when <= timedelta(milliseconds=C.OUTCOME_JUDGED_MS):
                    o.peak_risk_in_window = max(o.peak_risk_in_window or 0.0, risk)
                last = M.from_iso(o.trajectory[-1]["ts"]) if o.trajectory else o.confirmed_at
                if (when - last).total_seconds() * 1000 >= C.OUTCOME_TRAJECTORY_STEP_MS:
                    o.trajectory = o.trajectory + [{"ts": M.iso(when), "risk": risk}]
            if when >= o.window_ends_at and o.peak_risk_in_window is not None:
                delta = o.peak_risk_in_window - o.risk_at_confirm
                o.verdict = ("IMPROVED" if delta <= -C.OUTCOME_VERDICT_DELTA else "WORSENED"
                             if delta >= C.OUTCOME_VERDICT_DELTA else "UNCHANGED")
                record_event("OUTCOME", self.site_id, o.suggestion.alert.zone_id,
                             f"Outcome of {o.suggestion_id}: {o.verdict.lower()}",
                             o.suggestion_id, when)
                hub.publish("OUTCOMES", {"type": "outcome.updated", "payload": o.wire()})
            o.save()

    # ---------------------------------------------------------------- memory: history, replay

    def _record_frame(self, now: float, zones: list[dict], drones: list[dict]) -> None:
        live = [(cid, c) for cid, c in self.cells.items() if c.state != C.GAP]
        arr = np.zeros(len(live), dtype=FRAME_DTYPE)
        names = sorted(self.drones)
        for k, (cid, c) in enumerate(live):
            mask = 0
            for i, n in enumerate(names):
                if n in c.observed_by:
                    mask |= 1 << i
            arr[k] = (self.index[cid], STATE_CODES[c.state], c.density,
                      c.flow["dirDeg"] if c.flow else np.nan,
                      c.flow["speedMps"] if c.flow else np.nan,
                      c.risk if c.state == C.OBSERVED else np.nan,
                      max(0, int(now - c.capture_ms)),
                      int(now - c.dwell_start_ms) if c.dwell_start_ms is not None else 0, mask)
        self.frames.append((now, arr, zones, drones, names))

    def _frame_cells(self, now: float, arr, names) -> list[dict]:
        out = []
        ts = iso_ms(now)
        for rec in arr:
            state = STATE_NAMES[int(rec["s"])]
            observed = state == C.OBSERVED
            flow = (None if math.isnan(rec["fd"]) or state == C.STALE else
                    {"dirDeg": int(rec["fd"]), "speedMps": round(float(rec["fs"]), 3)})
            out.append({"cellId": self.ids[int(rec["i"])], "ts": ts, "observationState": state,
                        "densityPerSqM": round(float(rec["d"]), 3), "flow": flow,
                        "risk": ({"score": round(float(rec["r"]), 3),
                                  "band": C.band_of(float(rec["r"]))} if observed else None),
                        "ageMs": int(rec["age"]), "dwellMs": int(rec["dw"]),
                        "observedBy": [n for i, n in enumerate(names) if int(rec["ob"]) >> i & 1]})
        return out

    def cell_history(self, cid: str, start: float, end: float) -> list[dict]:
        idx = self.index.get(cid)
        if idx is None:
            return []
        out = []
        with self.lock:
            frames = list(self.frames)
        for ts, arr, _, _, names in frames:
            if start <= ts <= end:
                hit = arr[arr["i"] == idx]
                if len(hit):
                    out += self._frame_cells(ts, hit, names)
        return out

    def replay(self, start: float, end: float, step_ms: float) -> list[dict]:
        step = max(1000.0, float(step_ms))
        n = min(C.MAX_REPLAY_FRAMES, int((end - start) // step) + 1)
        if n <= 0:
            return []
        with self.lock:
            frames = [f for f in self.frames if start <= f[0] <= end]
        buckets: dict[int, tuple] = {}
        for f in frames:
            k = int((f[0] - start) // step)
            if 0 <= k < n and k not in buckets:
                buckets[k] = f
        out = []
        for k in range(n):
            ts = start + k * step
            f = buckets.get(k)
            if f is None:
                out.append({"ts": iso_ms(ts), "cells": [], "zones": [], "drones": []})
            else:
                out.append({"ts": iso_ms(f[0]), "cells": self._frame_cells(f[0], f[1], f[4]),
                            "zones": f[2], "drones": f[3]})
        return out

    def snapshot(self, now: float | None = None) -> dict:
        now = now or self.last_tick_ms or now_ms()
        with self.lock:
            return {"site": self.site.wire(), "grid": self.site.grid(),
                    "cells": [self.cell_wire(cid, c, now) for cid, c in self.cells.items()
                              if c.state != C.GAP],
                    "zones": list(self.zone_live.values()),
                    "drones": [self.drone_wire(d, now) for d in self.drones.values()]}

    def _persist_zones(self, now: float, zones: list[dict]) -> None:
        when = datetime.fromtimestamp(now / 1000, UTC)
        try:
            M.ZoneSample.objects.bulk_create([
                M.ZoneSample(site_id=self.site_id, zone_id=z["zoneId"], ts=when, payload=z)
                for z in zones])
        except Exception:
            logger.exception("storing zone samples failed")

    # ---------------------------------------------------------------- health

    def compute_health(self, now: float) -> dict:
        measured = int(self.latencies[-1]) if self.latencies else 0  # the newest frame
        lat = sorted(self.latencies)
        p95 = int(lat[min(len(lat) - 1, int(0.95 * len(lat)))]) if lat else 0
        tick_age = (now - self.last_tick_ms) if self.last_tick_ms else None
        db_ok = True
        try:
            M.Site.objects.filter(site_id=self.site_id).exists()
        except Exception:
            db_ok = False
        services = [
            {"name": "Message channel", "status": C.ONLINE,
             "detail": f"{hub.client_count()} client(s) connected"},
            {"name": "Database", "status": C.ONLINE if db_ok else C.OFFLINE},
            {"name": "Risk engine", "status": C.ONLINE if tick_age is not None and tick_age < 3000
             else C.DEGRADED, "detail": f"Tier 2 rule, critical density "
                                        f"{self.rule['critical_per_m2']:g} people per "
                                        "square metre"},
            {"name": "Phrasing model", "status": C.OFFLINE,
             "detail": "Not deployed. Suggestions use template text."},
        ]
        gpu = gpu_status()
        if gpu:
            services.append({"name": "GPU", "status": C.ONLINE, "detail": gpu})
        workers = []
        for d in self.drones.values():
            st = d.source.status()
            status = (C.ONLINE if d.link == C.ONLINE else C.DEGRADED if d.link == C.DEGRADED
                      else C.OFFLINE)
            w = {"name": f"Perception worker {d.drone_id}", "status": status,
                 "queueDepth": int(round(st.get("late_s") or 0))}
            workers.append(w)
        workers.append({"name": "Risk worker", "status": C.ONLINE if self.tick_errors == 0
                        else C.DEGRADED, "queueDepth": 0})
        workers.append({"name": "Suggestion worker", "status": C.ONLINE, "queueDepth": 0})
        return {"services": services,
                "latency": {"measuredMs": measured, "p95Ms": p95,
                            "budgetMs": C.LATENCY_BUDGET_MS},
                "workers": workers}


def gpu_status() -> str | None:
    import shutil
    import subprocess

    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,"
                              "utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3).stdout.strip()
        name, used, total, util = [p.strip() for p in out.splitlines()[0].split(",")]
        return f"{name}: {used} of {total} MB, {util} percent busy"
    except Exception:
        return None


def next_number(name: str, start: int) -> int:
    from django.db import transaction

    with transaction.atomic():
        row, _ = M.Counter.objects.select_for_update().get_or_create(
            name=name, defaults={"value": start})
        row.value += 1
        row.save(update_fields=["value"])
        return row.value


def record_event(kind: str, site_id: str, zone_id: str | None, summary: str, ref_id: str,
                 when: datetime | None = None) -> M.HistoryEvent:
    return M.HistoryEvent.objects.create(
        event_id=f"EV-{next_number('event', 0):06d}", ts=when or datetime.now(UTC),
        type=kind, site_id=site_id, zone_id=zone_id, summary=summary, ref_id=ref_id)


def record_audit(actor: str, action: str, target_type: str, target_id: str, previous, new):
    return M.AuditEntry.objects.create(
        entry_id=f"AU-{next_number('audit', 0):06d}", ts=datetime.now(UTC),
        actor_id=actor, action=action, target_type=target_type, target_id=target_id,
        previous_value=previous, new_value=new)


_engine: Engine | None = None
_engine_lock = threading.Lock()


def get_engine() -> Engine | None:
    return _engine


def start_engine(source_factory=None) -> Engine | None:
    """Start the engine of the seeded site once per process (seeding it first if needed)."""
    global _engine
    from . import seed, sources

    with _engine_lock:
        if _engine is not None:
            return _engine
        try:
            seed.seed()
            stopped = sources.stop_leftover_drone_streams()
            if stopped:
                logger.info("stopped %d drone stream(s) left by an earlier server", stopped)
            _engine = Engine(seed.SITE_ID, source_factory or sources.StreamSource)
        except Exception:
            logger.exception("the live engine could not start")
            return None
        _engine.start()
        atexit.register(_engine.stop)
        logger.info("live engine started for %s", seed.SITE_ID)
        return _engine
