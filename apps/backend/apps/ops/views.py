"""The SRS 3.1 REST API under ``/api/v1`` (apps/web/docs/srs.md, apps/web/src/domain/types.ts).

Every response is JSON, every timestamp ISO 8601 in UTC with milliseconds, every failure the
SRS 3.4 envelope ``{"error": {"code", "message", "field", "requestId"}}``. Role checks follow
the permission matrix of SRS 2.4 (``constants.CAPABILITIES``).
"""

from __future__ import annotations

import json
import math
import os
import statistics
from datetime import UTC, datetime, timedelta
from pathlib import Path

from django.contrib.auth.hashers import check_password, make_password
from django.core.cache import cache
from django.db import transaction
from django.http import HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt

from apps.clips.store import NotFound

from . import constants as C
from . import geometry
from . import models as M
from .auth import ApiError, public, require, session_for
from .engine import get_engine, now_ms, record_audit, record_event

CAP = C.CAPABILITIES
SETUP_ATTRS = ("EXIT", "BARRIER", "OBSTRUCTION")


def ok(data, status: int = 200) -> JsonResponse:
    return JsonResponse(data, status=status, safe=False)


def body(request) -> dict:
    try:
        data = json.loads(request.body or b"{}")
    except json.JSONDecodeError:
        raise ApiError(400, "INVALID_JSON", "The request body is not valid JSON.") from None
    if not isinstance(data, dict):
        raise ApiError(400, "INVALID_JSON", "The request body must be a JSON object.")
    return data


def method(request, *allowed: str) -> None:
    if request.method not in allowed:
        raise ApiError(405, "METHOD_NOT_ALLOWED", f"{request.method} is not allowed here.")


def when(value: str | None, field: str, default: datetime | None = None) -> datetime:
    if not value:
        if default is None:
            raise ApiError(400, "VALIDATION", f"{field} is required.", field)
        return default
    try:
        dt = M.from_iso(value)
    except ValueError:
        raise ApiError(400, "VALIDATION", f"{field} is not an ISO 8601 time.", field) from None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def ms(dt: datetime) -> float:
    return dt.timestamp() * 1000


def number(value, field: str, low: float | None = None, high: float | None = None) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ApiError(400, "VALIDATION", f"{field} must be a number.", field) from None
    if not math.isfinite(x) or (low is not None and x < low) or (high is not None and x > high):
        raise ApiError(400, "VALIDATION", f"{field} is out of range.", field)
    return x


def page_of(request, items: list) -> dict:
    try:
        page = max(1, int(request.GET.get("page", 1)))
        size = max(1, min(500, int(request.GET.get("pageSize", C.DEFAULT_PAGE_SIZE))))
    except ValueError:
        raise ApiError(400, "VALIDATION", "page and pageSize must be whole numbers.") from None
    start = (page - 1) * size
    return {"items": items[start:start + size], "total": len(items), "page": page,
            "pageSize": size}


def site_of(site_id: str) -> M.Site:
    site = M.Site.objects.filter(site_id=site_id).first()
    if site is None:
        raise ApiError(404, "NOT_FOUND", f"No site with id {site_id}.", "siteId")
    return site


def reload_engine() -> None:
    engine = get_engine()
    if engine:
        engine.load_config()


def config_event(site_id: str, summary: str, ref: str, zone_id: str | None = None) -> None:
    record_event("CONFIG_CHANGE", site_id, zone_id, summary, ref)


# ------------------------------------------------------------------ auth


# Password guessing through the public tunnel: after LOGIN_MAX_FAILS failed sign ins for one
# username from one address, or LOGIN_MAX_FAILS_IP from one address, sign in is refused for
# LOGIN_LOCK_S seconds. Counts live in the process cache (one uvicorn worker).
LOGIN_MAX_FAILS = 5
LOGIN_MAX_FAILS_IP = 20
LOGIN_LOCK_S = 15 * 60


def _login_keys(request, username: str) -> list[tuple[str, int]]:
    ip = request.META.get("REMOTE_ADDR", "")
    return [(f"login_fail:{ip}:{username.lower()}", LOGIN_MAX_FAILS),
            (f"login_fail:{ip}", LOGIN_MAX_FAILS_IP)]


@csrf_exempt
@public
def login(request):
    method(request, "POST")
    data = body(request)
    username = str(data.get("username", ""))
    keys = _login_keys(request, username)
    if any(cache.get(k, 0) >= limit for k, limit in keys):
        raise ApiError(429, "TOO_MANY_ATTEMPTS",
                       "Too many failed sign ins. Wait 15 minutes and try again.", "password")
    account = M.Account.objects.filter(username=username).first()
    # FR10.1: unknown user, wrong password and deactivated account fail the same way.
    # SENTINEL_AUTH_OFF=1: a known, active username signs in with any password. Temporary, for
    # browser checks by Claude (Ahmar, 2026.12.02); never set it for a real deployment.
    auth_off = os.environ.get("SENTINEL_AUTH_OFF") == "1"
    if (account is None or not account.active
            or not (auth_off or check_password(str(data.get("password", "")), account.password))):
        for k, _ in keys:
            if not cache.add(k, 1, LOGIN_LOCK_S):
                try:
                    cache.incr(k)
                except ValueError:  # expired between the two calls
                    cache.set(k, 1, LOGIN_LOCK_S)
        raise ApiError(401, "INVALID_CREDENTIALS", "Invalid username or password.", "password")
    cache.delete(keys[0][0])
    account.last_login_at = datetime.now(UTC)
    account.save(update_fields=["last_login_at"])
    return ok(session_for(account))


@csrf_exempt
@public
def refresh(request):
    from .auth import read_token

    method(request, "POST")
    account = read_token(str(body(request).get("refreshToken", "")), "refresh")
    return ok(session_for(account))


@csrf_exempt
@require()
def logout(request):
    method(request, "POST")
    return HttpResponse(status=204)


@require()
def me(request):
    return ok({"user": request.account.wire(), "capabilities": C.capabilities_of(
        request.account.role)})


# ------------------------------------------------------------------ sites and setup


@require(*C.READ_SITE_CONFIG)
def sites(request):
    return ok([s.wire() for s in M.Site.objects.all()])


@require(*C.READ_SITE_CONFIG)
def site_detail(request, site_id):
    return ok(site_of(site_id).wire())


@require(*CAP["VIEW_LIVE_MAP"])
def site_state(request, site_id):
    site = site_of(site_id)
    engine = get_engine()
    if engine and engine.site_id == site_id:
        return ok(engine.snapshot())
    return ok({"site": site.wire(), "grid": site.grid(), "cells": [], "zones": [], "drones": []})


@csrf_exempt
@require(*C.READ_SITE_CONFIG)
def grid(request, site_id):
    site = site_of(site_id)
    if request.method == "GET":
        return ok(site.grid())
    method(request, "PUT")
    if request.account.role not in CAP["VENUE_SETUP"]:
        raise ApiError(403, "FORBIDDEN", "Your role does not allow this.")
    data = body(request)
    size = number(data.get("cellSizeM"), "cellSizeM", 1, 100)
    if size != C.CELL_SIZE_M:
        raise ApiError(400, "VALIDATION", "This version supports 5 m cells only (SRS 2.7).",
                       "cellSizeM")
    origin = data.get("originLatLon") or {}
    previous = site.grid()
    site.origin_lat = number(origin.get("lat"), "originLatLon.lat", -90, 90)
    site.origin_lon = number(origin.get("lon"), "originLatLon.lon", -180, 180)
    site.save(update_fields=["origin_lat", "origin_lon"])
    record_audit(request.account.user_id, "PUT_GRID", "Grid", site_id, previous, site.grid())
    config_event(site_id, "Grid origin changed", site_id)
    reload_engine()
    return ok(site.grid())


@csrf_exempt
@require(*CAP["VENUE_SETUP"])
def site_plan(request, site_id):
    method(request, "PUT")
    site = site_of(site_id)
    data = body(request)
    image = str(data.get("imageDataUrl", ""))
    if image and not image.startswith("data:image/"):
        raise ApiError(400, "VALIDATION", "The plan must be an image data URL.", "imageDataUrl")
    if len(image) > 12 * 1024 * 1024:
        raise ApiError(400, "VALIDATION", "The plan image is larger than 12 MB.", "imageDataUrl")
    extent = data.get("groundExtentM") or {}
    previous = {"width": site.extent_w_m, "height": site.extent_h_m}
    site.extent_w_m = number(extent.get("width"), "groundExtentM.width", 1, 10_000)
    site.extent_h_m = number(extent.get("height"), "groundExtentM.height", 1, 10_000)
    site.plan_image_url = image
    site.save()
    record_audit(request.account.user_id, "PUT_SITE_PLAN", "Site", site_id,
                 {"groundExtentM": previous},
                 {"groundExtentM": {"width": site.extent_w_m, "height": site.extent_h_m}})
    config_event(site_id, "Site plan uploaded", site_id)
    return ok(site.wire())


def _valid_cells(site: M.Site, ids, field: str) -> list[str]:
    if not isinstance(ids, list) or not ids:
        raise ApiError(400, "VALIDATION", f"{field} must be a non empty list of cell ids.", field)
    for cid in ids:
        pos = C.parse_cell_id(str(cid))
        if pos is None or not (0 <= pos[0] < site.cols and 0 <= pos[1] < site.rows):
            raise ApiError(400, "VALIDATION", f"{cid} is not a cell of this grid.", field)
    return [str(c) for c in dict.fromkeys(ids)]


@csrf_exempt
@require(*C.READ_SITE_CONFIG)
def zones(request, site_id):
    site = site_of(site_id)
    if request.method == "GET":
        return ok([z.wire() for z in M.Zone.objects.filter(site=site)])
    method(request, "POST", "PUT")
    if request.account.role not in CAP["VENUE_SETUP"]:
        raise ApiError(403, "FORBIDDEN", "Your role does not allow this.")
    return _save_zone(request, site, body(request))


@csrf_exempt
@require(*CAP["VENUE_SETUP"])
def zone_detail(request, site_id, zone_id):
    site = site_of(site_id)
    if request.method in ("PATCH", "PUT"):
        data = body(request)
        data["zoneId"] = zone_id
        return _save_zone(request, site, data)
    method(request, "DELETE")
    with transaction.atomic():
        zone = M.Zone.objects.filter(site=site, zone_id=zone_id).first()
        if zone is None:
            raise ApiError(404, "NOT_FOUND", f"No zone with id {zone_id}.", "zoneId")
        if M.Zone.objects.filter(site=site).count() <= C.MIN_ZONES:
            raise ApiError(409, "ZONE_LIMIT_REACHED",
                           "A site supports between two and four zones.", "zones")
        zone.delete()
    record_audit(request.account.user_id, "DELETE_ZONE", "Zone", zone_id, {"existed": True},
                 {"existed": False})
    config_event(site_id, f"Zone {zone_id} deleted", zone_id)
    reload_engine()
    return HttpResponse(status=204)


def _save_zone(request, site: M.Site, data: dict):
    zone_id = str(data.get("zoneId") or "").strip()
    name = str(data.get("name") or "").strip()
    if not zone_id:
        raise ApiError(400, "VALIDATION", "zoneId is required.", "zoneId")
    if not name:
        raise ApiError(400, "VALIDATION", "The zone needs a name.", "name")
    cells = _valid_cells(site, data.get("cellIds"), "cellIds")
    risk_t = number(data.get("riskThreshold", C.DEFAULT_ALERT_THRESHOLD), "riskThreshold", 0, 1)
    dens_t = number(data.get("densityThreshold", C.DEFAULT_DENSITY_THRESHOLD),
                    "densityThreshold", 0, 20)
    with transaction.atomic():
        zone = M.Zone.objects.filter(site=site, zone_id=zone_id).first()
        if zone is None and M.Zone.objects.filter(site=site).count() >= C.MAX_ZONES:
            raise ApiError(409, "ZONE_LIMIT_REACHED",
                           "A site supports between two and four zones.", "zones")
        overlap = [z.zone_id for z in M.Zone.objects.filter(site=site).exclude(zone_id=zone_id)
                   if set(z.cell_ids) & set(cells)]
        if overlap:
            raise ApiError(409, "ZONE_OVERLAP", f"Cells already belong to {overlap[0]}.",
                           "cellIds")
        previous = zone.wire() if zone else None
        zone = zone or M.Zone(site=site, zone_id=zone_id)
        zone.name, zone.cell_ids = name, cells
        zone.risk_threshold, zone.density_threshold = risk_t, dens_t
        zone.save()
    record_audit(request.account.user_id, "SAVE_ZONE", "Zone", zone_id, previous, zone.wire())
    config_event(site.site_id, f"Zone {name} saved", zone_id, zone_id)
    reload_engine()
    return ok(zone.wire())


@csrf_exempt
@require(*CAP["VENUE_SETUP"])
def cell_attributes(request, site_id, cell_id):
    site = site_of(site_id)
    cell = M.CellAttr.objects.filter(site=site, cell_id=cell_id).first()
    if cell is None:
        raise ApiError(404, "NOT_FOUND", f"No cell with id {cell_id}.", "cellId")
    if request.method == "PATCH":
        data = body(request)
        previous = _cell_wire(site, cell)
        for key, attr in (("walkable", "walkable"), ("isExit", "is_exit"),
                          ("isBarrier", "is_barrier"), ("isObstruction", "is_obstruction")):
            if key in data:
                if not isinstance(data[key], bool):
                    raise ApiError(400, "VALIDATION", f"{key} must be true or false.", key)
                setattr(cell, attr, data[key])
        cell.save()
        record_audit(request.account.user_id, "PATCH_CELL_ATTRIBUTES", "Cell", cell_id,
                     previous, _cell_wire(site, cell))
    else:
        method(request, "GET")
    return ok(_cell_wire(site, cell))


def _cell_wire(site: M.Site, cell: M.CellAttr) -> dict:
    zone = next((z.zone_id for z in M.Zone.objects.filter(site=site)
                 if cell.cell_id in z.cell_ids), None)
    centre = geometry.cell_centre((site.origin_lat, site.origin_lon), cell.col, cell.row,
                                  site.cell_size_m)
    return cell.wire(zone, centre)


@require(*CAP["VENUE_SETUP"])
def proposals(request, site_id):
    site = site_of(site_id)
    return ok([p.wire() for p in M.SetupProposal.objects.filter(site=site)
               .order_by("proposal_id")])


@csrf_exempt
@require(*CAP["VENUE_SETUP"])
def resolve_proposal(request, site_id, proposal_id, decision):
    method(request, "POST")
    if decision not in ("accept", "reject"):
        raise ApiError(404, "NOT_FOUND", "Use accept or reject.")
    site = site_of(site_id)
    p = M.SetupProposal.objects.filter(site=site, proposal_id=proposal_id).first()
    if p is None:
        raise ApiError(404, "NOT_FOUND", f"No setup proposal with id {proposal_id}.", "id")
    data = body(request)
    attribute = data.get("correctedAttribute") or p.proposed_attribute
    if attribute not in SETUP_ATTRS:
        raise ApiError(400, "VALIDATION", "correctedAttribute must be EXIT, BARRIER or "
                                          "OBSTRUCTION.", "correctedAttribute")
    previous = p.status
    p.status = "ACCEPTED" if decision == "accept" else "REJECTED"
    p.save(update_fields=["status"])
    if p.status == "ACCEPTED":
        M.CellAttr.objects.filter(site=site, cell_id__in=p.cell_ids).update(
            is_exit=attribute == "EXIT", is_barrier=attribute == "BARRIER",
            is_obstruction=attribute == "OBSTRUCTION",
            walkable=attribute not in ("BARRIER", "OBSTRUCTION"))
    record_audit(request.account.user_id, "RESOLVE_SETUP_PROPOSAL", "SetupProposal",
                 proposal_id, {"status": previous}, {"status": p.status, "attribute": attribute})
    return ok(p.wire())


@csrf_exempt
@require(*C.READ_SITE_CONFIG)
def exits(request, site_id):
    site = site_of(site_id)
    if request.method == "GET":
        return ok([e.wire() for e in M.Exit.objects.filter(site=site)])
    method(request, "PUT")
    if request.account.role not in CAP["VENUE_SETUP"]:
        raise ApiError(403, "FORBIDDEN", "Your role does not allow this.")
    try:
        items = json.loads(request.body or b"[]")
    except json.JSONDecodeError:
        raise ApiError(400, "INVALID_JSON", "The request body is not valid JSON.") from None
    if not isinstance(items, list):
        raise ApiError(400, "VALIDATION", "Send the list of exits.")
    clean = []
    for i, e in enumerate(items):
        if not isinstance(e, dict) or not str(e.get("exitId") or "").strip():
            raise ApiError(400, "VALIDATION", f"Exit {i + 1} needs an exitId.", "exitId")
        clean.append((str(e["exitId"]).strip(), _valid_cells(site, e.get("cellIds"), "cellIds"),
                      number(e.get("capacityPerMin"), "capacityPerMin", 0, 1_000_000),
                      str(e.get("label") or e["exitId"]).strip()))
    previous = [e.wire() for e in M.Exit.objects.filter(site=site)]
    with transaction.atomic():
        M.Exit.objects.filter(site=site).delete()
        for exit_id, cells, cap, label in clean:
            M.Exit.objects.create(site=site, exit_id=exit_id, cell_ids=cells,
                                  capacity_per_min=cap, label=label)
    now = [e.wire() for e in M.Exit.objects.filter(site=site)]
    record_audit(request.account.user_id, "PUT_EXITS", "Exit", site_id, previous, now)
    config_event(site_id, "Exits changed", site_id)
    reload_engine()
    return ok(now)


def _current_thresholds(site: M.Site) -> list[dict]:
    newest: dict[str, M.ThresholdSet] = {}
    for t in M.ThresholdSet.objects.filter(site=site).order_by("version"):
        newest[t.zone_id] = t
    return [t.wire() for z, t in sorted(newest.items())]


@csrf_exempt
@require(*C.READ_SITE_CONFIG)
def thresholds(request, site_id):
    site = site_of(site_id)
    if request.method == "GET":
        return ok(_current_thresholds(site))
    method(request, "PUT")
    if request.account.role not in CAP["EDIT_THRESHOLDS"]:
        raise ApiError(403, "FORBIDDEN", "Your role does not allow this.")
    data = body(request)
    zone_id = str(data.get("zoneId") or "")
    zone = M.Zone.objects.filter(site=site, zone_id=zone_id).first()
    if zone is None:
        raise ApiError(404, "NOT_FOUND", f"No zone with id {zone_id}.", "zoneId")
    risk_t = number(data.get("riskThreshold"), "riskThreshold", 0.05, 1)
    dens_t = number(data.get("densityThreshold"), "densityThreshold", 0, 20)
    with transaction.atomic():
        last = M.ThresholdSet.objects.filter(site=site, zone_id=zone_id).order_by(
            "-version").first()
        row = M.ThresholdSet.objects.create(
            site=site, zone_id=zone_id, risk_threshold=risk_t, density_threshold=dens_t,
            version=(last.version if last else 0) + 1, changed_by=request.account.user_id,
            changed_at=datetime.now(UTC))
        zone.risk_threshold, zone.density_threshold = risk_t, dens_t
        zone.save(update_fields=["risk_threshold", "density_threshold"])
    record_audit(request.account.user_id, "UPDATE_THRESHOLDS", "ThresholdSet", zone_id,
                 last.wire() if last else None, row.wire())
    config_event(site_id, f"Thresholds of {zone.name} set to risk {risk_t:.2f}", zone_id,
                 zone_id)
    reload_engine()
    return ok(row.wire())


@csrf_exempt
@require(*C.READ_SITE_CONFIG, C.DRONE_OPERATOR)
def risk_model(request, site_id):
    """Which model drives risk: the rule (default) or the experimental models G and F."""
    site = site_of(site_id)
    if request.method == "GET":
        return ok(_risk_model_state(site))
    method(request, "PUT")
    if request.account.role not in CAP["SET_RISK_MODEL"]:
        raise ApiError(403, "FORBIDDEN", "Your role does not allow this.")
    choice = str(body(request).get("model") or "").lower()
    if choice not in ("rule", "g", "f"):
        raise ApiError(400, "VALIDATION", "model must be rule, g or f.", "model")
    if choice != "rule" and choice not in _available_models():
        raise ApiError(400, "VALIDATION", f"Model {choice.upper()} is not installed on the server.",
                       "model")
    before = site.risk_scorer
    site.risk_scorer = choice
    site.save(update_fields=["risk_scorer"])
    engine = get_engine()
    if engine:
        engine.set_risk_scorer(choice)
    record_audit(request.account.user_id, "SET_RISK_MODEL", "Site", site_id, {"model": before},
                 {"model": choice})
    config_event(site_id, f"Risk model set to {choice.upper() if choice != 'rule' else 'the rule'}",
                 site_id)
    return ok(_risk_model_state(site))


def _available_models() -> list[str]:
    from django.conf import settings as dj

    root = Path(dj.BASE_DIR).parents[1] / "ml" / "models" / "risk"
    try:
        import xgboost  # noqa: F401
    except ImportError:
        return []
    meta = root / "model_meta.json"
    if not meta.is_file():
        return []
    files = json.loads(meta.read_text()).get("files", {})
    return [k.lower() for k, v in files.items() if (root / v["weights"]).is_file()]


def _risk_model_state(site) -> dict:
    return {"active": site.risk_scorer,
            "models": [
                {"id": "rule", "name": "Rule", "experimental": False,
                 "description": "Density over the critical density. The validated default.",
                 "available": True},
                {"id": "g", "name": "Model G", "experimental": True,
                 "description": "Trained scorer on density, trend, gradient and flow.",
                 "available": "g" in _available_models()},
                {"id": "f", "name": "Model F", "experimental": True,
                 "description": "Trained forecaster on the last ticks of density and neighbours.",
                 "available": "f" in _available_models()}]}


# ------------------------------------------------------------------ live history


@require(*CAP["VIEW_HISTORY_AND_REPLAY"], C.DRONE_OPERATOR)
def zone_history(request, site_id):
    site_of(site_id)
    end = when(request.GET.get("to"), "to", datetime.now(UTC))
    start = when(request.GET.get("from"), "from", end - timedelta(hours=1))
    step_ms = number(request.GET.get("step", 1000), "step", 1, 86_400_000)
    rows = M.ZoneSample.objects.filter(site_id=site_id, ts__gte=start, ts__lte=end)
    if request.GET.get("zoneId"):
        rows = rows.filter(zone_id=request.GET["zoneId"])
    out, last = [], {}
    for r in rows.order_by("ts").iterator():
        t = ms(r.ts)
        if r.zone_id in last and t - last[r.zone_id] < step_ms - 1:
            continue
        last[r.zone_id] = t
        out.append(r.payload)
    return ok(out)


@require(*CAP["VIEW_HISTORY_AND_REPLAY"], C.DRONE_OPERATOR)
def cell_history(request, cell_id):
    end = when(request.GET.get("to"), "to", datetime.now(UTC))
    start = when(request.GET.get("from"), "from", end - timedelta(minutes=15))
    engine = get_engine()
    return ok(engine.cell_history(cell_id, ms(start), ms(end)) if engine else [])


@require(*CAP["VIEW_HISTORY_AND_REPLAY"])
def replay(request, site_id):
    site_of(site_id)
    end = when(request.GET.get("to"), "to", datetime.now(UTC))
    start = when(request.GET.get("from"), "from", end - timedelta(minutes=10))
    step = number(request.GET.get("step", 1000), "step", 1000, 3_600_000)
    engine = get_engine()
    return ok(engine.replay(ms(start), ms(end), step) if engine else [])


# ------------------------------------------------------------------ drones


def _drone_or_404(drone_id: str):
    engine = get_engine()
    if engine is None or drone_id not in engine.drones:
        raise ApiError(404, "NOT_FOUND", f"No drone with id {drone_id}.", "droneId")
    return engine


@require(*CAP["VIEW_PER_DRONE_AND_TELEMETRY"])
def drones(request, site_id):
    site_of(site_id)
    engine = get_engine()
    if engine is None:
        return ok([])
    t = now_ms()
    with engine.lock:
        return ok([engine.drone_wire(d, t, full=True) for d in engine.drones.values()])


@require(*CAP["VIEW_PER_DRONE_AND_TELEMETRY"])
def drone_detail(request, drone_id):
    engine = _drone_or_404(drone_id)
    with engine.lock:
        return ok(engine.drone_wire(engine.drones[drone_id], now_ms(), full=True))


@csrf_exempt
@require(*CAP["ASSIGN_DRONE"])
def drone_assignment(request, drone_id):
    method(request, "PATCH", "PUT", "POST")
    engine = _drone_or_404(drone_id)
    zone_id = str(body(request).get("zoneId") or "")
    if zone_id not in engine.zones:
        raise ApiError(404, "NOT_FOUND", f"No zone with id {zone_id}.", "zoneId")
    previous = engine.drones[drone_id].assigned_zone_id
    out = engine.assign(drone_id, zone_id, now_ms())
    record_audit(request.account.user_id, "REASSIGN_DRONE", "Drone", drone_id,
                 {"assignedZoneId": previous}, {"assignedZoneId": zone_id})
    return ok(out)


@require(*CAP["ASSIGN_DRONE"])
def footage(request):
    """The footage library on this PC: clips with a video, to give a drone as its source."""
    from . import footage as F

    method(request, "GET")
    return ok(F.library())


@require()
def footage_video(request, clip_id):
    """A small preview video of a library clip, with byte ranges, for any signed in role: the
    drone page plays the footage its drone replays. Demo clips are not in the library, so they
    are not served."""
    from apps.clips.views import serve_file

    from . import footage as F

    method(request, "GET")
    try:
        F.find(clip_id)
        path = F.preview_path(clip_id)
    except NotFound as e:
        raise ApiError(404, "NOT_FOUND", str(e), "clipId") from None
    return serve_file(request, path)


@csrf_exempt
@require(*CAP["ASSIGN_DRONE"])
def drone_source(request, drone_id):
    """Set the footage a drone replays: ``{"clipId"}`` of a library clip, ``{"reset": true}`` to
    clear it (the drone then has no source and no zone), or a multipart ``file`` (a video, with
    optional ``name``, ``altitude_m`` and ``fov_deg``) that is added to the library first."""
    from . import footage as F

    method(request, "POST", "PUT", "PATCH")
    engine = _drone_or_404(drone_id)
    previous = engine.drones[drone_id].clip_id
    camera = None
    if request.FILES:
        entry = _ingest_upload(request)
        clip_id, camera = entry["clipId"], entry["camera"]
    else:
        data = body(request)
        if data.get("reset"):
            clip_id, camera = "", None  # back to no footage: the drone and its zone are cleared
        else:
            clip_id = str(data.get("clipId") or "")
            if not clip_id:
                raise ApiError(400, "VALIDATION", "Give clipId, reset or a video file.", "clipId")
            try:
                camera = F.find(clip_id)["camera"]
            except NotFound:
                raise ApiError(404, "NOT_FOUND", f"No footage with id {clip_id}.",
                               "clipId") from None
    out = engine.set_source(drone_id, clip_id, camera, now_ms())
    record_audit(request.account.user_id, "SET_DRONE_SOURCE", "Drone", drone_id,
                 {"clipId": previous}, {"clipId": clip_id})
    return ok(out)


def _ingest_upload(request) -> dict:
    """Turn the uploaded video into a library clip; ApiError for anything unusable."""
    import tempfile
    from pathlib import Path

    from django.conf import settings

    from apps.pipeline.camera import camera_from_form
    from apps.pipeline.ingest import ingest_clip
    from apps.pipeline.runner import RunError
    from apps.pipeline.views import NAME_LENGTH, VIDEO_SUFFIXES, clip_id_for

    from . import footage as F

    limit = settings.MAX_UPLOAD_MB * 1024 * 1024
    if int(request.META.get("CONTENT_LENGTH") or 0) > limit:
        raise ApiError(413, "TOO_LARGE",
                       f"The video is over the {settings.MAX_UPLOAD_MB} MB limit.", "file")
    upload = request.FILES.get("file")
    if upload is None:
        raise ApiError(400, "VALIDATION", "Send the video as the form field 'file'.", "file")
    suffix = Path(upload.name).suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise ApiError(400, "VALIDATION", f"Not a video file ({suffix or 'no extension'}); use "
                       f"{', '.join(sorted(VIDEO_SUFFIXES))}.", "file")
    try:
        camera = camera_from_form(request.POST)
    except ValueError as e:
        raise ApiError(400, "VALIDATION", f"Camera: {e}", "camera") from None
    name = (request.POST.get("name") or "").strip()[:NAME_LENGTH] or upload.name[:NAME_LENGTH]
    root = F.store().root
    root.mkdir(parents=True, exist_ok=True)
    clip_id = clip_id_for(root, upload.name)
    with tempfile.TemporaryDirectory(dir=root, prefix=".upload.") as tmp:
        source = Path(tmp) / f"video{suffix}"
        with source.open("wb") as f:
            for chunk in upload.chunks():
                f.write(chunk)
        try:
            clip = ingest_clip(root, source, clip_id, name=name, camera=camera)
        except RunError as e:
            raise ApiError(400, "VALIDATION", f"Could not read the video: {e}", "file") from None
    if clip["n_frames"] / (clip["fps"] or 1) > F.MAX_DURATION_S:
        import shutil
        shutil.rmtree(root / clip_id, ignore_errors=True)
        raise ApiError(400, "VALIDATION", f"The video is longer than {F.MAX_DURATION_S / 60:.0f} "
                       "minutes.", "file")
    if not camera:  # no stated altitude: measure the ground scale for risk (0035 section 11)
        from apps.clips.store import ClipStore
        from apps.pipeline.runner import ensure_ground_scale

        ensure_ground_scale(ClipStore(root), clip_id, settings.PIPELINE_DEVICE)
    return F.find(clip_id)


# ------------------------------------------------------------------ alerts and suggestions


@require(*CAP["VIEW_ALERTS_AND_ATTRIBUTION"])
def alerts(request):
    q = M.Alert.objects.all()
    g = request.GET
    for key, field in (("siteId", "site_id"), ("zoneId", "zone_id"), ("cellId", "cell_id"),
                       ("band", "band"), ("status", "status"), ("actorId", "acknowledged_by")):
        if g.get(key):
            q = q.filter(**{field: g[key]})
    if g.get("from"):
        q = q.filter(raised_at__gte=when(g["from"], "from"))
    if g.get("to"):
        q = q.filter(raised_at__lte=when(g["to"], "to"))
    if g.get("q"):
        text = g["q"].strip()
        q = q.filter(alert_id__icontains=text) | q.filter(cell_id__icontains=text)
    return ok(page_of(request, [a.wire() for a in q.order_by("-raised_at")]))


def _alert(alert_id: str) -> M.Alert:
    alert = M.Alert.objects.filter(alert_id=alert_id).first()
    if alert is None:
        raise ApiError(404, "NOT_FOUND", f"No alert with id {alert_id}.", "alertId")
    return alert


@require(*CAP["VIEW_ALERTS_AND_ATTRIBUTION"])
def alert_detail(request, alert_id):
    return ok(_alert(alert_id).wire())


@csrf_exempt
@require(*CAP["ACKNOWLEDGE_ALERT"])
def acknowledge(request, alert_id):
    from .hub import hub

    method(request, "POST")
    alert = _alert(alert_id)
    if alert.status != "OPEN":
        raise ApiError(409, "INVALID_STATE", "Only an open alert can be acknowledged.", "status")
    alert.status = "ACKNOWLEDGED"
    alert.acknowledged_by = request.account.user_id
    alert.acknowledged_at = datetime.now(UTC)
    alert.save()
    record_audit(request.account.user_id, "ACKNOWLEDGE_ALERT", "Alert", alert_id,
                 {"status": "OPEN"}, {"status": "ACKNOWLEDGED"})
    hub.publish("ALERTS", {"type": "alert.updated", "payload": alert.wire()})
    return ok(alert.wire())


@require(*CAP["VIEW_SUGGESTIONS"])
def alert_suggestions(request, alert_id):
    return ok([s.wire() for s in _alert(alert_id).suggestions.all()])


def _suggestion(suggestion_id: str) -> M.Suggestion:
    s = M.Suggestion.objects.filter(suggestion_id=suggestion_id).select_related("alert").first()
    if s is None:
        raise ApiError(404, "NOT_FOUND", f"No suggestion with id {suggestion_id}.",
                       "suggestionId")
    return s


@require(*CAP["VIEW_SUGGESTIONS"])
def suggestions(request):
    g = request.GET
    q = M.Suggestion.objects.select_related("alert").all()
    for key, field in (("siteId", "alert__site_id"), ("zoneId", "alert__zone_id"),
                       ("status", "status"), ("action", "action"), ("textSource", "text_source")):
        if g.get(key):
            q = q.filter(**{field: g[key]})
    if g.get("from"):
        q = q.filter(alert__raised_at__gte=when(g["from"], "from"))
    if g.get("to"):
        q = q.filter(alert__raised_at__lte=when(g["to"], "to"))
    items = []
    verdicts = dict(M.Outcome.objects.values_list("suggestion_id", "verdict"))
    for s in q.order_by("-alert__raised_at", "rank"):
        if g.get("actorId") and g["actorId"] not in (s.confirmed_by, s.dismissed_by):
            continue
        items.append({**s.wire(), "outcomeVerdict": verdicts.get(s.suggestion_id)})
    return ok(page_of(request, items))


@require(*CAP["VIEW_SUGGESTIONS"])
def suggestion_detail(request, suggestion_id):
    return ok(_suggestion(suggestion_id).wire())


@csrf_exempt
@require(*CAP["CONFIRM_OR_DISMISS_SUGGESTION"])
def decide(request, suggestion_id, decision):
    from .hub import hub

    method(request, "POST")
    s = _suggestion(suggestion_id)
    if s.status != "PROPOSED":
        raise ApiError(409, "INVALID_STATE",
                       f"Only a proposed suggestion can be {decision}ed.", "status")
    reason = ""
    if decision == "dismiss":  # optional, kept in the audit log and the history (FR7.8)
        reason = str(body(request).get("reason") or "").strip()[:500]
    now = datetime.now(UTC)
    user = request.account.user_id
    if decision == "confirm":
        s.status, s.confirmed_by, s.confirmed_at = "CONFIRMED", user, now
    else:
        s.status, s.dismissed_by, s.dismissed_at = "DISMISSED", user, now
    s.save()
    if decision == "confirm":
        engine = get_engine()
        if engine:
            engine.start_outcome(s, now)
        else:
            M.Outcome.objects.create(
                suggestion=s, confirmed_at=now,
                window_ends_at=now + timedelta(milliseconds=C.OUTCOME_WINDOW_MS),
                affected_cells=s.route_cells, risk_at_confirm=s.alert.score,
                peak_risk_in_window=None, trajectory=[])
    action = "CONFIRM_SUGGESTION" if decision == "confirm" else "DISMISS_SUGGESTION"
    record_audit(user, action, "SuggestionOption", suggestion_id, {"status": "PROPOSED"},
                 {"status": s.status, **({"reason": reason} if reason else {})})
    summary = f"{suggestion_id} {s.status.lower()} by {user}: {s.text}"
    if reason:
        summary += f" Reason: {reason}"
    record_event("SUGGESTION", s.alert.site_id, s.alert.zone_id, summary, suggestion_id, now)
    hub.publish("SUGGESTIONS", {"type": "suggestion.updated",
                                "payload": [x.wire() for x in s.alert.suggestions.all()]})
    return ok(s.wire())


@require(*CAP["VIEW_SUGGESTIONS"])
def outcome(request, suggestion_id):
    o = M.Outcome.objects.filter(suggestion_id=suggestion_id).first()
    if o is None:
        raise ApiError(404, "NOT_FOUND", f"No outcome for suggestion {suggestion_id}.",
                       "suggestionId")
    return ok(o.wire())


# ------------------------------------------------------------------ history and analytics


@require(*CAP["VIEW_HISTORY_AND_REPLAY"])
def history(request):
    g = request.GET
    q = M.HistoryEvent.objects.all()
    for key, field in (("siteId", "site_id"), ("zoneId", "zone_id"), ("type", "type")):
        if g.get(key):
            q = q.filter(**{field: g[key]})
    if g.get("from"):
        q = q.filter(ts__gte=when(g["from"], "from"))
    if g.get("to"):
        q = q.filter(ts__lte=when(g["to"], "to"))
    if g.get("q"):
        text = g["q"].strip()
        q = q.filter(summary__icontains=text) | q.filter(ref_id__icontains=text)
    return ok(page_of(request, [e.wire() for e in q.order_by("-ts")]))


def _p95(values: list[float]) -> float:
    s = sorted(values)
    return s[max(0, min(len(s) - 1, math.ceil(0.95 * len(s)) - 1))]


@require(*CAP["VIEW_REPORTING_AND_ANALYTICS"])
def analytics(request, site_id):
    site = site_of(site_id)
    end = when(request.GET.get("to"), "to", datetime.now(UTC))
    start = when(request.GET.get("from"), "from", end - timedelta(days=1))
    alerts_in = list(M.Alert.objects.filter(site=site, raised_at__gte=start, raised_at__lte=end))
    by_zone = []
    for z in M.Zone.objects.filter(site=site):
        samples = M.ZoneSample.objects.filter(site_id=site_id, zone_id=z.zone_id,
                                              ts__gte=start, ts__lte=end)
        total = samples.count()
        observed = sum(1 for p in samples.values_list("payload", flat=True)
                       if p.get("risk") is not None) if total else 0
        share = round(observed / total, 2) if total else 0.0
        by_zone.append({"zoneId": z.zone_id, "observedShareOfRange": share,
                        "count": (sum(a.zone_id == z.zone_id for a in alerts_in)
                                  if share > 0 else None)})
    response = None
    if alerts_in:
        acked = [a for a in alerts_in if a.acknowledged_at]
        deltas = [ms(a.acknowledged_at) - ms(a.raised_at) for a in acked]
        response = {"raised": len(alerts_in), "acknowledged": len(acked),
                    "medianMs": round(statistics.median(deltas)) if deltas else None,
                    "p95Ms": round(_p95(deltas)) if deltas else None}
    sugg = list(M.Suggestion.objects.filter(alert__in=alerts_in))
    rate = None
    if sugg:
        rate = {"issued": len(sugg), "confirmed": sum(s.status == "CONFIRMED" for s in sugg),
                "dismissed": sum(s.status == "DISMISSED" for s in sugg),
                "expired": sum(s.status == "EXPIRED" for s in sugg)}
    confirmed = [s.suggestion_id for s in sugg if s.status == "CONFIRMED"]
    verdicts = None
    if confirmed:
        verdicts = {"PENDING": 0, "IMPROVED": 0, "UNCHANGED": 0, "WORSENED": 0}
        for v in M.Outcome.objects.filter(suggestion_id__in=confirmed).values_list("verdict",
                                                                                  flat=True):
            verdicts[v] += 1
    return ok({"siteId": site_id, "from": M.iso(start), "to": M.iso(end),
               "alertsByZone": by_zone, "responseTime": response, "acknowledgementRate": rate,
               "verdicts": verdicts})


def health(request):
    """Without a token: the liveness probe ``{"status": "ok"}`` (no system detail). With one:
    the SRS system health, for the roles allowed to see it."""
    if not request.headers.get("Authorization"):
        return ok({"status": "ok"})
    return _system_health(request)


@require()
def _system_health(request):
    """Every signed in role sees the end to end latency (the top bar shows whether the picture
    is current); services and workers only the roles of SRS 2.4."""
    full = request.account.role in CAP["VIEW_SYSTEM_HEALTH"]
    data = _health_data()
    return ok(data if full else {"services": [], "workers": [], "latency": data["latency"]})


def _health_data() -> dict:
    engine = get_engine()
    if engine is None:
        return {"services": [{"name": "Risk engine", "status": C.OFFLINE,
                              "detail": "The live engine is not running (SENTINEL_ENGINE=1)."}],
                "latency": {"measuredMs": 0, "p95Ms": 0, "budgetMs": C.LATENCY_BUDGET_MS},
                "workers": []}
    return engine.health or engine.compute_health(now_ms())


# ------------------------------------------------------------------ accounts and audit


@csrf_exempt
@require(*CAP["MANAGE_ACCOUNTS"])
def users(request):
    if request.method == "GET":
        return ok([a.wire() for a in M.Account.objects.order_by("username")])
    method(request, "POST")
    return _save_user(request, body(request), None)


@csrf_exempt
@require(*CAP["MANAGE_ACCOUNTS"])
def user_detail(request, user_id):
    account = M.Account.objects.filter(user_id=user_id).first()
    if account is None:
        raise ApiError(404, "NOT_FOUND", f"No user with id {user_id}.", "userId")
    if request.method in ("PATCH", "PUT"):
        return _save_user(request, body(request), account)
    method(request, "DELETE")
    if account.user_id == request.account.user_id:
        raise ApiError(409, "INVALID_STATE", "You cannot deactivate your own account.", "userId")
    account.active = False
    account.save(update_fields=["active"])
    record_audit(request.account.user_id, "DEACTIVATE_USER", "User", user_id, {"active": True},
                 {"active": False})
    return ok(account.wire())


def _save_user(request, data: dict, account: M.Account | None):
    username = str(data.get("username") or "").strip()
    role = data.get("role")
    password = data.get("password")
    if not username:
        raise ApiError(400, "VALIDATION", "A username is required.", "username")
    if role not in C.ROLES:
        raise ApiError(400, "VALIDATION", "Choose one of the four roles.", "role")
    if account is None and data.get("userId"):
        account = M.Account.objects.filter(user_id=data["userId"]).first()
    clash = M.Account.objects.filter(username=username)
    if account is not None:
        clash = clash.exclude(user_id=account.user_id)
    if clash.exists():
        raise ApiError(409, "USERNAME_TAKEN", "That username is taken.", "username")
    if password is not None and len(str(password)) < 8:
        raise ApiError(400, "VALIDATION", "A password needs at least 8 characters.", "password")
    if account is None and not password:
        raise ApiError(400, "VALIDATION", "A new account needs a password.", "password")
    previous = account.wire() if account else None
    if account is None:
        account = M.Account(user_id=str(data.get("userId") or username), active=True,
                            created_at=datetime.now(UTC))
    account.username, account.role = username, role
    if password:
        account.password = make_password(str(password))
    account.save()
    record_audit(request.account.user_id, "SAVE_USER", "User", account.user_id, previous,
                 account.wire())
    return ok(account.wire())


@require(*CAP["VIEW_ROLES_REFERENCE"])
def roles(request):
    return ok([{"role": r, "capabilities": C.capabilities_of(r)} for r in C.ROLES])


@require(*CAP["VIEW_AUDIT_LOG"])
def audit_log(request):
    g = request.GET
    q = M.AuditEntry.objects.all()
    for key, field in (("actorId", "actor_id"), ("action", "action"),
                       ("targetType", "target_type")):
        if g.get(key):
            q = q.filter(**{field: g[key]})
    if g.get("from"):
        q = q.filter(ts__gte=when(g["from"], "from"))
    if g.get("to"):
        q = q.filter(ts__lte=when(g["to"], "to"))
    if g.get("q"):
        text = g["q"].strip()
        q = q.filter(target_id__icontains=text) | q.filter(action__icontains=text)
    return ok(page_of(request, [a.wire() for a in q.order_by("-ts")]))
