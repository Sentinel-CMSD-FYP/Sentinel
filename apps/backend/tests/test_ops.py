"""The site map backend (apps.ops): fusion and the honesty rules, alerts, suggestions, the REST
API with its role checks, and the WebSocket."""

import json
from datetime import UTC, datetime

import pytest

from apps.ops import constants as C
from apps.ops import engine as E
from apps.ops import geometry, ranker, seed
from apps.ops import models as M
from apps.ops.sources import FakeSource

pytestmark = pytest.mark.django_db(transaction=True)

DENS_HEADER = {"layer": "density", "type": "grid", "frame_size": [1920, 1080],
               "grid": {"rows": 9, "cols": 16}, "units": "people_per_cell"}
RISK_HEADER = {"layer": "risk", "type": "grid", "frame_size": [1920, 1080],
               "grid": {"rows": 9, "cols": 16}, "units": "risk_0_1", "window": 10}
FLOW_HEADER = {"layer": "flow", "type": "grid", "frame_size": [1920, 1080],
               "grid": {"rows": 6, "cols": 10}, "units": "m_per_s"}


def grid(value, rows=9, cols=16):
    return [[value] * cols for _ in range(rows)]


def rect(col_min, col_max, row_min, row_max):
    return [C.cell_id(c, r) for r in range(row_min, row_max + 1)
            for c in range(col_min, col_max + 1)]


TEST_ZONES = [
    ("zone-a", "Test zone A", rect(0, 29, 20, 39) + rect(40, 49, 20, 39)),
    ("zone-b", "Test zone B", rect(30, 59, 0, 19) + rect(30, 39, 20, 39)),
    ("zone-c", "Test zone C", rect(0, 29, 0, 19)),
]
TEST_EXITS = [("E1", rect(0, 7, 39, 39), 1200, "Exit W1"),
              ("E2", rect(54, 59, 0, 0), 900, "Exit E2")]
TEST_DRONES = {"D-01": "zone-b", "D-02": "zone-a", "D-03": "zone-c", "D-04": "zone-a"}


def install_test_venue(site):
    """A fixed three zone venue with two exits and the four drones placed on it, for the tests
    that need a configured site. The product seed has none of this (decision 0036): a zone is
    derived from running footage."""
    now = datetime.now(UTC)
    for zone_id, name, cells in TEST_ZONES:
        M.Zone.objects.create(site=site, zone_id=zone_id, name=name, cell_ids=cells)
        M.ThresholdSet.objects.create(
            site=site, zone_id=zone_id, risk_threshold=C.DEFAULT_ALERT_THRESHOLD,
            density_threshold=C.DEFAULT_DENSITY_THRESHOLD, version=1, changed_by="system",
            changed_at=now)
    exit_cells = set()
    for exit_id, cells, capacity, label in TEST_EXITS:
        M.Exit.objects.create(site=site, exit_id=exit_id, cell_ids=cells,
                              capacity_per_min=capacity, label=label)
        exit_cells.update(cells)
    M.CellAttr.objects.filter(site=site, cell_id__in=exit_cells).update(is_exit=True)
    zone_cells = {z: cells for z, _, cells in TEST_ZONES}
    for drone_id, zone_id in TEST_DRONES.items():
        cols, rows = geometry.footprint_size(M.Drone.objects.get(drone_id=drone_id).altitude_m,
                                             M.Drone.objects.get(drone_id=drone_id).hfov_deg)
        cx, cy = geometry.zone_centre(zone_cells[zone_id])
        if drone_id == "D-04":
            cx, cy = geometry.zone_centre(rect(40, 49, 20, 39))
        fp = geometry.footprint_at(cx, cy, cols, rows)
        M.Drone.objects.filter(drone_id=drone_id).update(
            assigned_zone_id=zone_id, anchor_col=fp.col0, anchor_row=fp.row0,
            source_clip="real0" + drone_id[-1])


@pytest.fixture
def site():
    site = seed.seed(reset=True)
    install_test_venue(site)
    return site


@pytest.fixture
def engine(site):
    sources = {}

    def factory(drone_id, clip, camera):
        sources[drone_id] = FakeSource()
        return sources[drone_id]

    eng = E.Engine(seed.SITE_ID, factory, persist=True)
    eng.fake = sources
    E._engine = eng
    yield eng
    E._engine = None


def feed(eng, drone_id, t_s, people_per_cell=5.0, risk=None, valid_risk=True, flow=None):
    src = eng.fake[drone_id]
    src.put("density", {"valid": grid(1), "density": grid(people_per_cell)}, t_s, DENS_HEADER)
    if risk is not None:
        src.put("risk", {"valid": grid(1 if valid_risk else 0), "risk": grid(risk)}, t_s,
                RISK_HEADER)
    if flow is not None:
        u, v = flow
        src.put("flow", {"valid": grid(1, 6, 10), "u": grid(u, 6, 10), "v": grid(v, 6, 10)},
                t_s, FLOW_HEADER)


def run(eng, seconds, start_s=1_000_000.0, **kw):
    out = None
    for k in range(seconds):
        t = start_s + k
        for d in eng.drones:
            feed(eng, d, t, **kw)
        out = eng.tick(t * 1000 + 100)
    return out


def states(batch):
    from collections import Counter
    return Counter(c["observationState"] for c in batch)


def test_seed_holds_no_venue_data():
    """Decision 0036: the seed is a neutral grid, four idle drones and accounts."""
    site = seed.seed(reset=True)
    assert site.name == "Sentinel site" and (site.origin_lat, site.origin_lon) == (0.0, 0.0)
    assert not M.Zone.objects.exists() and not M.Exit.objects.exists()
    assert not M.Alert.objects.exists() and not M.ThresholdSet.objects.exists()
    assert M.CellAttr.objects.filter(site=site).count() == 2400
    assert not M.CellAttr.objects.filter(site=site, is_exit=True).exists()
    assert M.Drone.objects.count() == 4
    assert all(d.source_clip == "" and d.assigned_zone_id is None for d in M.Drone.objects.all())


def test_a_legacy_venue_is_replaced_and_accounts_are_kept():
    site = seed.seed(reset=True)
    site.name = "Mina, Jamarat Bridge"
    site.save()
    M.Zone.objects.create(site=site, zone_id="zone-a", name="x", cell_ids=["c-0-0"])
    again = seed.seed()
    assert again.name == "Sentinel site" and not M.Zone.objects.exists()
    assert M.Account.objects.filter(user_id="a.rahman").exists()
    account = M.Account.objects.get(user_id="a.rahman")
    account.password = "kept"
    account.save()
    site = M.Site.objects.get()
    site.name = "Mina, Jamarat Bridge"
    site.save()
    seed.seed()
    assert M.Account.objects.get(user_id="a.rahman").password == "kept"


def test_a_zone_is_derived_from_the_footage_and_cleared_on_reset():
    site = seed.seed(reset=True)
    eng = E.Engine(seed.SITE_ID, lambda drone_id, clip, camera: FakeSource(), persist=True)
    assert eng.zones == {}
    out = eng.set_source("D-01", "real01", None, 1_000_000.0)
    assert out["assignedZoneId"] == "zone-d-01" and out["sourceClipId"] == "real01"
    assert set(eng.zones) == {"zone-d-01"}
    d = eng.drones["D-01"]
    assert d.state == C.OBSERVE and eng.zones["zone-d-01"]["cellIds"] == d.footprint.cells()
    eng.set_source("D-02", "real02", None, 1_000_000.0)
    first = set(eng.zones["zone-d-01"]["cellIds"])
    assert not first & set(eng.zones["zone-d-02"]["cellIds"])
    out = eng.set_source("D-01", "", None, 1_000_001.0)
    assert out["assignedZoneId"] is None and out["sourceClipId"] == ""
    assert set(eng.zones) == {"zone-d-02"} and eng.drones["D-01"].footprint is None
    assert M.Drone.objects.get(drone_id="D-01").source_clip == ""
    eng.tick(1_000_002_000.0)  # an idle drone and one running drone tick without error
    assert site.name
    # the seed camera makes every 120 px zone of the frame one 5 m cell
    d = M.Drone.objects.first()
    assert geometry.footprint_size(d.altitude_m, d.hfov_deg) == (16, 9)


def test_footprint_maps_image_top_to_north():
    fp = geometry.Footprint(10, 20, 16, 9)
    assert fp.frame_cell(10, 28, (9, 16)) == (0, 0)  # north west cell = image top left
    assert fp.frame_cell(25, 20, (9, 16)) == (8, 15)  # south east = image bottom right
    assert len(fp.cells()) == 144


def test_cells_need_thirty_seconds_of_dwell_before_a_score(engine):
    out = run(engine, 5, risk=0.2)
    s = states(out["cells"])
    cells = sum(len(d.footprint.cells()) for d in engine.drones.values())
    assert s[C.OBSERVED] == 0 and s[C.NOT_ENOUGH_DWELL] == cells - overlap(engine)
    out = run(engine, 32, start_s=1_000_005.0, risk=0.2)
    assert states(out["cells"])[C.OBSERVED] > 0
    cell = next(c for c in out["cells"] if c["observationState"] == C.OBSERVED)
    assert cell["risk"] == {"score": 0.2, "band": "NORMAL"}
    assert cell["densityPerSqM"] == pytest.approx(5.0 / 25, abs=1e-3)
    assert cell["dwellMs"] >= C.DWELL_GATE_MS


def overlap(eng):
    seen = [c for d in eng.drones.values() if d.footprint for c in d.footprint.cells()]
    return len(seen) - len(set(seen))


def test_no_risk_from_the_model_means_not_enough_dwell(engine):
    out = run(engine, 40, risk=0.5, valid_risk=False)
    assert states(out["cells"])[C.OBSERVED] == 0


def test_a_cell_goes_stale_then_gap_when_its_drone_stops(engine):
    run(engine, 3, risk=0.1)
    t0 = 1_000_003.0
    for d in engine.fake.values():
        d.samples.clear()
    out = engine.tick((t0 + 3) * 1000)
    stale = [c for c in out["cells"] if c["observationState"] == C.STALE]
    assert stale and all(c["risk"] is None and c["flow"] is None and c["ageMs"] > 2000
                         for c in stale)
    assert all(c["densityPerSqM"] is not None for c in stale)
    out = engine.tick((t0 + 12) * 1000)
    assert states(out["cells"])[C.GAP] > 0
    assert engine.snapshot()["cells"] == []


def test_old_samples_are_not_used(engine):
    for d in engine.drones:
        feed(engine, d, 1_000_000.0, risk=0.3)
    out = engine.tick(1_000_000_000 + 5000)  # 5 s after capture: over the latency budget
    assert out["cells"] == []
    assert {d["link"] for d in out["drones"]} == {C.DEGRADED}


def test_flow_becomes_a_compass_direction(engine):
    out = run(engine, 2, risk=0.1, flow=(0.0, -1.0))  # image up = north
    cell = out["cells"][0]
    assert cell["flow"] == {"dirDeg": 0, "speedMps": 1.0}
    out = run(engine, 1, start_s=1_000_002.0, risk=0.1, flow=(1.0, 0.0))
    assert out["cells"][0]["flow"]["dirDeg"] == 90


def test_zone_risk_is_the_peak_of_its_observed_cells_and_coverage_adds_up(engine):
    out = run(engine, 35, risk=0.3)
    for z in out["zones"]:
        cov = z["coverage"]
        assert sum(cov[k] for k in ("observed", "notEnoughDwell", "stale", "gap")) == cov["total"]
    zb = next(z for z in out["zones"] if z["zoneId"] == "zone-b")
    assert zb["risk"]["score"] == 0.3 and zb["peakCellId"]


def test_alert_raises_with_attribution_and_suggestions_then_clears(engine):
    out = run(engine, 35, risk=0.8, people_per_cell=60.0)
    alerts = M.Alert.objects.all()
    assert {a.zone_id for a in alerts} == {"zone-a", "zone-b", "zone-c"}
    a = alerts.get(zone_id="zone-b")
    assert a.status == "OPEN" and a.band == "ELEVATED" and a.threshold == 0.7
    assert [x["feature"] for x in a.attribution][0] == "density"
    assert a.attribution[0]["value"] == pytest.approx(60 / 25, abs=1e-3)
    sugg = list(a.suggestions.all())
    assert 1 <= len(sugg) <= 3 and [s.rank for s in sugg] == list(range(1, len(sugg) + 1))
    assert all(s.text_source == "TEMPLATE" for s in sugg)
    divert = [s for s in sugg if s.action == "DIVERT"]
    if divert:  # its route crosses unobserved ground, so the safeguards reject it
        assert divert[0].status == "REJECTED"
        assert any(not g["passed"] and g["reason"] for g in divert[0].safeguards)
    kinds = [e["type"] for e in out["events"]]
    assert "alert.raised" in kinds or M.Alert.objects.count() == 3
    assert M.HistoryEvent.objects.filter(type="ALERT").count() == 3

    run(engine, 5, start_s=1_000_035.0, risk=0.2)  # below 0.65 but not yet for 30 s
    assert M.Alert.objects.filter(status="CLEARED").count() == 0
    run(engine, 30, start_s=1_000_040.0, risk=0.2)
    assert M.Alert.objects.filter(status="CLEARED").count() == 3
    assert not M.Suggestion.objects.filter(status="PROPOSED").exists()


def test_ranker_rejects_a_route_through_unknown_or_hot_cells():
    alert = {"cellId": C.cell_id(5, 30), "threshold": 0.7, "score": 0.8}
    zone = {"name": "Zone A"}
    exits = [{"exitId": "E1", "cellIds": [C.cell_id(0, 39)], "capacityPerMin": 100,
              "label": "Exit 1"}]

    def hot(cid):
        return ranker.CellView(C.OBSERVED, 0.75, 1.0, 0.5)

    opts = ranker.rank(alert, zone, exits, hot)
    d = next(o for o in opts if o["action"] == "DIVERT")
    assert d["status"] == "REJECTED"
    assert {g["check"] for g in d["safeguards"] if not g["passed"]} >= {"OVER_THRESHOLD_CELL"}

    def calm(cid):
        return ranker.CellView(C.OBSERVED, 0.1, 0.5, 0.2)

    opts = ranker.rank(alert, zone, exits, calm)
    assert opts[0]["action"] == "DIVERT" and opts[0]["status"] == "PROPOSED"


def test_assigning_a_drone_flies_it_with_no_data_on_the_way(engine):
    run(engine, 2, risk=0.1)
    out = engine.assign("D-03", "zone-a", 1_000_002_000.0)
    assert out["state"] == C.TRANSIT and out["footprintCells"] == []
    d = engine.drones["D-03"]
    assert d.target is not None
    out = run(engine, 1, start_s=1_000_002.5, risk=0.1)
    assert next(x for x in out["drones"] if x["droneId"] == "D-03")["state"] == C.TRANSIT
    out = run(engine, 40, start_s=1_000_010.0, risk=0.1)
    d3 = next(x for x in out["drones"] if x["droneId"] == "D-03")
    assert d3["state"] == C.OBSERVE and d3["footprintCells"]
    assert M.Drone.objects.get(drone_id="D-03").assigned_zone_id == "zone-a"


def test_replay_and_cell_history_come_from_the_last_hour(engine):
    run(engine, 5, risk=0.1)
    cid = engine.drones["D-01"].footprint.cells()[0]
    hist = engine.cell_history(cid, 1_000_000_000, 1_000_010_000)
    assert len(hist) == 5 and all(h["cellId"] == cid for h in hist)
    frames = engine.replay(1_000_000_000, 1_000_004_999, 1000)
    assert len(frames) == 5 and frames[0]["cells"] and frames[0]["zones"]


# ------------------------------------------------------------------ API


@pytest.fixture
def api(client, site):
    def call(method, path, user="s.iqbal", data=None):
        headers = {}
        if user:
            tok = client.post("/api/v1/auth/login", json.dumps(
                {"username": user, "password": seed.SEED_PASSWORD}),
                content_type="application/json").json()["accessToken"]
            headers["HTTP_AUTHORIZATION"] = f"Bearer {tok}"
        fn = getattr(client, method)
        kw = {"content_type": "application/json"}
        if data is not None:
            kw["data"] = json.dumps(data)
        return fn(f"/api/v1/{path}", **kw, **headers)
    return call


def test_login_fails_the_same_way_for_every_wrong_case(client, site):
    for user, pw in (("nobody", "sentinel"), ("s.iqbal", "wrong"), ("k.javed", "sentinel")):
        r = client.post("/api/v1/auth/login", json.dumps({"username": user, "password": pw}),
                        content_type="application/json")
        assert r.status_code == 401
        err = r.json()["error"]
        assert err["code"] == "INVALID_CREDENTIALS" and err["requestId"]


def test_roles_gate_the_api(api):
    assert api("get", "sites/site-01/zones", user=None).status_code == 401
    assert api("get", "sites/site-01/zones", user="n.hassan").status_code == 403
    assert api("get", "audit-log", user="n.hassan").status_code == 200
    assert api("get", "users", user="a.rahman").status_code == 403
    assert api("get", "suggestions", user="m.tariq").status_code == 403
    assert api("get", "alerts", user="m.tariq").status_code == 200
    me = api("get", "auth/me", user="m.tariq").json()
    assert "ASSIGN_DRONE" in me["capabilities"] and "VIEW_SUGGESTIONS" not in me["capabilities"]


def test_config_endpoints_and_the_audit_trail(api, engine):
    zones = api("get", "sites/site-01/zones").json()
    assert len(zones) == 3
    t = api("put", "sites/site-01/thresholds", data={
        "zoneId": "zone-a", "riskThreshold": 0.6, "densityThreshold": 3.5}).json()
    assert t["version"] == 2 and t["changedBy"] == "s.iqbal"
    assert engine.threshold_of("zone-a") == 0.6
    r = api("delete", "sites/site-01/zones/zone-c")
    assert r.status_code == 204
    r = api("delete", "sites/site-01/zones/zone-b")
    assert r.status_code == 409 and r.json()["error"]["code"] == "ZONE_LIMIT_REACHED"
    actions = [a["action"] for a in api("get", "audit-log").json()["items"]]
    assert "UPDATE_THRESHOLDS" in actions and "DELETE_ZONE" in actions
    assert api("get", "history/events?type=CONFIG_CHANGE").json()["total"] >= 2


def test_acknowledge_confirm_and_outcome(api, engine):
    run(engine, 35, risk=0.8, people_per_cell=60.0)
    alert_id = api("get", "alerts?zoneId=zone-b").json()["items"][0]["alertId"]
    r = api("post", f"alerts/{alert_id}/acknowledge", user="a.rahman")
    assert r.json()["status"] == "ACKNOWLEDGED" and r.json()["acknowledgedBy"] == "a.rahman"
    assert api("post", f"alerts/{alert_id}/acknowledge").status_code == 409
    opts = api("get", f"alerts/{alert_id}/suggestions", user="a.rahman").json()
    proposed = [o for o in opts if o["status"] == "PROPOSED"]
    assert proposed
    sid = proposed[0]["suggestionId"]
    r = api("post", f"suggestions/{sid}/confirm", user="a.rahman")
    assert r.json()["status"] == "CONFIRMED"
    out = api("get", f"suggestions/{sid}/outcome", user="a.rahman").json()
    assert out["verdict"] == "PENDING" and out["riskAtConfirm"] == 0.8
    listed = api("get", "suggestions?status=CONFIRMED", user="a.rahman").json()
    assert listed["items"][0]["outcomeVerdict"] == "PENDING"
    an = api("get", "sites/site-01/analytics?from=1970-01-01T00:00:00.000Z"
                    "&to=1970-01-31T00:00:00.000Z", user="a.rahman").json()
    assert an["responseTime"]["acknowledged"] == 1
    assert an["acknowledgementRate"]["confirmed"] == 1


def test_users_can_be_created_and_deactivated(api):
    r = api("post", "users", data={"username": "new.user", "role": "COORDINATOR",
                                   "password": "longenough"})
    assert r.status_code == 200 and r.json()["active"]
    assert api("post", "users", data={"username": "new.user", "role": "IT",
                                      "password": "longenough"}).status_code == 409
    r = api("delete", "users/new.user")
    assert r.json()["active"] is False


def test_drone_assignment_through_the_api(api, engine):
    r = api("patch", "drones/D-02/assignment", user="m.tariq", data={"zoneId": "zone-c"})
    assert r.status_code == 200 and r.json()["state"] == "TRANSIT"
    assert api("patch", "drones/D-02/assignment", user="a.rahman",
               data={"zoneId": "zone-c"}).status_code == 403
    drones = api("get", "sites/site-01/drones", user="m.tariq").json()
    assert {d["droneId"] for d in drones} == {"D-01", "D-02", "D-03", "D-04"}
    assert all(d["batteryPct"] is None for d in drones)


# ------------------------------------------------------------------ WebSocket


def test_websocket_sends_a_snapshot_and_live_ticks(engine, site):
    from asgiref.sync import async_to_sync
    from channels.testing.websocket import WebsocketCommunicator

    from apps.ops.auth import make_token
    from config.asgi import application

    run(engine, 2, risk=0.1)

    async def scenario():
        tok = make_token("a.rahman", "access")
        ws = WebsocketCommunicator(application, f"/ws/v1/sites/site-01/live/?token={tok}")
        connected, _ = await ws.connect()
        assert connected
        await ws.send_json_to({"type": "subscribe", "channels": ["CELLS", "ZONES"]})
        first = await ws.receive_json_from(timeout=5)
        assert first["type"] == "snapshot" and first["payload"]["grid"]["cols"] == 60
        assert first["payload"]["cells"]
        types = set()
        await ws.send_json_to({"type": "ping"})
        for _ in range(4):
            types.add((await ws.receive_json_from(timeout=5))["type"])
        assert "zone.update" in types and "pong" in types
        await ws.disconnect()

        it = WebsocketCommunicator(application, "/ws/v1/sites/site-01/live/?token="
                                   + make_token("n.hassan", "access"))
        await it.connect()
        await it.send_json_to({"type": "subscribe", "channels": ["CELLS"]})
        assert await it.receive_nothing(timeout=0.5)
        await it.disconnect()

    async_to_sync(scenario)()


def test_health_is_a_liveness_probe_without_a_token_and_srs_health_with_one(api, engine):
    assert api("get", "health", user=None).json() == {"status": "ok"}
    lat_only = api("get", "health", user="a.rahman").json()
    assert lat_only["services"] == [] and lat_only["latency"]["budgetMs"] == 2000
    run(engine, 2, risk=0.1)
    h = api("get", "health", user="n.hassan").json()
    assert h["latency"]["budgetMs"] == 2000
    assert {w["name"] for w in h["workers"]} >= {"Perception worker D-01", "Risk worker"}
    assert any(s["name"] == "Phrasing model" and s["status"] == "OFFLINE" for s in h["services"])


def test_cell_age_is_measured_from_capture(engine):
    for d in engine.drones:
        feed(engine, d, 1_000_000.0, risk=0.1)
    out = engine.tick(1_000_000_000 + 700)
    assert {c["ageMs"] for c in out["cells"]} == {700}


# ------------------------------------------------------------------ reliability


def test_an_unobserved_cell_is_not_recorded_as_zero_risk(engine, site):
    assert engine.peak_risk(["C-000-000"]) is None


def test_outcome_ignores_what_happens_after_its_window(api, engine):
    run(engine, 35, risk=0.8, people_per_cell=60.0)
    alert_id = api("get", "alerts?zoneId=zone-b").json()["items"][0]["alertId"]
    opts = api("get", f"alerts/{alert_id}/suggestions", user="a.rahman").json()
    sid = next(o for o in opts if o["status"] == "PROPOSED")["suggestionId"]
    api("post", f"suggestions/{sid}/confirm", user="a.rahman")
    outcome = M.Outcome.objects.get(suggestion_id=sid)
    recorded = (outcome.peak_risk_in_window, list(outcome.trajectory))
    # the server comes back long after the window ended, with a much higher risk on screen
    outcome.window_ends_at = outcome.confirmed_at
    outcome.save()
    for cell in engine.cells.values():
        cell.risk = 1.0
    engine._outcomes(2_000_000_000_000.0)
    outcome.refresh_from_db()
    assert (outcome.peak_risk_in_window, outcome.trajectory) == recorded
    assert outcome.verdict == "PENDING"  # nothing was read in the judged minutes


def _socket(token):
    from channels.testing.websocket import WebsocketCommunicator

    from config.asgi import application

    return WebsocketCommunicator(application, f"/ws/v1/sites/site-01/live/?token={token}")


def test_websocket_tells_a_browser_why_it_is_refused(site):
    from asgiref.sync import async_to_sync

    async def scenario():
        ws = _socket("expired")
        connected, _ = await ws.connect()
        # a close before the accept reaches a browser as 1006, with no code to act on
        assert connected
        closed = await ws.receive_output(timeout=5)
        assert closed == {"type": "websocket.close", "code": 4401}

    async_to_sync(scenario)()


def test_websocket_heartbeat_and_deactivation(engine, site, monkeypatch):
    from asgiref.sync import async_to_sync, sync_to_async

    from apps.ops import consumers
    from apps.ops.auth import make_token

    monkeypatch.setattr(consumers, "HEARTBEAT_S", 0.05)
    monkeypatch.setattr(consumers, "RECHECK_S", 0.1)

    async def scenario():
        ws = _socket(make_token("n.hassan", "access"))
        await ws.connect()
        # the IT role gets no cell ticks, so the server proves it is alive
        assert (await ws.receive_json_from(timeout=2))["type"] == "pong"
        await sync_to_async(M.Account.objects.filter(user_id="n.hassan").update)(active=False)
        for _ in range(50):
            out = await ws.receive_output(timeout=2)
            if out["type"] == "websocket.close":
                break
        assert out == {"type": "websocket.close", "code": 4401}

    async_to_sync(scenario)()


@pytest.mark.parametrize(("final_risk", "verdict"), [(0.2, "IMPROVED"), (0.95, "WORSENED"),
                                                     (0.75, "UNCHANGED")])
def test_the_verdict_reads_the_final_two_minutes(api, engine, final_risk, verdict):
    run(engine, 35, risk=0.8, people_per_cell=60.0)
    alert_id = api("get", "alerts?zoneId=zone-b").json()["items"][0]["alertId"]
    opts = api("get", f"alerts/{alert_id}/suggestions", user="a.rahman").json()
    sid = next(o for o in opts if o["status"] == "PROPOSED")["suggestionId"]
    api("post", f"suggestions/{sid}/confirm", user="a.rahman")
    outcome = M.Outcome.objects.get(suggestion_id=sid)
    assert outcome.peak_risk_in_window is None
    end_ms = outcome.window_ends_at.timestamp() * 1000
    for at_ms, risk in ((end_ms - 300_000, 0.99), (end_ms - 60_000, final_risk),
                        (end_ms, final_risk)):
        for cell in engine.cells.values():
            cell.risk, cell.state = risk, C.OBSERVED
        engine._outcomes(at_ms)
    outcome.refresh_from_db()
    assert (outcome.peak_risk_in_window, outcome.verdict) == (final_risk, verdict)



def test_a_dismissal_keeps_its_reason(api, engine):
    run(engine, 35, risk=0.8, people_per_cell=60.0)
    alert_id = api("get", "alerts?zoneId=zone-b").json()["items"][0]["alertId"]
    opts = api("get", f"alerts/{alert_id}/suggestions", user="a.rahman").json()
    sid = next(o for o in opts if o["status"] == "PROPOSED")["suggestionId"]
    r = api("post", f"suggestions/{sid}/dismiss", user="a.rahman",
            data={"reason": "Ground team already there"})
    assert r.json()["status"] == "DISMISSED"
    entry = api("get", "audit-log").json()["items"][0]
    assert entry["newValue"]["reason"] == "Ground team already there"
    events = api("get", "history/events?type=SUGGESTION", user="a.rahman").json()["items"]
    assert any("Reason: Ground team already there" in e["summary"] for e in events)


@pytest.mark.parametrize(("silent_s", "restarts"), [(2, False), (20, True)])
def test_a_silent_stream_worker_is_replaced_quickly(monkeypatch, silent_s, restarts):
    from datetime import datetime, timedelta

    from apps.ops import sources
    from apps.pipeline import streams

    updated = datetime.now(UTC) - timedelta(seconds=silent_s)
    status = {"state": "running", "updated": updated.isoformat(), "frames_read": 10}
    stopped, started = [], []
    monkeypatch.setattr(streams, "read_stream", lambda _: status)
    monkeypatch.setattr(streams, "request_stop", stopped.append)
    monkeypatch.setattr(streams, "touch_reader", lambda _: None)
    monkeypatch.setattr(streams, "read_samples", lambda _, offset: ([], offset))
    source = sources.StreamSource("D-01", "seq023", {})
    source.stream_id = "live_old"
    monkeypatch.setattr(source, "_start", lambda: started.append(True))
    source.poll()
    assert (bool(started), stopped) == (restarts, ["live_old"] if restarts else [])


# ------------------------------------------------------------------ footage of a drone


def library_clip(root, clip_id, camera=None, n_frames=250, fps=25.0, video=True):
    folder = root / clip_id
    (folder / "layers").mkdir(parents=True)
    clip = {"schema_version": 1, "clip_id": clip_id, "name": f"Clip {clip_id}", "fps": fps,
            "frame_size": [640, 480], "n_frames": n_frames, "layers": []}
    if camera:
        clip["camera"] = camera
    (folder / "clip.json").write_text(json.dumps(clip))
    if video:
        (folder / "video.mp4").write_bytes(b"x" * 64)


@pytest.fixture
def footage_root(tmp_path, settings):
    settings.CLIPS_ROOT = tmp_path
    library_clip(tmp_path, "plaza")
    library_clip(tmp_path, "wide", camera={"altitude_m": 120.0, "hfov_deg": 84.0,
                                           "altitude_source": "stated"})
    library_clip(tmp_path, "no_video", video=False)  # not offered: a drone cannot replay it
    return tmp_path


@pytest.fixture
def recorded(engine):
    """The (drone, clip, camera) of every source the engine builds from now on."""
    calls, make = [], engine.source_factory

    def factory(drone_id, clip, camera):
        calls.append((drone_id, clip, camera))
        return make(drone_id, clip, camera)

    engine.source_factory = factory
    return calls


def test_footage_library_lists_clips_with_a_video_for_the_roles_that_assign(api, footage_root):
    r = api("get", "footage", user="m.tariq")
    assert r.status_code == 200
    by_id = {c["clipId"]: c for c in r.json()}
    assert set(by_id) == {"plaza", "wide"}
    assert by_id["plaza"]["durationS"] == 10.0 and by_id["plaza"]["camera"] is None
    assert by_id["wide"]["camera"]["altitude_m"] == 120.0
    assert api("get", "footage", user="s.iqbal").status_code == 200
    assert api("get", "footage", user="a.rahman").status_code == 403
    assert api("get", "footage", user=None).status_code == 401


def test_a_library_clip_becomes_the_drones_source_and_is_audited(api, engine, recorded,
                                                                 footage_root):
    old_stop = engine.drones["D-02"].source
    r = api("post", "drones/D-02/source", user="m.tariq", data={"clipId": "plaza"})
    assert r.status_code == 200
    assert r.json()["sourceClipId"] == "plaza" and r.json()["source"]["state"] == "running"
    assert old_stop.stopped and engine.drones["D-02"].source is not old_stop
    assert recorded[-1][:2] == ("D-02", "plaza")
    assert recorded[-1][2]["altitude_source"] == "assumed"  # no camera in that clip
    assert M.Drone.objects.get(drone_id="D-02").source_clip == "plaza"
    entry = M.AuditEntry.objects.get(action="SET_DRONE_SOURCE")
    assert (entry.actor_id, entry.target_id) == ("m.tariq", "D-02")
    assert entry.previous_value == {"clipId": "real02"} and entry.new_value == {"clipId": "plaza"}
    assert api("post", "drones/D-02/source", user="a.rahman",
               data={"clipId": "plaza"}).status_code == 403


def test_a_clip_with_a_camera_resizes_the_footprint_and_sends_the_drone_back(api, engine,
                                                                            recorded,
                                                                            footage_root):
    before = (engine.drones["D-01"].cols, engine.drones["D-01"].rows)
    r = api("post", "drones/D-01/source", user="s.iqbal", data={"clipId": "wide"})
    d = engine.drones["D-01"]
    assert (d.altitude_m, d.hfov_deg) == (120.0, 84.0)
    # the test clip is 640 x 480, so the footprint has its 4:3 shape
    assert (d.cols, d.rows) == geometry.footprint_size(120.0, 84.0, (640, 480)) != before
    assert r.json()["state"] == "OBSERVE" and r.json()["pose"]["altM"] == 120.0
    assert r.json()["assignedZoneId"] == "zone-d-01"  # its zone is the ground the clip covers
    assert recorded[-1][2] == {"altitude_m": 120.0, "hfov_deg": 84.0,
                               "altitude_source": "stated"}
    drone = M.Drone.objects.get(drone_id="D-01")
    assert (drone.altitude_m, drone.hfov_deg) == (120.0, 84.0)


def test_reset_clears_the_source_and_bad_requests_are_refused(api, engine, recorded,
                                                                     footage_root):
    api("post", "drones/D-02/source", user="m.tariq", data={"clipId": "plaza"})
    r = api("post", "drones/D-02/source", user="m.tariq", data={"reset": True})
    assert r.status_code == 200 and r.json()["sourceClipId"] == ""
    assert r.json()["assignedZoneId"] is None
    assert api("post", "drones/D-02/source", user="m.tariq",
               data={"clipId": "nobody"}).status_code == 404
    assert api("post", "drones/D-02/source", user="m.tariq",
               data={"clipId": "no_video"}).status_code == 404
    assert api("post", "drones/D-02/source", user="m.tariq", data={}).status_code == 400
    assert api("post", "drones/D-09/source", user="m.tariq",
               data={"clipId": "plaza"}).status_code == 404


def upload(client, drone, filename, content, user="m.tariq", **fields):
    from django.core.files.uploadedfile import SimpleUploadedFile

    tok = client.post("/api/v1/auth/login", json.dumps(
        {"username": user, "password": seed.SEED_PASSWORD}),
        content_type="application/json").json()["accessToken"]
    return client.post(f"/api/v1/drones/{drone}/source",
                       {"file": SimpleUploadedFile(filename, content), **fields},
                       HTTP_AUTHORIZATION=f"Bearer {tok}")


def small_video(path, frames=30):
    import cv2
    import numpy as np

    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 48))
    for i in range(frames):
        out.write(np.full((48, 64, 3), i * 5 % 255, np.uint8))
    out.release()
    return path.read_bytes()


def test_an_uploaded_video_joins_the_library_and_becomes_the_source(client, api, engine,
                                                                    recorded, footage_root,
                                                                    tmp_path_factory):
    pytest.importorskip("cv2")
    from sentinel_ml.flow.export import find_ffmpeg
    if find_ffmpeg() is None:
        pytest.skip("no ffmpeg")
    video = small_video(tmp_path_factory.mktemp("v") / "in.mp4")
    r = upload(client, "D-03", "My drone clip.mp4", video, name="Plaza at noon",
               altitude_m="80", fov_deg="70")
    assert r.status_code == 200, r.content
    out = r.json()
    assert out["sourceClipId"] == "My_drone_clip"
    assert (footage_root / "My_drone_clip" / "video.mp4").is_file()
    entry = {c["clipId"]: c for c in api("get", "footage", user="m.tariq").json()}["My_drone_clip"]
    assert entry["name"] == "Plaza at noon" and entry["camera"]["altitude_m"] == 80.0
    assert recorded[-1][:2] == ("D-03", "My_drone_clip")
    # the same file name again gets its own id; the first clip is kept
    r2 = upload(client, "D-03", "My drone clip.mp4", video)
    assert r2.json()["sourceClipId"] == "My_drone_clip_2"


def test_unusable_uploads_are_refused_and_leave_nothing_behind(client, engine, recorded,
                                                              footage_root, settings):
    before = {p.name for p in footage_root.iterdir()}
    for name, content, fields, code in (
            ("notes.txt", b"hello", {}, 400),                       # not a video suffix
            ("fake.mp4", b"not a video at all", {}, 400),           # unreadable
            ("ok.mp4", b"x", {"altitude_m": "80"}, 400),            # altitude without field of view
    ):
        r = upload(client, "D-03", name, content, **fields)
        assert r.status_code == code and r.json()["error"]["code"] == "VALIDATION", name
    assert upload(client, "D-03", "a.mp4", b"x", user="a.rahman").status_code == 403
    settings.MAX_UPLOAD_MB = 0
    r = upload(client, "D-03", "big.mp4", b"x" * 10)
    assert r.status_code == 413 and r.json()["error"]["code"] == "TOO_LARGE"
    assert {p.name for p in footage_root.iterdir()} == before
    assert recorded == [] and engine.drones["D-03"].clip_id == "real03"


def test_footage_library_puts_real_footage_first():
    from apps.ops.footage import library_rank

    ids = ["live_demo48", "seq011", "real02", "live_20261112_081519_4c77", "upload_x", "real01"]
    assert sorted(ids, key=library_rank) == ["real02", "upload_x", "real01", "seq011",
                                             "live_demo48", "live_20261112_081519_4c77"]


def test_a_portrait_clip_gets_a_tall_footprint():
    from apps.ops import geometry

    wide = geometry.footprint_size(60.0, 84.0, (1920, 1080))
    tall = geometry.footprint_size(60.0, 84.0, (1080, 1920))
    assert wide[0] == tall[0] and tall[1] > tall[0] and wide[1] < wide[0]


def test_a_clip_with_a_measured_scale_hands_it_to_risk(monkeypatch):
    from apps.ops import engine as E
    from apps.ops import footage as F

    fits = [{"start": 0, "a": 40.0, "b": 0.0}]
    monkeypatch.setattr(F, "find", lambda clip_id: {
        "camera": {"scale_fits": fits} if clip_id == "real02" else None})
    assert E.clip_scale_fits("real02") == {"scale_fits": fits}
    assert E.clip_scale_fits("seq011") == {} and E.clip_scale_fits(None) == {}


def test_cells_use_the_measured_ground_scale_of_the_footage(engine):
    pytest.importorskip("sentinel_ml.features.units")
    # 10 px per metre everywhere: a 120 x 120 px zone is 12 x 12 m = 144 m2 (not the 25 m2 of
    # the assumed camera), so 5 people are 5 / 144 people per m2
    fit = {"start": 0, "a": 10.0, "b": 0.0, "focal_px": 1000.0, "n": 30, "min_scale": 1.0}
    for src in engine.fake.values():
        src.camera = {"altitude_m": 60.0, "hfov_deg": 84.0, "altitude_source": "assumed",
                      "scale_fits": [fit]}
    out = run(engine, 33, risk=0.2)
    cell = next(c for c in out["cells"] if c["observationState"] == C.OBSERVED)
    assert cell["densityPerSqM"] == pytest.approx(5.0 / 144, abs=1e-3)


def test_demo_clips_are_not_product_footage(monkeypatch):
    from apps.ops import footage as F

    assert F.is_demo_clip("seq011") and F.is_demo_clip("live_demo48")
    assert not F.is_demo_clip("real01") and not F.is_demo_clip("upload_x")
    monkeypatch.setenv("SHOW_DEMO_CLIPS", "1")
    assert not F.is_demo_clip("seq011")
    assert F.SAMPLE_CLIPS == ("real01", "real02", "real03", "real04")


def test_footage_video_is_served_to_any_signed_in_role(api, footage_root, monkeypatch):
    from apps.ops import footage as F

    monkeypatch.setattr(F, "preview_path", lambda clip_id: F.store().video_path(clip_id))
    r = api("get", "footage/plaza/video", user="a.rahman")
    assert r.status_code == 200
    assert api("get", "footage/nobody/video", user="a.rahman").status_code == 404
    assert api("get", "footage/no_video/video", user="a.rahman").status_code == 404


def test_overlapping_drones_give_the_density_of_the_scored_reading(engine):
    cid = engine.ids[0]
    seen = {cid: [("D-01", 0.1, None, 0.2, 1000.0), ("D-02", 2.4, None, 0.9, 1000.0)]}
    engine._update_cells(2000.0, seen)
    cell = engine.cells[cid]
    assert cell.risk == 0.9 and cell.density == 2.4


# ------------------------------------------------------------------ risk model switch (0039)


def feed_models(eng, drone_id, t_s, rule=0.2, g=0.9, f=None):
    src = eng.fake[drone_id]
    src.put("density", {"valid": grid(1), "density": grid(5.0)}, t_s, DENS_HEADER)
    data = {"valid": grid(1), "risk": grid(rule), "risk_g": grid(g), "valid_g": grid(1)}
    if f is not None:
        data.update(risk_f=grid(f), valid_f=grid(1))
    src.put("risk", data, t_s, {**RISK_HEADER, "scorer": "rule"})


def test_the_engine_shows_the_chosen_model_and_keeps_all_scores(engine):
    out = run_models_ticks(engine)
    cell = next(c for c in out["cells"] if c["observationState"] == C.OBSERVED)
    assert cell["risk"]["score"] == 0.2  # the rule is the default
    zone = next(z for z in out["zones"] if z["risk"])
    assert zone["riskModels"]["rule"] == 0.2 and zone["riskModels"]["g"] == 0.9
    assert zone["riskModels"]["f"] == 0.5
    engine.set_risk_scorer("g")
    out = run_models_ticks(engine, start_s=1_000_100.0)
    assert next(z for z in out["zones"] if z["risk"])["risk"]["score"] == 0.9


def run_models_ticks(eng, start_s=1_000_000.0, seconds=40):
    out = None
    for k in range(seconds):
        for d in eng.drones:
            feed_models(eng, d, start_s + k, f=0.5)
        out = eng.tick((start_s + k) * 1000 + 100)
    return out


def test_risk_model_endpoint_defaults_to_the_rule_and_gates_roles(api):
    r = api("get", f"sites/{seed.SITE_ID}/risk-model")
    assert r.status_code == 200 and r.json()["active"] == "rule"
    ids = [m["id"] for m in r.json()["models"]]
    assert ids == ["rule", "g", "f"]
    assert r.json()["models"][0]["experimental"] is False
    assert api("put", f"sites/{seed.SITE_ID}/risk-model", data={"model": "x"}).status_code == 400
    assert api("put", f"sites/{seed.SITE_ID}/risk-model", user="n.hassan",
               data={"model": "rule"}).status_code == 403
