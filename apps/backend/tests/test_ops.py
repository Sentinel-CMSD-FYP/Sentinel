"""The site map backend (apps.ops): fusion and the honesty rules, alerts, suggestions, the REST
API with its role checks, and the WebSocket."""

import json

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


@pytest.fixture
def site():
    return seed.seed(reset=True)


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


def test_seed_matches_the_frontend_dataset(site):
    zones = {z.zone_id: z for z in M.Zone.objects.filter(site=site)}
    assert {k: len(z.cell_ids) for k, z in zones.items()} == {"zone-a": 800, "zone-b": 800,
                                                               "zone-c": 600}
    assert M.CellAttr.objects.filter(site=site).count() == 2400
    assert M.CellAttr.objects.filter(site=site, is_exit=True).count() == 14
    assert M.Drone.objects.count() == 4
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
    assert s[C.OBSERVED] == 0 and s[C.NOT_ENOUGH_DWELL] == 4 * 144 - overlap(engine)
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
        bad = WebsocketCommunicator(application, "/ws/v1/sites/site-01/live/?token=nope")
        connected, _ = await bad.connect()
        assert not connected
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
