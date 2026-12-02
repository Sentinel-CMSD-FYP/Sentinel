"""The demo site: the same configuration as the frontend's canonical dataset
(apps/web/src/mock/seed.ts and grid.ts) so both sides agree on ids and zones.

Only configuration is seeded: site, grid, cell attributes (the exits), zones, exits, thresholds,
accounts and the drone fleet. No alert, suggestion, outcome, history or audit record is seeded;
those come from the live engine and from what people do.

The accounts are test accounts for local runs (password ``sentinel``, as in the frontend seed).
Change them in Accounts (S13) before the site is reachable by anyone else.
"""

from __future__ import annotations

from datetime import datetime, timezone

from django.contrib.auth.hashers import make_password
from django.db import transaction

from . import constants as C
from . import geometry
from . import models as M

SITE_ID = "site-01"
SEED_PASSWORD = "sentinel"
# South west corner of the grid over the Jamarat Bridge, the same point as SITE_ORIGIN_LAT_LON
# in apps/web/src/components/siteGrid.ts, so poses and the map agree.
ORIGIN = (21.4196, 39.8718)
# DroneCrowd has no flight log. The seed camera (a DJI Mini class lens, 69.71 deg horizontal)
# at this assumed altitude sees 80 m of ground across 1920 px, so every 120 px zone of the
# density and risk grids is one 5 m cell.
HFOV_DEG = 69.71
FOOTPRINT_WIDTH_M = 80.0


def rect(col_min: int, col_max: int, row_min: int, row_max: int) -> list[str]:
    return [C.cell_id(c, r) for r in range(row_min, row_max + 1)
            for c in range(col_min, col_max + 1)]


ZONES = [
    ("zone-a", "West Deck Approach", rect(0, 29, 20, 39) + rect(40, 49, 20, 39)),
    ("zone-b", "Jamrat al Aqaba", rect(30, 59, 0, 19) + rect(30, 39, 20, 39)),
    ("zone-c", "Jamrat al Wusta", rect(0, 29, 0, 19)),
]
EXITS = [
    ("E1", rect(0, 7, 39, 39), 1200, "Exit W1 to tunnels"),
    ("E2", rect(54, 59, 0, 0), 900, "Exit E2 to camps"),
]
USERS = [
    ("a.rahman", C.COORDINATOR, True),
    ("s.iqbal", C.ADMINISTRATOR, True),
    ("m.tariq", C.DRONE_OPERATOR, True),
    ("n.hassan", C.IT, True),
    ("k.javed", C.COORDINATOR, False),
]
# drone, label, zone, source clip (in CLIPS_ROOT): the four real drone videos, real01 to real04
DRONES = [
    ("D-01", "Aqaba basin", "zone-b", "real01"),
    ("D-02", "West deck", "zone-a", "real02"),
    ("D-03", "Wusta", "zone-c", "real03"),
    ("D-04", "East deck", "zone-a", "real04"),
]


@transaction.atomic
def seed(reset: bool = False) -> M.Site:
    """Create the demo site if it is missing (``reset`` deletes the site and accounts first)."""
    if reset:
        M.Site.objects.filter(site_id=SITE_ID).delete()
        M.Account.objects.all().delete()
    site = M.Site.objects.filter(site_id=SITE_ID).first()
    if site:
        return site
    now = datetime.now(timezone.utc)
    site = M.Site.objects.create(
        site_id=SITE_ID, name="Mina, Jamarat Bridge", extent_w_m=300, extent_h_m=200,
        created_at=now, cell_size_m=C.CELL_SIZE_M, origin_lat=ORIGIN[0], origin_lon=ORIGIN[1],
        cols=C.GRID_COLS, rows=C.GRID_ROWS)
    exit_cells = {c for _, cells, _, _ in EXITS for c in cells}
    M.CellAttr.objects.bulk_create([
        M.CellAttr(site=site, cell_id=C.cell_id(col, row), col=col, row=row,
                   is_exit=C.cell_id(col, row) in exit_cells)
        for row in range(C.GRID_ROWS) for col in range(C.GRID_COLS)])
    for zone_id, name, cells in ZONES:
        M.Zone.objects.create(site=site, zone_id=zone_id, name=name, cell_ids=cells)
        M.ThresholdSet.objects.create(
            site=site, zone_id=zone_id, risk_threshold=C.DEFAULT_ALERT_THRESHOLD,
            density_threshold=C.DEFAULT_DENSITY_THRESHOLD, version=1, changed_by="system",
            changed_at=now)
    for exit_id, cells, capacity, label in EXITS:
        M.Exit.objects.create(site=site, exit_id=exit_id, cell_ids=cells,
                              capacity_per_min=capacity, label=label)
    hashed = make_password(SEED_PASSWORD)
    for username, role, active in USERS:
        M.Account.objects.update_or_create(
            user_id=username, defaults={"username": username, "role": role, "active": active,
                                        "password": hashed, "created_at": now})
    altitude = geometry.altitude_for_width(FOOTPRINT_WIDTH_M, HFOV_DEG)
    zone_cells = {z: cells for z, _, cells in ZONES}
    for drone_id, label, zone_id, clip in DRONES:
        cols, rows = geometry.footprint_size(altitude, HFOV_DEG)
        cx, cy = geometry.zone_centre(zone_cells[zone_id])
        if drone_id == "D-04":  # the second drone of zone A watches its eastern block
            cx, cy = geometry.zone_centre(rect(40, 49, 20, 39))
        fp = geometry.footprint_at(cx, cy, cols, rows)
        M.Drone.objects.create(drone_id=drone_id, site=site, label=label,
                               assigned_zone_id=zone_id, source_clip=clip,
                               altitude_m=round(altitude, 2), hfov_deg=HFOV_DEG,
                               anchor_col=fp.col0, anchor_row=fp.row0)
    return site
