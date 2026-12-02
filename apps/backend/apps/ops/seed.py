"""The neutral site: a grid, the drone fleet and the accounts, and nothing else.

Only configuration is seeded: the site (a ground grid with no place name, no map position and no
zones), the drones (no source footage, no zone) and the accounts. A zone is derived from the
footage a drone runs (``engine.Engine.set_source``): it is the ground that clip covers. No exit,
alert, suggestion, outcome, history or audit record is seeded; those come from the live engine and
from what people do (decision 0036).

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
# The grid has no real position: its south west corner is the origin of a local frame, so poses
# are metres from that corner (decision 0036). Footage without a flight log has no site position.
ORIGIN = (0.0, 0.0)
SITE_NAME = "Sentinel site"
LEGACY_SITE_NAMES = ("Mina, Jamarat Bridge",)  # the seed before decision 0036
# DroneCrowd has no flight log. The seed camera (a DJI Mini class lens, 69.71 deg horizontal)
# at this assumed altitude sees 80 m of ground across 1920 px, so every 120 px zone of the
# density and risk grids is one 5 m cell.
HFOV_DEG = 69.71
FOOTPRINT_WIDTH_M = 80.0


def rect(col_min: int, col_max: int, row_min: int, row_max: int) -> list[str]:
    return [C.cell_id(c, r) for r in range(row_min, row_max + 1)
            for c in range(col_min, col_max + 1)]


USERS = [
    ("a.rahman", C.COORDINATOR, True),
    ("s.iqbal", C.ADMINISTRATOR, True),
    ("m.tariq", C.DRONE_OPERATOR, True),
    ("n.hassan", C.IT, True),
    ("k.javed", C.COORDINATOR, False),
]
# drone id, label: no source and no zone until a video runs (the four sample videos real01 to
# real04 are offered from the library, see ``footage.SAMPLE_CLIPS``)
DRONES = [
    ("D-01", "Drone 1"),
    ("D-02", "Drone 2"),
    ("D-03", "Drone 3"),
    ("D-04", "Drone 4"),
]


@transaction.atomic
def seed(reset: bool = False) -> M.Site:
    """Create the demo site if it is missing (``reset`` deletes the site and accounts first)."""
    if reset:
        M.Site.objects.filter(site_id=SITE_ID).delete()
        M.Account.objects.all().delete()
    site = M.Site.objects.filter(site_id=SITE_ID).first()
    if site and site.name in LEGACY_SITE_NAMES:  # an older seed: replace its venue, keep accounts
        site.delete()
        M.HistoryEvent.objects.all().delete()  # the old venue's history, not tied to the site row
        M.ZoneSample.objects.all().delete()
        site = None
    if site:
        return site
    now = datetime.now(timezone.utc)
    site = M.Site.objects.create(
        site_id=SITE_ID, name=SITE_NAME, extent_w_m=C.GRID_COLS * C.CELL_SIZE_M,
        extent_h_m=C.GRID_ROWS * C.CELL_SIZE_M, created_at=now, cell_size_m=C.CELL_SIZE_M,
        origin_lat=ORIGIN[0], origin_lon=ORIGIN[1], cols=C.GRID_COLS, rows=C.GRID_ROWS)
    M.CellAttr.objects.bulk_create([
        M.CellAttr(site=site, cell_id=C.cell_id(col, row), col=col, row=row, is_exit=False)
        for row in range(C.GRID_ROWS) for col in range(C.GRID_COLS)])
    hashed = make_password(SEED_PASSWORD)
    for username, role, active in USERS:  # never overwrite an account that exists
        M.Account.objects.get_or_create(
            user_id=username, defaults={"username": username, "role": role, "active": active,
                                        "password": hashed, "created_at": now})
    altitude = geometry.altitude_for_width(FOOTPRINT_WIDTH_M, HFOV_DEG)
    for drone_id, label in DRONES:
        M.Drone.objects.create(drone_id=drone_id, site=site, label=label,
                               assigned_zone_id=None, source_clip="",
                               altitude_m=round(altitude, 2), hfov_deg=HFOV_DEG)
    return site
