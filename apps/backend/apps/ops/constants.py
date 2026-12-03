"""Fixed system parameters and enums of the Sentinel SRS (apps/web/docs/srs.md 2.7, Appendix A).

The frontend keeps the same values in apps/web/src/domain/parameters.ts and constants.ts; a
change here is a change there.
"""

from __future__ import annotations

CELL_SIZE_M = 5.0
CELL_AREA_M2 = CELL_SIZE_M * CELL_SIZE_M
GRID_COLS = 60
GRID_ROWS = 40

# The engine reads and publishes twice a second so a reading that the models finish between two
# whole seconds reaches the map sooner (decision 0036); history, replay and the stored zone series
# stay at one summary per second (SRS 2.7, 1 Hz), see RECORD_S.
TICK_S = 0.5
RECORD_S = 1.0
LATENCY_BUDGET_MS = 2000
FRESH_MAX_AGE_MS = 2000  # a cell not seen for longer is STALE
STALE_MAX_AGE_MS = 10_000  # and after this it is a GAP again
DWELL_GATE_MS = 30_000  # a cell is scored only after 30 s of continuous observation
WINDOW_MS = 30_000

RISK_BANDS = (("CRITICAL", 0.85), ("ELEVATED", 0.70), ("WATCH", 0.40), ("NORMAL", 0.0))
DEFAULT_ALERT_THRESHOLD = 0.70
DEFAULT_DENSITY_THRESHOLD = 4.0
ALERT_CLEAR_HYSTERESIS = 0.05
ALERT_CLEAR_HOLD_MS = 30_000

MIN_ZONES = 2
MAX_ZONES = 4
MAX_SUGGESTIONS_PER_ALERT = 3
OUTCOME_WINDOW_MS = 10 * 60 * 1000
OUTCOME_VERDICT_DELTA = 0.10
OUTCOME_JUDGED_MS = 2 * 60 * 1000  # the verdict reads the final two minutes of the window
OUTCOME_TRAJECTORY_STEP_MS = 60_000

HISTORY_MS = 60 * 60 * 1000  # live memory: one hour at 1 Hz (cells, zones, drones, replay)
MAX_REPLAY_FRAMES = 900
DEFAULT_PAGE_SIZE = 20
HEALTH_EVERY_S = 5.0
TRANSIT_SPEED_MPS = 10.0
TRANSIT_MIN_S = 3.0

OBSERVED, NOT_ENOUGH_DWELL, STALE, GAP = "OBSERVED", "NOT_ENOUGH_DWELL", "STALE", "GAP"
OBSERVE, TRANSIT = "OBSERVE", "TRANSIT"
ONLINE, DEGRADED, OFFLINE = "ONLINE", "DEGRADED", "OFFLINE"

COORDINATOR, ADMINISTRATOR, DRONE_OPERATOR, IT = (
    "COORDINATOR", "ADMINISTRATOR", "DRONE_OPERATOR", "IT")
ROLES = (COORDINATOR, ADMINISTRATOR, DRONE_OPERATOR, IT)

# SRS 2.4, row for row; apps/web/src/auth/permissions.ts holds the same matrix.
CAPABILITIES: dict[str, tuple[str, ...]] = {
    "VIEW_LIVE_MAP": (COORDINATOR, ADMINISTRATOR, DRONE_OPERATOR),
    "VIEW_ALERTS_AND_ATTRIBUTION": (COORDINATOR, ADMINISTRATOR, DRONE_OPERATOR),
    "ACKNOWLEDGE_ALERT": (COORDINATOR, ADMINISTRATOR, DRONE_OPERATOR),
    "VIEW_SUGGESTIONS": (COORDINATOR, ADMINISTRATOR),
    "CONFIRM_OR_DISMISS_SUGGESTION": (COORDINATOR, ADMINISTRATOR),
    "VIEW_HISTORY_AND_REPLAY": (COORDINATOR, ADMINISTRATOR),
    "VIEW_REPORTING_AND_ANALYTICS": (COORDINATOR, ADMINISTRATOR),
    "VIEW_PER_DRONE_AND_TELEMETRY": (COORDINATOR, ADMINISTRATOR, DRONE_OPERATOR),
    "ASSIGN_DRONE": (ADMINISTRATOR, DRONE_OPERATOR),
    "VENUE_SETUP": (ADMINISTRATOR,),
    "EDIT_THRESHOLDS": (ADMINISTRATOR,),
    "SET_RISK_MODEL": (COORDINATOR, ADMINISTRATOR),
    "VIEW_ROLES_REFERENCE": (ADMINISTRATOR, IT),
    "MANAGE_ACCOUNTS": (ADMINISTRATOR,),
    "VIEW_SYSTEM_HEALTH": (ADMINISTRATOR, DRONE_OPERATOR, IT),
    "VIEW_AUDIT_LOG": (ADMINISTRATOR, IT),
}
# Site configuration (zones, exits, thresholds) is read by every screen that draws the map.
READ_SITE_CONFIG = (COORDINATOR, ADMINISTRATOR, DRONE_OPERATOR)


def capabilities_of(role: str) -> list[str]:
    return [c for c, roles in CAPABILITIES.items() if role in roles]


def band_of(score: float) -> str:
    for band, low in RISK_BANDS:
        if score >= low:
            return band
    return "NORMAL"


def cell_id(col: int, row: int) -> str:
    return f"C-{col:03d}-{row:03d}"


def parse_cell_id(value: str) -> tuple[int, int] | None:
    if len(value) != 9 or not value.startswith("C-") or value[5] != "-":
        return None
    try:
        return int(value[2:5]), int(value[6:9])
    except ValueError:
        return None
