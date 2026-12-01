"""Tier 3b decision support: ranked, explained, safeguarded suggestions for one alert (FR7).

Rule based, as the SRS specifies, with template text (no phrasing model is deployed, so
``textSource`` is ``TEMPLATE``). Every option is advisory; a person confirms or dismisses it.

Options, at most ``MAX_SUGGESTIONS_PER_ALERT``:

* ``DIVERT`` toward the nearest exit along the straight line of cells from the alert cell;
* ``HOLD_AND_METER`` arrivals at the edge of the zone;
* ``SLOW_INFLOW`` into the zone.

Safeguards are checked on the live cells (SRS FR7): a route through a cell over the threshold,
one close enough below it that diverting people could push it over, a stale cell, or a cell
whose state is unknown (gap, not enough dwell) rejects the option, and so does an exit whose
throughput is over its capacity or not measured. A rejected option is still returned with the
reason, because showing it demonstrates the safeguards.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from . import constants as C
from . import geometry

NEIGHBOUR_MARGIN = 0.10  # a cell this close below the threshold may be pushed over it


@dataclass
class CellView:
    state: str
    risk: float | None
    density: float | None
    speed: float | None


def _fmt(x: float) -> str:
    return f"{x:.2f}"


def _route_checks(route: list[str], threshold: float, view: Callable[[str], CellView]) -> list:
    over, near, stale, unknown = [], [], [], []
    for cid in route[1:]:  # the alert cell itself is where people are moved away from
        v = view(cid)
        if v.state == C.STALE:
            stale.append(cid)
        elif v.state in (C.GAP, C.NOT_ENOUGH_DWELL):
            unknown.append(cid)
        elif v.risk is not None and v.risk >= threshold:
            over.append((cid, v.risk))
        elif v.risk is not None and v.risk >= threshold - NEIGHBOUR_MARGIN:
            near.append((cid, v.risk))

    def result(check: str, failed: list, why: Callable[[], str]) -> dict:
        out = {"check": check, "passed": not failed}
        if failed:
            out["reason"] = why()
        return out

    return [
        result("OVER_THRESHOLD_CELL", over, lambda: (
            f"Cell {over[0][0]} on the route is at risk {_fmt(over[0][1])}, at or above the "
            f"threshold {_fmt(threshold)}.")),
        result("WOULD_PUSH_NEIGHBOUR_OVER", near, lambda: (
            f"Cell {near[0][0]} on the route is at risk {_fmt(near[0][1])}; more people there "
            f"could take it over {_fmt(threshold)}.")),
        result("STALE_CELL_ON_ROUTE", stale, lambda: (
            f"{len(stale)} cell(s) on the route are stale, first {stale[0]}.")),
        result("UNKNOWN_CELL_ON_ROUTE", unknown, lambda: (
            f"{len(unknown)} of {len(route) - 1} cells on the route have no current risk "
            f"(no drone has observed them long enough), first {unknown[0]}.")),
    ]


def _exit_check(exit_: dict, view: Callable[[str], CellView]) -> dict:
    """Measured throughput through the exit cells against the exit's capacity."""
    flows = []
    for cid in exit_["cellIds"]:
        v = view(cid)
        if v.state != C.OBSERVED or v.density is None or v.speed is None:
            return {"check": "EXIT_OVER_CAPACITY", "passed": False,
                    "reason": f"Throughput of {exit_['label']} is not measured: cell {cid} is "
                              f"not observed."}
        flows.append(v.density * v.speed * C.CELL_SIZE_M * 60)  # people per minute
    per_min = sum(flows)
    if per_min >= exit_["capacityPerMin"]:
        return {"check": "EXIT_OVER_CAPACITY", "passed": False,
                "reason": f"{exit_['label']} carries about {per_min:.0f} people per minute, at "
                          f"or above its capacity of {exit_['capacityPerMin']:.0f}."}
    return {"check": "EXIT_OVER_CAPACITY", "passed": True}


def rank(alert: dict, zone: dict, exits: list[dict], view: Callable[[str], CellView]) -> list[dict]:
    """The options for ``alert`` (its wire shape), best first, without ids."""
    origin = C.parse_cell_id(alert["cellId"])
    threshold = alert["threshold"]
    options = []

    best = None
    for ex in exits:
        cells = [p for p in (C.parse_cell_id(c) for c in ex["cellIds"]) if p]
        if not cells or origin is None:
            continue
        near = min(cells, key=lambda p: (p[0] - origin[0]) ** 2 + (p[1] - origin[1]) ** 2)
        dist = math.dist(near, origin) * C.CELL_SIZE_M
        if best is None or dist < best[2]:
            best = (ex, near, dist)
    if best:
        ex, near, dist = best
        route = geometry.line_cells(origin, near)
        safeguards = _route_checks(route, threshold, view) + [_exit_check(ex, view)]
        options.append({
            "action": "DIVERT", "targetExitId": ex["exitId"], "routeCells": route,
            "text": f"Divert people from {alert['cellId']} toward {ex['label']} along the "
                    f"marked route ({len(route)} cells, about {dist:.0f} m).",
            "rationale": f"{zone['name']} peaks at risk {_fmt(alert['score'])} in "
                         f"{alert['cellId']}. {ex['label']} is the nearest exit, about "
                         f"{dist:.0f} m away.",
            "safeguards": safeguards})

    neighbour_ids = [C.cell_id(c, r) for c, r in geometry.neighbours(*origin)] if origin else []
    pushed = [(cid, view(cid).risk) for cid in neighbour_ids
              if view(cid).risk is not None and view(cid).risk >= threshold - NEIGHBOUR_MARGIN
              and cid != alert["cellId"]]
    hold_check = {"check": "WOULD_PUSH_NEIGHBOUR_OVER", "passed": not pushed}
    if pushed:
        hold_check["reason"] = (f"Neighbouring cell {pushed[0][0]} is already at risk "
                                f"{_fmt(pushed[0][1])}; holding people next to it could take "
                                f"it over {_fmt(threshold)}.")
    options.append({
        "action": "HOLD_AND_METER", "targetExitId": None, "routeCells": [alert["cellId"]],
        "text": f"Hold arrivals at the edge of {zone['name']} and let them in in small groups "
                f"until {alert['cellId']} is below {_fmt(threshold)}.",
        "rationale": f"Fewer arrivals lower the density in {alert['cellId']} without moving the "
                     f"people already there.",
        "safeguards": [hold_check]})
    options.append({
        "action": "SLOW_INFLOW", "targetExitId": None, "routeCells": [alert["cellId"]],
        "text": f"Slow the inflow into {zone['name']} at its entrances.",
        "rationale": f"The density in {alert['cellId']} rose to risk {_fmt(alert['score'])}; "
                     f"a slower inflow keeps it from rising further.",
        "safeguards": []})

    for o in options:
        o["status"] = "PROPOSED" if all(s["passed"] for s in o["safeguards"]) else "REJECTED"
    order = {"DIVERT": 0, "HOLD_AND_METER": 1, "SLOW_INFLOW": 2}
    options.sort(key=lambda o: (o["status"] != "PROPOSED", order[o["action"]]))
    options = options[:C.MAX_SUGGESTIONS_PER_ALERT]
    for i, o in enumerate(options, 1):
        o["rank"] = i
        o["textSource"] = "TEMPLATE"
    return options
