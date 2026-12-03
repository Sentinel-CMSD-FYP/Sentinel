"""The crowd scenarios of decision 0040. Metres; x to the right, y downward, as in a frame.

A scenario is walls, where people appear and the waypoints they walk to. Every number that varies
between runs is drawn here from the run's random generator, so (family, seed) fixes the run.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Wall = tuple[float, float, float, float]  # (x_start, x_end, y_start, y_end), PySocialForce order
Box = tuple[float, float, float, float]  # (x_min, x_max, y_min, y_max)
WIDTH, HEIGHT = 108.0, 60.75  # the ground seen by the virtual camera (60 m up, 84 degrees)
MID = HEIGHT / 2
BODY = 0.35  # PySocialForce's agent radius, m: waypoints keep this far from a door's edges


@dataclass(frozen=True)
class Gate:
    """A waypoint: a vertical gap at ``x`` between ``y_min`` and ``y_max``."""

    x: float
    y_min: float
    y_max: float


@dataclass(frozen=True)
class Stream:
    """People who appear in ``spawn`` and walk through ``gates`` in order, then leave."""

    spawn: Box
    gates: tuple[Gate, ...]
    initial: int  # people present at the start
    rate: float  # people per second that appear afterwards
    direction: int = 1  # +1 walks to larger x, -1 to smaller x


@dataclass(frozen=True)
class Scenario:
    family: str
    walls: tuple[Wall, ...]
    streams: tuple[Stream, ...]
    social_factor: float  # strength of the repulsion between people (library default 5.1)
    desired_factor: float  # strength of the drive towards the waypoint (library default 1.0)
    panic_at_s: float | None = None  # from this time people want to walk faster
    panic_speedup: float = 1.0


def _door(x: float, width: float, centre: float = MID) -> Gate:
    half = max(width / 2 - BODY, 0.05)
    return Gate(x, centre - half, centre + half)


def _wall_with_door(x: float, width: float, top: float, bottom: float,
                    centre: float = MID) -> list[Wall]:
    return [(x, x, top, centre - width / 2), (x, x, centre + width / 2, bottom)]


def _packed(x_end: float, y0: float, y1: float, n: int, rho: float,
            x_min: float = 2.0) -> Box:
    """Where ``n`` people stand at about ``rho`` people/m2, packed against ``x_end``.

    The box is as tall as the hall and as long as ``n / (rho * height)``; a crowd that would not fit
    before ``x_min`` is spread thinner. People start already pressed together because a crowd
    that starts sparse never packs into one 45.6 m2 zone (pilot of decision 0040).
    """
    length = n / (rho * (y1 - y0))
    return (max(x_end - length, x_min), x_end, y0, y1)


def _forces(rng: np.random.Generator) -> dict:
    return {"social_factor": float(rng.uniform(2.0, 5.1)),
            "desired_factor": float(rng.uniform(1.0, 3.0))}


def _exit() -> Gate:
    return Gate(WIDTH + 2.0, MID - 8.0, MID + 8.0)


def bottleneck(rng: np.random.Generator) -> Scenario:
    width, x = float(rng.uniform(1.2, 5.0)), 48.0
    top, bottom = MID - 12.0, MID + 12.0
    walls = [(18.0, x, top, top), (18.0, x, bottom, bottom),
             *_wall_with_door(x, width, top, bottom)]
    n, rho = int(rng.integers(200, 701)), float(rng.uniform(2.0, 4.0))
    crowd = Stream(_packed(42.0, top + 1, bottom - 1, n, rho, 19.0),
                   (_door(x + 0.5, width), _exit()), n, float(rng.uniform(0.0, 6.0)))
    return Scenario("bottleneck", tuple(walls), (crowd,), **_forces(rng))


def counter_flow(rng: np.random.Generator) -> Scenario:
    half = float(rng.uniform(3.0, 7.0))
    top, bottom = MID - half, MID + half
    walls = ((10.0, 62.0, top, top), (10.0, 62.0, bottom, bottom))
    n, rate = int(rng.integers(40, 141)), float(rng.uniform(0.5, 4.0))
    gap = (top + BODY, bottom - BODY)
    east = Stream((2.0, 24.0, *gap), (Gate(62.0, *gap), Gate(WIDTH + 2, *gap)), n, rate, 1)
    west = Stream((48.0, 70.0, *gap), (Gate(10.0, *gap), Gate(-2.0, *gap)), n, rate, -1)
    return Scenario("counter_flow", walls, (east, west), **_forces(rng))


def merging(rng: np.random.Generator) -> Scenario:
    width, x = float(rng.uniform(2.0, 6.0)), 44.0
    top, bottom = MID - 16.0, MID + 16.0
    walls = [*_wall_with_door(x, width, top, bottom),
             (x, x + 16.0, MID - width / 2, MID - width / 2),
             (x, x + 16.0, MID + width / 2, MID + width / 2),
             (14.0, 30.0, MID, MID)]  # keeps the two streams apart before they meet
    gates = (_door(x + 0.5, width), _door(x + 16.0, width), _exit())
    rho = float(rng.uniform(2.0, 4.0))
    streams = []
    for y0, y1 in ((top + 1, MID - 2), (MID + 2, bottom - 1)):
        n = int(rng.integers(100, 351))
        streams.append(Stream(_packed(36.0, y0, y1, n, rho), gates, n,
                              float(rng.uniform(0.0, 3.0))))
    streams = tuple(streams)
    return Scenario("merging", tuple(walls), streams, **_forces(rng))


def funnel(rng: np.random.Generator) -> Scenario:
    width = float(rng.uniform(2.0, 5.0))  # the bridge
    top, bottom, mouth, end = MID - 12.0, MID + 12.0, 46.0, 62.0
    low, high = MID - width / 2, MID + width / 2
    walls = ((22.0, mouth, top, low), (22.0, mouth, bottom, high),
             (mouth, end, low, low), (mouth, end, high, high))
    n, rho = int(rng.integers(200, 701)), float(rng.uniform(2.0, 4.0))
    crowd = Stream(_packed(32.0, MID - 7.0, MID + 7.0, n, rho),
                   (_door(mouth, width), _door(end, width), _exit()), n,
                   float(rng.uniform(0.0, 6.0)))
    return Scenario("funnel", walls, (crowd,), **_forces(rng))


def panic(rng: np.random.Generator) -> Scenario:
    base = bottleneck(rng)
    return Scenario("panic", base.walls, base.streams, base.social_factor, base.desired_factor,
                    panic_at_s=float(rng.uniform(20.0, 50.0)),
                    panic_speedup=float(rng.uniform(1.5, 2.2)))


def pillar(rng: np.random.Generator) -> Scenario:
    """Held-out layout: a short wall stands in front of the door. Never in train or validation."""
    base = bottleneck(rng)
    pillar_x = 44.0
    half = float(rng.uniform(0.6, 1.5))
    walls = (*base.walls, (pillar_x, pillar_x, MID - half, MID + half))
    door = base.streams[0].gates[0]
    side = (Gate(pillar_x, MID - half - 2.5, MID - half - BODY), door, _exit())
    other = (Gate(pillar_x, MID + half + BODY, MID + half + 2.5), door, _exit())
    s = base.streams[0]
    streams = tuple(Stream(s.spawn, gates, s.initial // 2, s.rate / 2) for gates in (side, other))
    return Scenario("pillar", walls, streams, base.social_factor, base.desired_factor)


FAMILIES: dict[str, Callable[[np.random.Generator], Scenario]] = {
    "bottleneck": bottleneck, "counter_flow": counter_flow, "merging": merging,
    "funnel": funnel, "panic": panic,
}
HELD_OUT: dict[str, Callable[[np.random.Generator], Scenario]] = {"pillar": pillar}


def make(family: str, seed: int) -> Scenario:
    builder = {**FAMILIES, **HELD_OUT}[family]
    return builder(np.random.default_rng([seed, sorted({**FAMILIES, **HELD_OUT}).index(family)]))
