"""Run a scenario with PySocialForce 1.1.2 (MIT), one simulation step per video frame.

The library moves a fixed set of agents. People appearing and leaving is done here by editing its
state arrays between steps (``peds.initial_speeds`` and ``peds._state``), which is tied to that
version. It has no body contact force, so ``separate`` adds a hard-core one (decision 0040).

Needs ``pip install -e "ml[sim]"``.
"""

from __future__ import annotations

import contextlib
import logging
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .scenarios import Scenario, Stream

FPS = 25.0
PLACE_MIN_M = 0.21  # nearest a new person may be placed to another; ``separate`` does the rest
MIN_SPACING_M = 0.30  # hard-core contact: no two people closer than this (assumed, 0027 12.3)
CONTACT_PASSES = 12
SPEED_MEAN, SPEED_SD = 1.34, 0.26  # free walking speed, m/s (Weidmann, as used by Helbing)
MAX_PEOPLE = 1200  # one 45.6 m2 zone at 5 people/m2 holds about 228 (decision 0027, 12.2)


@dataclass(frozen=True)
class Frame:
    ids: np.ndarray  # (n,) int, never reused within a run
    xy: np.ndarray  # (n, 2) metres


class Crowd:
    """The people of one run and their waypoints."""

    def __init__(self, scenario: Scenario, rng: np.random.Generator) -> None:
        self.scenario, self.rng = scenario, rng
        self.ids = np.zeros(0, int)
        self.stream = np.zeros(0, int)
        self.gate = np.zeros(0, int)
        self.next_id = 1
        self.owed = [0.0] * len(scenario.streams)  # people due to appear, fractional

    def new(self, index: int, count: int, existing: np.ndarray) -> np.ndarray:
        """State rows (x, y, vx, vy, goal x, goal y) of up to ``count`` new people.

        A place closer than ``PLACE_MIN_M`` to somebody is not used.
        """
        s: Stream = self.scenario.streams[index]
        x0, x1, y0, y1 = s.spawn
        taken = existing
        rows = []
        for _ in range(count):
            if len(self.ids) >= MAX_PEOPLE:
                break
            for _try in range(60):
                p = np.array([self.rng.uniform(x0, x1), self.rng.uniform(y0, y1)])
                if not len(taken) or np.min(np.hypot(*(taken - p).T)) >= PLACE_MIN_M:
                    break
            else:
                continue
            goal = np.array([s.gates[0].x,
                             self.rng.uniform(s.gates[0].y_min, s.gates[0].y_max)])
            direction = goal - p
            direction /= max(np.linalg.norm(direction), 1e-6)
            # the library caps speed at 1.3 times the initial speed
            speed = np.clip(self.rng.normal(SPEED_MEAN, SPEED_SD), 0.6, 2.0) / 1.3
            rows.append([*p, *(direction * speed), *goal])
            taken = np.vstack([taken, p]) if len(taken) else p[None]
            self.ids = np.append(self.ids, self.next_id)
            self.stream = np.append(self.stream, index)
            self.gate = np.append(self.gate, 0)
            self.next_id += 1
        return np.asarray(rows, float).reshape(-1, 6)

    def advance(self, state: np.ndarray) -> np.ndarray:
        """Give people who passed a waypoint the next one. Returns who stays (bool)."""
        keep = np.ones(len(state), bool)
        for i, (si, gi) in enumerate(zip(self.stream, self.gate, strict=True)):
            s = self.scenario.streams[si]
            if s.direction * (state[i, 0] - s.gates[gi].x) < -0.3:
                continue
            if gi + 1 >= len(s.gates):
                keep[i] = False
                continue
            gate = s.gates[gi + 1]
            self.gate[i] = gi + 1
            state[i, 4:6] = gate.x, self.rng.uniform(gate.y_min, gate.y_max)
        return keep

    def drop(self, keep: np.ndarray) -> None:
        self.ids, self.stream, self.gate = self.ids[keep], self.stream[keep], self.gate[keep]


def separate(pos: np.ndarray, min_spacing: float = MIN_SPACING_M,
             passes: int = CONTACT_PASSES) -> np.ndarray:
    """Push apart people closer than ``min_spacing`` (a simple body contact; metres, (N, 2)).

    PySocialForce has no contact force, so without this a dense crowd overlaps (decision 0040).
    Each pass moves both people of every too-close pair half the overlap along their line; a few
    passes settle most overlaps. Positions are changed, velocities are not. Returns a new array.
    """
    pos = np.array(pos, float)
    for _ in range(passes):
        pairs = cKDTree(pos).query_pairs(min_spacing, output_type="ndarray")
        if not len(pairs):
            break
        a, b = pairs[:, 0], pairs[:, 1]
        delta = pos[a] - pos[b]
        dist = np.hypot(delta[:, 0], delta[:, 1])
        # two people on the same spot are pushed apart along an arbitrary fixed direction
        same = dist < 1e-9
        delta[same], dist[same] = (1.0, 0.0), 1.0
        push = (0.5 * (min_spacing - np.where(same, 0.0, dist)) / dist)[:, None] * delta
        np.add.at(pos, a, push)
        np.add.at(pos, b, -push)
    return pos


def _library():
    """Import PySocialForce without letting it turn on debug logging for the whole program."""
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    logging.disable(logging.INFO)
    try:
        # the library also opens "file.log" in the current folder when imported
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
            import pysocialforce
    finally:
        logging.disable(logging.NOTSET)
        for handler in set(root.handlers) - set(handlers):
            handler.close()
        root.handlers[:] = handlers
        root.setLevel(level)
    for name in ("numba", "matplotlib"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return pysocialforce


def simulate(scenario: Scenario, seed: int, seconds: float) -> Iterator[Frame]:
    """Yield one ``Frame`` per video frame, ``round(seconds * FPS)`` of them."""
    psf = _library()

    dt = 1.0 / FPS
    rng = np.random.default_rng(seed)
    crowd = Crowd(scenario, rng)
    state = np.zeros((0, 6))
    for i, s in enumerate(scenario.streams):
        state = np.vstack([state, crowd.new(i, s.initial, state[:, :2])])
    state[:, :2] = separate(state[:, :2])
    if len(state) < 2:
        raise ValueError("a run needs at least two people at the start")
    sim = psf.Simulator(state[:2].copy(), obstacles=[list(w) for w in scenario.walls])
    sim.config.from_dict({"scene": {"enable_group": False},
                          "social_force": {"factor": scenario.social_factor},
                          "desired_force": {"factor": scenario.desired_factor}})
    sim.scene_config = sim.config.sub_config("scene")
    sim.peds.step_width = dt
    sim.forces = sim.make_forces(sim.config)

    def put(rows: np.ndarray, initial: np.ndarray) -> None:
        full = np.column_stack([rows[:, :6], np.full(len(rows), sim.peds.default_tau)])
        sim.peds.initial_speeds = initial
        sim.peds.ped_states = []
        sim.peds.state = full

    put(state, np.hypot(state[:, 2], state[:, 3]))
    panicking = False
    for step in range(round(seconds * FPS)):
        if scenario.panic_at_s is not None and not panicking and step * dt >= scenario.panic_at_s:
            panicking = True
            put(sim.peds.state, sim.peds.initial_speeds * scenario.panic_speedup)
        yield Frame(crowd.ids.copy(), sim.peds.pos().copy())
        sim.step_once()
        rows, initial = sim.peds.state.copy(), sim.peds.initial_speeds
        rows[:, :2] = separate(rows[:, :2])
        keep = crowd.advance(rows)
        if keep.sum() < 2:  # the library needs two agents; keep the last two where they are
            keep[:] = True
        crowd.drop(keep)
        rows, initial = rows[keep, :6], initial[keep]
        for i, s in enumerate(scenario.streams):
            crowd.owed[i] += s.rate * dt
            due = int(crowd.owed[i])
            if due:
                crowd.owed[i] -= due
                added = crowd.new(i, due, rows[:, :2])
                if len(added):
                    speed = np.hypot(added[:, 2], added[:, 3])
                    rows = np.vstack([rows, added])
                    initial = np.append(initial,
                                        speed * (scenario.panic_speedup if panicking else 1.0))
        put(rows, initial)
