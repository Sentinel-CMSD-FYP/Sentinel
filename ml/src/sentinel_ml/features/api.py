"""The feature interface Tier 2 is written against (decision 0008).

A feature is a function ``fn(window) -> (rows, cols) float array`` (NaN where it cannot be
computed) plus the layers it reads. Teammates write theirs against this stub and register it
with ``@feature``; nothing else needs to change for the risk module to pick it up by name.

    @feature("convergence", needs=("flow",), owner="mahid")
    def convergence(w: Window) -> np.ndarray:
        ...                     # (rows, cols), NaN where unknown

Units: say them in the docstring. A feature must not read the clock, the disk or any state
outside ``w``, so replay and live give the same numbers (tests rely on it).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from sentinel_ml.features.window import Window

LAYERS = ("density", "flow", "tracks")


@dataclass(frozen=True)
class Feature:
    name: str
    needs: tuple[str, ...]
    fn: Callable[[Window], np.ndarray]
    owner: str = ""
    doc: str = ""

    def __call__(self, w: Window) -> np.ndarray:
        out = np.asarray(self.fn(w), dtype=float)
        if out.shape != (w.rows, w.cols):
            raise ValueError(f"feature {self.name!r} returned {out.shape}, expected "
                             f"{(w.rows, w.cols)}")
        return out


FEATURES: dict[str, Feature] = {}


def feature(name: str, needs: tuple[str, ...], owner: str = ""):
    """Decorator: register ``fn`` as feature ``name`` reading the layers in ``needs``."""
    bad = [n for n in needs if n not in LAYERS]
    if bad:
        raise ValueError(f"unknown layers {bad}; known: {LAYERS}")

    def wrap(fn: Callable[[Window], np.ndarray]):
        if name in FEATURES:
            raise ValueError(f"feature {name!r} is already registered")
        FEATURES[name] = Feature(name, tuple(needs), fn, owner, (fn.__doc__ or "").strip())
        return fn

    return wrap


def compute(names: list[str], w: Window) -> dict[str, np.ndarray]:
    """The named features on a window, each ``(rows, cols)``."""
    unknown = [n for n in names if n not in FEATURES]
    if unknown:
        raise KeyError(f"unknown features {unknown}; registered: {sorted(FEATURES)}")
    return {n: FEATURES[n](w) for n in names}


def layers_needed(names: list[str]) -> tuple[str, ...]:
    return tuple(x for x in LAYERS if any(x in FEATURES[n].needs for n in names))
