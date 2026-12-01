"""The flag log: every alert of a risk layer with the features that caused it (FR5).

An alert is one zone flagged on consecutive risk ticks. Its reasons are the ``why_<feature>``
contributions of the layer at the first flagged tick, largest first; only features that actually
pushed the score up are listed, so a reason is never made up. Zones are (row, col), row 0 at the
top; times are ``frame / fps`` in seconds.

    python -m sentinel_ml.risk.alerts --layer <clip>/layers/risk.json --fps 25 --out alerts.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TOP_K = 3


def reasons(sample: dict, row: int, col: int, top_k: int = TOP_K) -> list[dict]:
    """``[{"feature", "contribution"}]`` of one zone at one tick, largest contribution first."""
    found = [(name.removeprefix("why_"), values[row][col]) for name, values in sample.items()
             if name.startswith("why_")]
    found = sorted((f for f in found if f[1] > 0), key=lambda f: (-f[1], f[0]))
    return [{"feature": name, "contribution": value} for name, value in found[:top_k]]


def alerts_from_layer(layer: dict, fps: float, top_k: int = TOP_K) -> list[dict]:
    """All alerts of a ``risk`` layer, by start frame, then row and column.

    A missing tick ends an alert. ``peak_risk`` is the highest risk while it lasted. ``end_frame``
    is the last flagged tick; ``open`` is True if that is the layer's last tick.
    """
    if layer.get("layer") != "risk":
        raise ValueError("not a risk layer")
    if not fps > 0:
        raise ValueError("fps must be positive")
    every = layer["max_age_frames"]
    ticks = sorted(layer["frames"], key=int)
    active: dict[tuple[int, int], dict] = {}
    done: list[dict] = []
    previous = None
    for key in ticks:
        frame, sample = int(key), layer["frames"][key]
        if previous is not None and frame - previous != every:
            done += active.values()
            active = {}
        previous = frame
        for r, line in enumerate(sample["flag"]):
            for c, flag in enumerate(line):
                alert = active.get((r, c))
                if not flag:
                    if alert is not None:
                        done.append(active.pop((r, c)))
                    continue
                risk = sample["risk"][r][c]
                if alert is None:
                    active[(r, c)] = {"zone": [r, c], "start_frame": frame,
                                      "start_s": round(frame / fps, 2), "end_frame": frame,
                                      "peak_risk": risk, "reasons": reasons(sample, r, c, top_k),
                                      "open": False}
                else:
                    alert["end_frame"] = frame
                    alert["peak_risk"] = max(alert["peak_risk"], risk)
    for alert in active.values():
        alert["open"] = True
        done.append(alert)
    return sorted(done, key=lambda a: (a["start_frame"], a["zone"]))


def document(layer: dict, fps: float) -> dict:
    """The alerts file: what produced the alerts, then the alerts."""
    keys = ("clip_id", "scorer", "geometry", "threshold", "persist_ticks", "window_ticks")
    return {**{k: layer.get(k) for k in keys}, "fps": fps,
            "alerts": alerts_from_layer(layer, fps)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--layer", type=Path, required=True)
    p.add_argument("--fps", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    doc = document(json.loads(a.layer.read_text()), a.fps)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{len(doc['alerts'])} alerts written to {a.out}")


if __name__ == "__main__":
    main()
