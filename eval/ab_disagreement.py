"""A against B zone disagreement on DroneCrowd validation (decision 0034). Refuses test.

The check of decision 0022: "if A reports many people in a zone and B almost none, B is marked
unreliable for that zone and the count is not taken from B". Whether that helps depends on who is
right where the two disagree, so this script takes the samples saved by ``risk_proxy.py extract``
and, for a grid of "A at least a_min people" and "B at most share of A", counts the zone ticks
that disagree and compares each model's count with the annotation there.

    python eval/ab_disagreement.py --samples data/outputs/risk_proxy/val_samples.json \\
        --out data/outputs/risk_proxy/ab_disagreement_val.json

Reading: if the mean absolute error of A is higher than B's where they disagree, the annotation
sides with B and trusting A there (the check) makes the count worse.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import risk_proxy as P

A_MIN = (3, 5, 8, 12)  # people A reports in the zone
B_SHARE = (0.1, 0.25, 0.5)  # B reports at most this share of A's count


def zone_arrays(clips: list[dict], checkpoint: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A's, B's and the annotated people per zone and tick, each (zone ticks, rows, cols)."""
    a, b, g = [], [], []
    for clip in clips:
        size = tuple(clip["frame_size"])
        for t in P.tick_frames(clip["n_frames"]):
            a.append(np.asarray(clip["density"][str(t // P.EVERY * P.EVERY)]["density"], float))
            b.append(P.bin_points(clip["points"][checkpoint][str(t)], size))
            g.append(np.asarray(clip["gt_counts"][str(t)], float))
    return np.stack(a), np.stack(b), np.stack(g)


def disagreement_table(a: np.ndarray, b: np.ndarray, g: np.ndarray) -> list[dict]:
    rows = []
    for a_min in A_MIN:
        for share in B_SHARE:
            m = (a >= a_min) & (b <= share * a)
            n = int(m.sum())
            rows.append({"a_min": a_min, "b_max_share": share, "zone_ticks": n,
                         "mae_a": float(np.abs(a - g)[m].mean()) if n else None,
                         "mae_b": float(np.abs(b - g)[m].mean()) if n else None,
                         "mean_annotated": float(g[m].mean()) if n else None,
                         "mean_a": float(a[m].mean()) if n else None,
                         "mean_b": float(b[m].mean()) if n else None})
    return rows


def summarise(clips: list[dict]) -> dict:
    out = {"clips": len(clips), "checkpoints": {}}
    for ckpt in clips[0]["points"]:
        a, b, g = zone_arrays(clips, ckpt)
        out["checkpoints"][ckpt] = {"mae_a_all_zones": float(np.abs(a - g).mean()),
                                    "mae_b_all_zones": float(np.abs(b - g).mean()),
                                    "zone_ticks": int(g.size),
                                    "disagreements": disagreement_table(a, b, g)}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = json.loads(a.samples.read_text())
    if data.get("split") != "val":
        raise SystemExit("this analysis is tuned on val only; it refuses other splits")
    result = {"split": "val", **summarise(data["clips"])}
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    for ckpt, r in result["checkpoints"].items():
        print(f"{ckpt}: zone MAE A {r['mae_a_all_zones']:.3f}, B {r['mae_b_all_zones']:.3f}")
        for row in r["disagreements"]:
            if row["zone_ticks"]:
                print(f"  A >= {row['a_min']}, B <= {row['b_max_share']} of A: "
                      f"{row['zone_ticks']} zone ticks, MAE A {row['mae_a']:.2f} B {row['mae_b']:.2f}")


if __name__ == "__main__":
    main()
