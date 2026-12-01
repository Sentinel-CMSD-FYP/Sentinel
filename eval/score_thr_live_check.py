"""Val-only check of the live per-clip score threshold (decision 0018).

Runs the tracker with ``adaptive_r`` (causal running median) on the val clips and compares it
with the reference (fixed 0.35) and offline C from ``eval/score_thr_candidates.py``. Acceptance
rule fixed in decision 0018: mean filtered (>= 45 frames) count error at most 1.0 point above
offline C and mean GT-people coverage >= 0.88. Refuses the test split.

    python eval/score_thr_live_check.py --config ml/configs/score_thr_candidates.yaml
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import yaml
from score_thr_candidates import evaluate
from tracker_experiments import check_val_only, load_val_inputs

from sentinel_ml.tracking import TrackerConfig


def accept(live: dict, offline_c: dict, guard_points: float, min_coverage: float) -> bool:
    """The acceptance rule of decision 0018."""
    return (live["mean_err_pct_min_len"] <= offline_c["mean_err_pct_min_len"] + guard_points
            and live["mean_coverage"] >= min_coverage)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--root", type=Path, help="dataset root; overrides data_config")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    check_val_only(Path(cfg["points_dir"]))
    if args.root:
        data_cfg = yaml.safe_load(Path(cfg["data_config"]).read_text())
        data_cfg["root"] = str(args.root)
        tmp = Path(cfg["out_dir"]) / "_data_config.yaml"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(yaml.safe_dump(data_cfg))
        cfg["data_config"] = str(tmp)
    prev = json.loads((Path(cfg["out_dir"]) / "results.json").read_text())
    base = TrackerConfig(**yaml.safe_load(Path(cfg["tracker_config"]).read_text())["tracker"])
    live_cfg = replace(base, score_thr=float(cfg["cap"]), adaptive_r=float(prev["r"]),
                       adaptive_floor=float(cfg["floor"]), adaptive_frames=int(cfg["n_frames"]))
    docs, gts = load_val_inputs(cfg)
    live = evaluate(docs, gts, live_cfg, {c: float(cfg["cap"]) for c in docs},
                    int(cfg["min_len_frames"]))
    ok = accept(live, prev["results"]["C"], float(cfg["guard_points"]), float(cfg["min_coverage"]))
    print("DroneCrowd val, 10 clips, frozen tracker (B trained on these clips)")
    print("name        err% all  err% >=45  ids/person  coverage")
    rows = (("reference", prev["results"]["reference"]), ("offline C", prev["results"]["C"]),
            ("live C", live))
    for name, v in rows:
        print(f"{name:<11} {v['mean_err_pct']:8.1f}  {v['mean_err_pct_min_len']:9.1f}  "
              f"{v['ids_per_person']:10.2f}  {v['mean_coverage']:8.3f}")
    print(f"\nACCEPTED by the rule of decision 0018: {ok}")
    out = Path(cfg["out_dir"]) / "live_check.json"
    out.write_text(json.dumps({"split": "val", "live": live, "accepted": ok,
                               "note": "val only; B trained on these clips"}, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
