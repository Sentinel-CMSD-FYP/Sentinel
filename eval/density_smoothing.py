"""Decision 0045: the rule's density as a trailing mean over 1, 2, 3 or 5 ticks, on CroHD.

Model A's zone densities come from the product's ``FeatureEngine`` (``risk.yaml``) on the CroHD
clips of 0041; the truth is the annotated heads, averaged over the 25 frames up to each tick and
turned into a density by the same ``zones.density`` call. Choice on HT21-01 to 03, test HT21-04.

    python eval/density_smoothing.py --out data/outputs/density_smoothing/result.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import risk_metrics as M

CLIPS = ROOT / "data" / "crohd" / "clips"
GT = ROOT / "data" / "crohd" / "HT21" / "train"
CANDIDATES = (1, 2, 3, 5)
VAL, TEST = ("01", "02", "03"), ("04",)
FIRST = max(CANDIDATES) - 1  # compare every candidate on the same ticks
P = M.Protocol()


def scene(n: str) -> dict:
    """A's density and validity per tick, and the true density, in the product's geometry."""
    from sentinel_ml.features import FeatureConfig
    from sentinel_ml.features import zones as Z
    from sentinel_ml.features.engine import FeatureEngine, Layers
    from sentinel_ml.features.units import POOL_BELOW_M2, ground_for
    from sentinel_ml.pipeline.registry import CONFIGS

    d = CLIPS / f"crohd{n}"
    meta = json.loads((d / "clip.json").read_text())
    lay = json.loads((d / "layers" / "density.json").read_text())
    fl = json.loads((d / "layers" / "flow.json").read_text())
    cfg = FeatureConfig.from_yaml(CONFIGS / "risk.yaml")
    size, nf = meta["frame_size"], meta["n_frames"]
    ground = ground_for(tuple(size), meta.get("camera"), cfg.assumed_altitude_m, cfg.assumed_hfov_deg)
    eng = FeatureEngine(cfg, ground, meta["fps"])
    layers = Layers(lay["frames"], fl["frames"], None, flow_units=fl["units"],
                    density_max_age=lay["max_age_frames"], flow_max_age=cfg.every, flow_gap=5)
    gt = np.loadtxt(GT / f"HT21-{n}" / "gt" / "gt.txt", delimiter=",")
    fr = gt[:, 0].astype(int) - 1
    r = np.clip(((gt[:, 3] + gt[:, 5] / 2) * cfg.rows // size[1]).astype(int), 0, cfg.rows - 1)
    c = np.clip(((gt[:, 2] + gt[:, 4] / 2) * cfg.cols // size[0]).astype(int), 0, cfg.cols - 1)
    heads = np.zeros((nf, cfg.rows, cfg.cols))
    np.add.at(heads, (fr, r, c), 1)
    dens, ok, truth = [], [], []
    for t in range(cfg.tick_offset, nf, cfg.every):
        step = eng.step(t, layers)
        dens.append(step.tick.values["density"])
        ok.append(step.tick.valid["density"])
        g = ground.for_frame(t)
        people = heads[max(0, t - cfg.every + 1):t + 1].mean(0)
        tv, tok = Z.density(people, np.ones(people.shape, bool), g.zone_area_m2(cfg.rows, cfg.cols),
                            POOL_BELOW_M2 if g.fit is not None else 0.0)
        truth.append(np.where(tok, tv, np.nan))
    return {"a": np.array(dens), "ok": np.array(ok), "truth": np.array(truth)}


def smoothed(a: np.ndarray, ok: np.ndarray, k: int) -> np.ndarray:
    from sentinel_ml.risk.rule import smooth_density

    out = np.zeros(a.shape)
    for t in range(len(a)):
        out[t] = smooth_density(np.where(ok[:t + 1], a[:t + 1], np.nan), ok[:t + 1], k)[0]
    return out


def measure(scenes: dict, names: tuple, k: int) -> dict:
    err, err_dense, bias, runs = [], [], [], {4.0: [], 5.0: []}
    for n in names:
        s = scenes[n]
        d = smoothed(s["a"], s["ok"], k)
        use = s["ok"] & np.isfinite(s["truth"])
        use[:FIRST] = False
        diff = (d - s["truth"])[use]
        err.append(np.abs(diff))
        bias.append(diff)
        err_dense.append(np.abs(diff[s["truth"][use] >= 2.0]))
        for lvl, rs in runs.items():
            rs.append(M.Run(np.nan_to_num(s["truth"]) >= lvl, np.where(use, np.clip(d / lvl, 0, 1), 0.0), use))
    out = {"mae": float(np.concatenate(err).mean()), "bias": float(np.concatenate(bias).mean()),
           "mae_dense": float(np.concatenate(err_dense).mean()) if sum(map(len, err_dense)) else None,
           "dense_zone_ticks": int(sum(map(len, err_dense))), "zone_ticks": int(sum(map(len, err)))}
    for lvl, rs in runs.items():
        ev = M.evaluate(rs, 1.0, 3, P)
        out[f"ap_{lvl:g}"] = M.auprc(rs, P)
        out[f"shipped_rule_{lvl:g}"] = {k2: ev[k2] for k2 in ("events", "detected", "true_alerts", "false_alerts", "event_recall",
                                                             "alert_precision", "event_f1", "median_lead_time_s")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    scenes = {n: scene(n) for n in VAL + TEST}
    val = {k: measure(scenes, VAL, k) for k in CANDIDATES}
    for k, v in val.items():
        print("val", k, json.dumps({x: v[x] for x in ("mae", "mae_dense", "bias", "ap_4", "ap_5", "dense_zone_ticks")}), flush=True)
    base_ap = val[1]["ap_4"]
    allowed = [k for k in CANDIDATES if base_ap is None or (val[k]["ap_4"] or 0) >= 0.9 * base_ap]
    best = min(allowed, key=lambda k: val[k]["mae_dense"])
    chosen = min(k for k in allowed if val[k]["mae_dense"] <= 1.02 * val[best]["mae_dense"])
    print("chosen on validation:", chosen, flush=True)
    test = {k: measure(scenes, TEST, k) for k in sorted({1, chosen})}
    for k, v in test.items():
        print("test", k, json.dumps(v), flush=True)
    adopt = chosen > 1 and test[chosen]["mae_dense"] < test[1]["mae_dense"] and (test[chosen]["ap_5"] or 0) >= (test[1]["ap_5"] or 0)
    print("adopt:", adopt)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"protocol": "decision 0045", "validation": val, "chosen": chosen, "test": test,
                                 "adopt": adopt}, indent=1) + "\n")


if __name__ == "__main__":
    main()
