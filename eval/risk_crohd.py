"""Models G and F against the rule on CroHD (decision 0041): dense video with counted heads.

Inputs per scene (clips made by `ingest_clip` and `run_models --modules density,flow` under
CLIPS_ROOT=data/crohd/clips, ground scale measured from people): Model A's zone counts, model D's
flow, the measured zone areas. Truth: the annotated heads of `data/crohd/HT21/train/HT21-0n`.

* density over at least 9 m2 (smallest square neighbourhood 1, 3, 5 or 7 zones), the same rule for
  the label (heads, mean over the 25 frames of a tick) and for the features (A's counts);
* label, events and metrics of protocol 0027 (`risk_metrics.py`): critical 5 per m2, sustain 3,
  merge gap 3, horizon 10 ticks;
* leave one scene out; threshold and persistence chosen on validation (last 30 percent of each
  training scene, gap 10 ticks) by event F1; each test scene scored once;
* `--oracle`: the same with the true head counts as input (an upper bound, measurement only).

    python eval/risk_crohd.py --out data/outputs/risk_crohd/result.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import risk_metrics as M

CLIPS = ROOT / "data" / "crohd" / "clips"
GT = ROOT / "data" / "crohd" / "HT21" / "train"
SCENES = ("01", "02", "03", "04")
R, C, EVERY, OFFSET = 9, 16, 25, 5
CRIT, MIN_AREA, KS = 5.0, 9.0, (1, 3, 5, 7)
P = M.Protocol()  # sustain 3, merge gap 3, horizon 10 ticks, 1 s per tick
FLOW_COLS = ("speed_mean", "speed_var", "convergence", "counter_flow")
TRAIN_SHARE, GAP = 0.7, P.horizon
THRESHOLDS = np.round(np.arange(0.05, 1.0001, 0.025), 3)


def box_sum(a: np.ndarray, k: int) -> np.ndarray:
    """Sum over a k x k neighbourhood of each zone (cut at the border)."""
    if k == 1:
        return a.copy()
    h = k // 2
    p = np.pad(a, h)
    return sum(p[i:i + R, j:j + C] for i in range(k) for j in range(k))


def neighbourhoods(area: np.ndarray) -> np.ndarray:
    """Per zone, the smallest k in KS whose neighbourhood ground area is at least MIN_AREA m2."""
    a = np.nan_to_num(area, nan=0.0)
    k = np.full((R, C), KS[-1])
    for kk in reversed(KS):
        k = np.where(box_sum(a, kk) >= MIN_AREA, kk, k)
    return k


def nb_density(counts: np.ndarray, area: np.ndarray, kmap: np.ndarray) -> np.ndarray:
    """People per m2 over each zone's neighbourhood; NaN where the zone has no known area."""
    a = np.nan_to_num(area, nan=0.0)
    out = np.full((R, C), np.nan)
    for k in KS:
        m = kmap == k
        if m.any():
            out[m] = (box_sum(counts, k) / np.maximum(box_sum(a, k), 1e-9))[m]
    return np.where(np.isfinite(area) & (area > 0), out, np.nan)


def scene(n: str) -> dict:
    """Per tick arrays of one scene: A counts, true counts, areas, flow features, zone width."""
    from risk_g_f_v3 import G_COLS, engine_features
    from sentinel_ml.features import FeatureConfig
    from sentinel_ml.features.units import ground_for

    d = CLIPS / f"crohd{n}"
    meta = json.loads((d / "clip.json").read_text())
    lay = json.loads((d / "layers" / "density.json").read_text())
    fl = json.loads((d / "layers" / "flow.json").read_text())
    size, fps, nf = meta["frame_size"], meta["fps"], meta["n_frames"]
    feats, ticks = engine_features(lay["frames"], fl["frames"], fl["units"], fps, size, meta.get("camera"),
                                   nf, lay["max_age_frames"])
    flow = feats[:, :, [G_COLS.index(c) for c in FLOW_COLS]].reshape(len(ticks), R, C, len(FLOW_COLS))
    cfg = FeatureConfig()
    ground = ground_for(tuple(size), meta.get("camera"), cfg.assumed_altitude_m, cfg.assumed_hfov_deg)
    keys = sorted(int(k) for k in lay["frames"])
    gt = np.loadtxt(GT / f"HT21-{n}" / "gt" / "gt.txt", delimiter=",")
    fr = gt[:, 0].astype(int) - 1  # video frame index
    gr = np.clip(((gt[:, 3] + gt[:, 5] / 2) * R // size[1]).astype(int), 0, R - 1)
    gc = np.clip(((gt[:, 2] + gt[:, 4] / 2) * C // size[0]).astype(int), 0, C - 1)
    per_frame = np.zeros((nf, R, C))
    np.add.at(per_frame, (fr, gr, gc), 1)
    a_cnt, t_cnt, area, zone_w = [], [], [], []
    for t in ticks:
        k = max([x for x in keys if x <= t and t - x <= lay["max_age_frames"]], default=None)
        s = lay["frames"][str(k)] if k is not None else None
        a_cnt.append(np.where(np.asarray(s["valid"], bool), np.asarray(s["density"], float), np.nan)
                     if s else np.full((R, C), np.nan))
        t_cnt.append(per_frame[max(0, t - EVERY + 1):t + 1].mean(0))
        g = ground.for_frame(t)
        area.append(g.zone_area_m2(R, C))
        zone_w.append(g.cell_size_m(R, C)[0])
    return {"scene": n, "ticks": np.array(ticks), "a": np.array(a_cnt), "truth": np.array(t_cnt),
            "area": np.array(area), "zone_w": np.array(zone_w), "flow": flow,
            "camera": "measured" if meta.get("camera", {}).get("scale_fits") else "assumed"}


def features(sc: dict, source: str) -> dict:
    """Density over the neighbourhoods (from A or from the truth), features of G and F, baselines."""
    n = len(sc["ticks"])
    dens = np.stack([nb_density(np.nan_to_num(sc[source][i]), sc["area"][i], neighbourhoods(sc["area"][i]))
                     if np.isfinite(sc[source][i]).any() else np.full((R, C), np.nan) for i in range(n)])
    truth = np.stack([nb_density(sc["truth"][i], sc["area"][i], neighbourhoods(sc["area"][i])) for i in range(n)])
    trend = np.full_like(dens, np.nan)
    trend[2:] = (dens[2:] - dens[:-2]) / (2 * P.tick_s)  # slope over the last 3 ticks, per s
    grad = np.full_like(dens, np.nan)
    for i in range(n):
        p = np.pad(dens[i], 1, constant_values=np.nan)
        nb = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
        with np.errstate(all="ignore"):
            grad[i] = np.nanmax(np.abs(nb - dens[i]), axis=0) / sc["zone_w"][i]
    lvl = CRIT
    g = np.concatenate([np.stack([dens / lvl, trend / lvl, grad / lvl], -1), sc["flow"]], -1)
    lag1 = np.concatenate([np.full((1, R, C), np.nan), dens[:-1]]) / lvl
    lag2 = np.concatenate([np.full((2, R, C), np.nan), dens[:-2]]) / lvl
    nbr = np.stack([maximum_filter(np.nan_to_num(x), size=3) for x in dens]) / lvl
    glob = np.broadcast_to(np.nanmean(dens.reshape(n, -1), 1)[:, None, None], dens.shape) / lvl
    f = np.concatenate([np.stack([dens / lvl, lag1, lag2], -1), g[..., 1:], nbr[..., None], glob[..., None]], -1)
    scored = np.isfinite(dens) & np.isfinite(trend)
    rule = np.clip(np.nan_to_num(dens) / lvl, 0, 1)
    proj = np.clip(np.nan_to_num(dens + trend * P.horizon * P.tick_s) / lvl, 0, 1)
    critical = truth >= CRIT
    label, use = np.zeros((n, R, C), bool), np.zeros((n, R, C), bool)
    for r in range(R):
        for c in range(C):
            label[:, r, c], use[:, r, c] = M.labels(critical[:, r, c], P)
    return {"G": g, "F": f, "rule": rule, "rule_projection": proj, "scored": scored,
            "critical": critical, "label": label, "use": use & scored, "truth": truth, "dens": dens}


def fit(X: np.ndarray, y: np.ndarray, kind: str):
    import xgboost as xgb

    depth, trees = (2, 300) if kind == "G" else (2, 100)  # decision 0038, not tuned again
    spw = max(1.0, float((y == 0).sum() / max(1, (y == 1).sum()))) ** 0.5
    return xgb.XGBClassifier(n_estimators=trees, max_depth=depth, learning_rate=0.08, subsample=0.8,
                             colsample_bytree=0.9, min_child_weight=10, reg_lambda=2.0, scale_pos_weight=spw,
                             eval_metric="aucpr", random_state=0, n_jobs=8).fit(X, y)


def run_of(fe: dict, risk: np.ndarray, sl: slice) -> M.Run:
    return M.Run(critical=fe["critical"][sl], risk=np.where(fe["scored"][sl], risk[sl], 0.0), scored=fe["scored"][sl])


def pick(runs: list, risk_runs: list) -> dict:
    """Threshold and persistence with the highest event F1 on the validation runs."""
    best = None
    for thr in THRESHOLDS:
        for k in (1, 3):
            res = M.evaluate([M.Run(r.critical, rr, r.scored) for r, rr in zip(runs, risk_runs, strict=True)], thr, k, P)
            key = (-1 if res["event_f1"] is None else res["event_f1"], -1 if res["event_recall"] is None else res["event_recall"])
            if best is None or key > best[0]:
                best = (key, {"threshold": float(thr), "persist": k, "val": res})
    return best[1]


def zone_tick(fe: dict, risk: np.ndarray, thr: float) -> dict:
    y, m = fe["label"][fe["use"]], fe["use"]
    s = risk[m]
    p = s >= thr
    tp = int((p & y).sum())
    pr = tp / p.sum() if p.sum() else None
    rc = tp / y.sum() if y.sum() else None
    f1 = 2 * pr * rc / (pr + rc) if pr and rc else (0.0 if pr is not None and rc is not None else None)
    return {"rows": int(m.sum()), "positives": int(y.sum()), "precision": pr, "recall": rc, "f1": f1,
            "ap": M.average_precision(y, s)}


def experiment(scenes: dict, source: str) -> dict:
    fes = {n: features(sc, source) for n, sc in scenes.items()}
    scorers = ("shipped_rule", "rule", "rule_projection", "G", "F")
    out = {"folds": {}, "pooled_test": {}}
    test_counts = {s: [] for s in scorers}
    for test in SCENES:
        train = [n for n in SCENES if n != test]
        cut = {n: int(TRAIN_SHARE * len(scenes[n]["ticks"])) for n in train}
        risks = {n: {"shipped_rule": fes[n]["rule"], "rule": fes[n]["rule"], "rule_projection": fes[n]["rule_projection"]} for n in SCENES}
        info = {}
        for kind in ("G", "F"):
            X, y = [], []
            for n in train:
                fe = fes[n]
                m = fe["use"].copy()
                m[max(0, cut[n] - GAP):] = False
                X.append(fe[kind][m])
                y.append(fe["label"][m])
            X, y = np.concatenate(X), np.concatenate(y)
            info[kind] = {"train_rows": len(y), "train_positives": int(y.sum())}
            model = fit(X, y, kind) if y.any() and (~y).any() else None
            for n in SCENES:
                fe = fes[n]
                flat = fe[kind].reshape(-1, fe[kind].shape[-1])
                risks[n][kind] = (model.predict_proba(flat)[:, 1].reshape(fe["scored"].shape) if model is not None
                                  else np.zeros(fe["scored"].shape))
        val_events = sum(len(M.events(fes[n]["critical"][cut[n]:, r, c], P)) for n in train for r in range(R) for c in range(C))
        fold = {"train_scenes": train, "test_scene": test, "train": info, "val_events": val_events,
                "threshold_choice": "by validation event F1" if val_events else "undefined: no event in validation, lowest threshold taken", "scorers": {}}
        for s in scorers:
            vr = [run_of(fes[n], risks[n][s], slice(cut[n], None)) for n in train]
            if s == "shipped_rule":  # decision 0023 as shipped: risk 1.0 at the critical density, 3 ticks
                op = {"threshold": 1.0, "persist": 3, "val": M.evaluate(vr, 1.0, 3, P)}
            else:
                op = pick(vr, [r.risk for r in vr])
            tr = run_of(fes[test], risks[test][s], slice(None))
            cnt = M.count_run(tr, M.flags_from(tr, op["threshold"], op["persist"]), P)
            test_counts[s].append(cnt)
            fold["scorers"][s] = {"threshold": op["threshold"], "persist": op["persist"],
                                  "val_event_f1": op["val"]["event_f1"], "test": M.summarise([cnt]),
                                  "test_zone_tick": zone_tick(fes[test], risks[test][s], op["threshold"])}
            fold["scorers"][s]["test"].pop("lead_times_s", None)
        out["folds"][test] = fold
    for s in scorers:
        pooled = M.summarise(test_counts[s])
        pooled.pop("lead_times_s", None)
        f1s = [out["folds"][t]["scorers"][s]["test"]["event_f1"] for t in SCENES]
        out["pooled_test"][s] = {**pooled, "mean_scene_event_f1": float(np.mean([x for x in f1s if x is not None])) if any(x is not None for x in f1s) else None,
                                 "scene_event_f1": dict(zip(SCENES, f1s, strict=True))}
    base = max(("shipped_rule", "rule", "rule_projection"), key=lambda s: out["pooled_test"][s]["mean_scene_event_f1"] or -1)
    verdict = {}
    for s in ("G", "F"):
        mine = out["pooled_test"][s]
        wins = sum((out["folds"][t]["scorers"][s]["test"]["event_f1"] or 0) > (out["folds"][t]["scorers"][base]["test"]["event_f1"] or 0) for t in SCENES)
        verdict[s] = {"best_baseline": base, "mean_f1": mine["mean_scene_event_f1"],
                      "baseline_mean_f1": out["pooled_test"][base]["mean_scene_event_f1"], "scene_wins": wins,
                      "recall": mine["event_recall"], "baseline_recall": out["pooled_test"][base]["event_recall"]}
        verdict[s]["adopt"] = bool((mine["mean_scene_event_f1"] or 0) > (verdict[s]["baseline_mean_f1"] or 0) and wins >= 3
                                   and (mine["event_recall"] or 0) >= (verdict[s]["baseline_recall"] or 0))
    out["verdict"] = verdict
    out["data"] = {n: {"ticks": len(scenes[n]["ticks"]), "events": sum(len(M.events(fes[n]["critical"][:, r, c], P)) for r in range(R) for c in range(C)),
                       "critical_zone_ticks": int(fes[n]["critical"].sum()), "max_truth_density": float(np.nanmax(fes[n]["truth"])),
                       "max_model_density": float(np.nanmax(fes[n]["dens"])), "camera": scenes[n]["camera"]} for n in SCENES}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--critical", type=float, default=5.0, help="critical density; 5 is the headline, 4 and 7 the sensitivity of 0041")
    a = ap.parse_args()
    global CRIT
    CRIT = a.critical
    scenes = {n: scene(n) for n in SCENES}
    res = {"protocol": "decision 0041", "critical_per_m2": CRIT, "model_inputs": experiment(scenes, "a"),
           "oracle_inputs_measurement_only": experiment(scenes, "truth")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    for key in ("model_inputs", "oracle_inputs_measurement_only"):
        print("==", key, json.dumps(res[key]["data"]))
        for s, v in res[key]["pooled_test"].items():
            print(f"  {s:16s} event F1 mean over scenes {v['mean_scene_event_f1']}, per scene {v['scene_event_f1']}, "
                  f"pooled recall {v['event_recall']} precision {v['alert_precision']} lead {v['median_lead_time_s']}")
        print("  verdict", json.dumps(res[key]["verdict"]))


if __name__ == "__main__":
    main()
