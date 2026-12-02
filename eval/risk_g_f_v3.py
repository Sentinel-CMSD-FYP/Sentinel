"""Models G and F on a large dataset: DroneCrowd with annotated truth, plus the four real clips (decision 0038).

Training rows: DroneCrowd train (71 clips, A counts, label from the ANNOTATED heads) and the
first blocks of the real clips (label from the pipeline density, a proxy). Validation: DroneCrowd
val (10 clips) and a real block. Test, scored once: DroneCrowd test (29 clips) and the last real
block. Features come from the feature engine with A counts only (what the live engine has) and are
divided by the level L of the label (0.15 per m2 on DroneCrowd, the proxy level of 0034; 5 per m2
on real footage), so G sees "fraction of the level" and can be given critical_density at run time.

    python eval/risk_g_f_v3.py --out data/outputs/risk_g/result_v3.json [--save-g data/weights/risk]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import risk_proxy as RP

H, SUSTAIN, LAGS = 3, 1, 3
DC_LEVEL, REAL_LEVEL = 0.15, 5.0
G_COLS = ["density", "density_trend", "density_gradient", "speed_mean", "speed_var", "convergence", "counter_flow"]
N_SCALED = 3  # the first three are densities per m2 and are divided by the level; flow features keep their units
BLOCKS = (0.5, 0.7)
REAL = {"real01": 23.976, "real02": 23.976, "real03": 29.97, "real04": 59.94}


def engine_features(density_layer: dict, flow: dict, units: str, fps: float, size, camera, n_frames: int, max_age: int):
    """(ticks, 144, 7) of G_COLS from the feature engine, NaN where invalid; and the tick frames."""
    from sentinel_ml.features import FeatureConfig
    from sentinel_ml.features.engine import FeatureEngine, Layers
    from sentinel_ml.features.units import ground_for

    cfg = FeatureConfig(window_ticks=3)
    ground = ground_for(tuple(size), camera, cfg.assumed_altitude_m, cfg.assumed_hfov_deg)
    eng = FeatureEngine(cfg, ground, fps)
    layers = Layers(density_layer, flow, None, flow_units=units, density_max_age=max_age,
                    flow_max_age=cfg.every, flow_gap=5)
    ticks = RP.tick_frames(n_frames)
    out = np.full((len(ticks), 144, len(G_COLS)), np.nan)
    for i, t in enumerate(ticks):
        step = eng.step(t, layers)
        for j, n in enumerate(G_COLS):
            if n in step.tick.valid:
                out[i, :, j] = np.where(step.tick.valid[n], step.tick.values[n], np.nan).ravel()
    return out, ticks


def make_rows(F: np.ndarray, truth: np.ndarray, level: float, tick_s: float, source: str, clip: str) -> dict:
    """Rows of one clip. F (n,144,3) features, truth (n,144) density the label is made from."""
    n = F.shape[0]
    dens = F[:, :, 0]
    grid = np.nan_to_num(dens, nan=0.0).reshape(n, 9, 16)
    nbr = np.stack([maximum_filter(g, size=3) for g in grid]).reshape(n, -1)
    glob = grid.reshape(n, -1).mean(1)
    cols = {k: [] for k in ("t", "z", "g", "f", "y", "ymax", "rule", "proj", "clip", "source")}
    for t in range(LAGS - 1, n - H):
        fut = truth[t + 1:t + H + 1]
        y = (fut >= level).sum(0) >= SUSTAIN
        g = F[t].copy()
        g[:, :N_SCALED] /= level
        lags = np.stack([dens[t - k] for k in range(LAGS)], axis=1) / level
        f = np.concatenate([lags, g[:, 1:], (nbr[t] / level)[:, None], np.full((144, 1), glob[t] / level)], axis=1)
        ok = np.isfinite(g[:, :N_SCALED]).all(1) & np.isfinite(f[:, :LAGS + 2]).all(1) & (truth[t] < level)
        for z in np.where(ok)[0]:
            cols["t"].append(t); cols["z"].append(z); cols["g"].append(g[z]); cols["f"].append(f[z]); cols["y"].append(int(y[z])); cols["ymax"].append(float(min(3.0, fut[:, z].max() / level)))
            cols["rule"].append(min(1.0, g[z, 0])); cols["proj"].append(float(np.clip(g[z, 0] + g[z, 1] * H * tick_s, 0, 1)))
            cols["clip"].append(clip); cols["source"].append(source)
    return {k: np.array(v) for k, v in cols.items()}


def dc_rows(split: str, path: Path, flow_path: Path) -> list[dict]:
    clips = json.loads(path.read_text())["clips"]
    flows = json.loads(flow_path.read_text())
    out = []
    for c in clips:
        F, ticks = engine_features(c["density"], flows[c["clip_id"]]["flow"], flows[c["clip_id"]]["units"], c["fps"], c["frame_size"], None, c["n_frames"], RP.EVERY)
        truth = RP.truth_clip(c).reshape(len(ticks), -1)
        r = make_rows(F, truth, DC_LEVEL, 25 / c["fps"], f"dc_{split}", c["clip_id"])
        r["split"] = np.full(len(r["t"]), {"train": 0, "val": 1, "test": 2}[split])
        out.append(r)
    return out


def real_rows() -> list[dict]:
    out = []
    for clip, fps in REAL.items():
        d = ROOT / "data" / "samples" / clip
        meta = json.loads((d / "clip.json").read_text())
        lay = json.loads((d / "layers" / "density.json").read_text())
        fl = json.loads((d / "layers" / "flow.json").read_text())
        F, ticks = engine_features(lay["frames"], fl["frames"], fl["units"], meta["fps"], meta["frame_size"], meta.get("camera"), meta["n_frames"], lay["max_age_frames"])
        r = make_rows(F, F[:, :, 0], REAL_LEVEL, 25 / meta["fps"], "real", clip)
        n = F.shape[0]
        a, b = int(BLOCKS[0] * n), int(BLOCKS[1] * n)
        t = r["t"]
        s = np.full(len(t), -1)
        s[t < a - H] = 0
        s[(t >= a) & (t < b - H)] = 1
        s[t >= b] = 2
        r["split"] = s
        out.append(r)
    return out


def prf(y, s, thr):
    p = s >= thr
    tp = int((p & (y == 1)).sum())
    pr = tp / p.sum() if p.sum() else 0.0
    rc = tp / max(1, (y == 1).sum())
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def best_thr(y, s):
    cands = np.unique(np.quantile(s, np.linspace(0.5, 0.9995, 200)))
    return float(max(cands, key=lambda c: prf(y, s, c)[2]))


def boot(y, s, thr, keys, reps=400, seed=0):
    rng = np.random.default_rng(seed)
    uk, inv = np.unique(keys, return_inverse=True)
    mem = [np.where(inv == i)[0] for i in range(len(uk))]
    f = [prf(y[idx], s[idx], thr)[2] for idx in (np.concatenate([mem[i] for i in rng.integers(0, len(uk), len(uk))]) for _ in range(reps))]
    return [round(float(np.percentile(f, 2.5)), 3), round(float(np.percentile(f, 97.5)), 3)]


def report(name, y, s, thr, keys):
    pr, rc, f1 = prf(y, s, thr)
    return {"scorer": name, "thr": round(thr, 3), "precision": round(pr, 3), "recall": round(rc, 3), "f1": round(f1, 3),
            "f1_ci95": boot(y, s, thr, keys), "ap": round(float(average_precision_score(y, s)), 3),
            "auc": round(float(roc_auc_score(y, s)), 3)}


def new_model(depth, n_est, ytr, seed=0):
    import xgboost as xgb

    spw = max(1.0, float((ytr == 0).sum() / max(1, (ytr == 1).sum()))) ** 0.5
    return xgb.XGBClassifier(n_estimators=n_est, max_depth=depth, learning_rate=0.08, subsample=0.8, colsample_bytree=0.9,
                             min_child_weight=10, reg_lambda=2.0, scale_pos_weight=spw, eval_metric="aucpr",
                             random_state=seed, n_jobs=8)


def fit_model(depth, n_est, ytr, ymax, X, target):
    import xgboost as xgb

    if target == "class":
        return new_model(depth, n_est, ytr).fit(X, ytr)
    return xgb.XGBRegressor(n_estimators=n_est, max_depth=depth, learning_rate=0.08, subsample=0.8, colsample_bytree=0.9,
                            min_child_weight=10, reg_lambda=2.0, random_state=0, n_jobs=8).fit(X, ymax)


def score_of(m, X, target):
    return m.predict_proba(X)[:, 1] if target == "class" else np.clip(m.predict(X), 0, 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save-g", type=Path)
    p.add_argument("--target", choices=["class", "reg"], default="class")
    a = p.parse_args()
    parts = dc_rows("train", ROOT / "data/outputs/risk_g/dc_train/train_samples.json", ROOT / "data/outputs/risk_g/dc_flow_train.json")
    parts += dc_rows("val", ROOT / "data/outputs/risk_proxy/val_samples.json", ROOT / "data/outputs/risk_g/dc_flow_val.json")
    parts += dc_rows("test", ROOT / "data/outputs/risk_proxy/test_samples.json", ROOT / "data/outputs/risk_g/dc_flow_test.json")
    parts += real_rows()
    D = {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}
    y = D["y"]
    keys = np.array([f"{c}:{t}" for c, t in zip(D["clip"], D["t"])])
    dc, real = np.char.startswith(D["source"], "dc"), D["source"] == "real"
    info = {"H_ticks": H, "sustain": SUSTAIN, "dc_level": DC_LEVEL, "real_level": REAL_LEVEL, "rows": {}}
    for name, m in (("dc", dc), ("real", real)):
        for s_name, s in (("train", 0), ("val", 1), ("test", 2)):
            mm = m & (D["split"] == s)
            info["rows"][f"{name}_{s_name}"] = [int(mm.sum()), int(y[mm].sum())]
    tr = (D["split"] == 0)
    va_dc, te_dc = dc & (D["split"] == 1), dc & (D["split"] == 2)
    va_re, te_re = real & (D["split"] == 1), real & (D["split"] == 2)
    va = va_dc | va_re
    scores = {"rule": D["rule"], "rule_projection": D["proj"]}
    chosen = {}
    for name, feat in (("G", D["g"]), ("F", D["f"])):
        best = None
        for depth in (2, 3, 4, 6):
            for n_est in (100, 300, 600):
                m = fit_model(depth, n_est, y[tr], D["ymax"][tr], feat[tr], a.target)
                ap = average_precision_score(y[va_dc], score_of(m, feat[va_dc], a.target))
                if best is None or ap > best[0]:
                    best = (ap, depth, n_est, m)
        chosen[name] = best
        scores[name] = score_of(best[3], feat, a.target)
    res = {"info": info, "chosen": {k: {"depth": v[1], "n_estimators": v[2], "val_dc_ap": round(float(v[0]), 3)} for k, v in chosen.items()},
           "dc_val": [], "dc_test": [], "real_val": [], "real_test": []}
    thr = {n: best_thr(y[va_dc], s[va_dc]) for n, s in scores.items()}  # thresholds fixed on DroneCrowd val
    for n, s in scores.items():
        res["dc_val"].append(report(n, y[va_dc], s[va_dc], thr[n], keys[va_dc]))
    for n, s in scores.items():
        res["dc_test"].append(report(n, y[te_dc], s[te_dc], thr[n], keys[te_dc]))
        if y[te_re].sum():
            res["real_test"].append(report(n, y[te_re], s[te_re], thr[n], keys[te_re]))
        if y[va_re].sum():
            res["real_val"].append(report(n, y[va_re], s[va_re], thr[n], keys[va_re]))
    # leave one real clip out: train on DroneCrowd train and the other real clips
    loo = []
    for held in ("real02", "real04"):
        trn = (tr | (real & (D["split"] >= 0))) & (D["clip"] != held)
        tst = D["clip"] == held
        row = {"held_out": held, "rows": int(tst.sum()), "positives": int(y[tst].sum())}
        m = fit_model(chosen["G"][1], chosen["G"][2], y[trn], D["ymax"][trn], D["g"][trn], a.target)
        row.update(ap_G=round(float(average_precision_score(y[tst], score_of(m, D["g"][tst], a.target))), 3),
                   ap_rule=round(float(average_precision_score(y[tst], D["rule"][tst])), 3),
                   ap_rule_projection=round(float(average_precision_score(y[tst], D["proj"][tst])), 3))
        loo.append(row)
    res["leave_one_real_clip_out_G"] = loo
    res["thresholds"] = {k: round(v, 4) for k, v in thr.items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if a.save_g:
        import hashlib

        a.save_g.mkdir(parents=True, exist_ok=True)
        meta = {"H_ticks": H, "sustain": SUSTAIN, "scaled": G_COLS[:N_SCALED], "optional": G_COLS[N_SCALED:],
                "critical_level_dc": DC_LEVEL, "target": a.target, "files": {}}
        for key in ("G", "F"):
            path = a.save_g / f"model_{key.lower()}.json"
            chosen[key][3].get_booster().save_model(str(path))
            meta["files"][key] = {"weights": path.name, "md5": hashlib.md5(path.read_bytes()).hexdigest(),
                                  "threshold": round(thr[key], 4), "depth": chosen[key][1], "trees": chosen[key][2]}
        (a.save_g / "model_features.json").write_text(json.dumps(G_COLS))
        (a.save_g / "model_meta.json").write_text(json.dumps(meta, indent=1))
        print("saved", json.dumps(meta["files"]))


if __name__ == "__main__":
    main()
