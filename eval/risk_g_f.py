"""Models G and F on the four real clips: train, validate, test (decision 0037).

Reads ``data/outputs/risk_g/dataset.npz`` (``eval/risk_dataset.py``). The label is a PROXY: a zone
becomes critical when the pipeline's own zone density (measured ground scale) reaches the critical
value 5 people per m2 on at least ``SUSTAIN`` of the next ``H`` ticks while it is below 5 now. It
is not a counted truth. Splits are by time block inside each clip with a gap of ``H`` ticks, so no
label looks into another block. Tune on validation only, score test once.

    python eval/risk_g_f.py --out data/outputs/risk_g/result.json [--save-g data/weights/risk]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from sklearn.metrics import average_precision_score, roc_auc_score

H, SUSTAIN, CRIT, LAGS = 5, 2, 5.0, 5
TICK_S = {"real01": 25 / 23.976, "real02": 25 / 23.976, "real03": 25 / 29.97, "real04": 25 / 59.94}
BLOCKS = (0.5, 0.7)  # train up to 50 % of a clip, validation 50 to 70 %, test 70 % on (gaps of H)
G_COLS = ["density", "density_trend", "density_gradient"]
NAMES = ["density", "density_trend", "density_gradient", "speed_mean", "speed_var", "convergence",
         "counter_flow", "stop_go"]


def rows_for(clip: str, X: np.ndarray) -> dict:
    n = X.shape[0]
    dens, trend, grad = X[:, :, 0], X[:, :, 1], X[:, :, 2]
    out = {k: [] for k in ("t", "zone", "g", "f", "y", "rule", "proj")}
    grid = dens.reshape(n, 9, 16)
    nbr = np.stack([maximum_filter(np.nan_to_num(g, nan=0.0), size=3) for g in grid]).reshape(n, -1)
    glob = np.nanmean(np.where(np.isfinite(dens), dens, np.nan), axis=1)
    for t in range(LAGS - 1, n - H):
        fut = dens[t + 1:t + H + 1]
        nv = np.isfinite(fut).sum(0)
        y = (np.nan_to_num(fut, nan=0.0) >= CRIT).sum(0) >= SUSTAIN
        lags = np.stack([dens[t - k] for k in range(LAGS)], axis=1)
        g = np.stack([dens[t], trend[t], grad[t]], axis=1)
        f = np.concatenate([lags, trend[t][:, None], grad[t][:, None], nbr[t][:, None],
                            np.full((144, 1), glob[t])], axis=1)
        ok = np.isfinite(g).all(1) & np.isfinite(f).all(1) & (dens[t] < CRIT) & (nv >= 3)
        for z in np.where(ok)[0]:
            out["t"].append(t); out["zone"].append(z); out["g"].append(g[z]); out["f"].append(f[z])
            out["y"].append(int(y[z]))
            out["rule"].append(min(1.0, dens[t, z] / CRIT))
            out["proj"].append(float(np.clip((dens[t, z] + trend[t, z] * H * TICK_S[clip]) / CRIT, 0, 1)))
    return {k: np.array(v) for k, v in out.items()}


def split(t: np.ndarray, n: int) -> np.ndarray:
    """0 train, 1 validation, 2 test, -1 gap, by tick position with H ticks left out between blocks."""
    a, b = int(BLOCKS[0] * n), int(BLOCKS[1] * n)
    s = np.full(len(t), -1)
    s[t < a - H] = 0
    s[(t >= a) & (t < b - H)] = 1
    s[t >= b] = 2
    return s


def prf(y: np.ndarray, s: np.ndarray, thr: float) -> tuple[float, float, float]:
    p = s >= thr
    tp = int((p & (y == 1)).sum())
    pr = tp / p.sum() if p.sum() else 0.0
    rc = tp / (y == 1).sum() if (y == 1).sum() else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def best_thr(y: np.ndarray, s: np.ndarray) -> float:
    cands = np.unique(np.round(s, 3))
    return float(max(cands, key=lambda c: prf(y, s, c)[2]))


def boot(y, s, thr, clip_t, reps=500, seed=0):
    """95 % interval of F1, resampling (clip, tick) groups so neighbouring zones stay together."""
    rng = np.random.default_rng(seed)
    keys, inv = np.unique(clip_t, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(keys))]
    f = []
    for _ in range(reps):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(keys), len(keys))])
        f.append(prf(y[idx], s[idx], thr)[2])
    return [round(float(np.percentile(f, 2.5)), 3), round(float(np.percentile(f, 97.5)), 3)]


def report(name, y, s, thr, keys):
    pr, rc, f1 = prf(y, s, thr)
    ap = average_precision_score(y, s) if y.sum() else float("nan")
    auc = roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")
    return {"scorer": name, "thr": round(thr, 3), "precision": round(pr, 3), "recall": round(rc, 3),
            "f1": round(f1, 3), "f1_ci95": boot(y, s, thr, keys), "ap": round(float(ap), 3),
            "auc": round(float(auc), 3)}


def fit(cols, Xtr, ytr, Xva, yva, kind):
    import xgboost as xgb

    best = None
    grid = [(d, n) for d in (2, 3, 4) for n in (100, 300)]
    for depth, n_est in grid:
        m = xgb.XGBClassifier(n_estimators=n_est, max_depth=depth, learning_rate=0.08, subsample=0.8,
                              colsample_bytree=0.9, min_child_weight=5, reg_lambda=2.0,
                              scale_pos_weight=max(1.0, float((ytr == 0).sum() / max(1, (ytr == 1).sum())) ** 0.5),
                              eval_metric="aucpr", random_state=0, n_jobs=4)
        m.fit(Xtr, ytr)
        ap = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        if best is None or ap > best[0]:
            best = (ap, depth, n_est, m)
    return best


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/outputs/risk_g/dataset.npz"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save-g", type=Path)
    a = p.parse_args()
    d = np.load(a.data)
    parts = []
    for clip in ("real01", "real02", "real03", "real04"):
        X = d[f"{clip}_X"]
        r = rows_for(clip, X)
        r["split"] = split(r["t"], X.shape[0])
        r["clip"] = np.array([clip] * len(r["t"]))
        parts.append(r)
    D = {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}
    keys = np.array([f"{c}:{t}" for c, t in zip(D["clip"], D["t"])])
    info = {"H_ticks": H, "sustain": SUSTAIN, "critical": CRIT, "blocks": BLOCKS, "rows": {}}
    for s_name, s in (("train", 0), ("val", 1), ("test", 2)):
        m = D["split"] == s
        info["rows"][s_name] = {"rows": int(m.sum()), "positives": int(D["y"][m].sum()),
                                "by_clip": {c: [int(((D["clip"] == c) & m).sum()), int(D["y"][m & (D["clip"] == c)].sum())] for c in ("real01", "real02", "real03", "real04")}}
    tr, va, te = (D["split"] == i for i in (0, 1, 2))
    y = D["y"]
    scores = {"rule": D["rule"], "rule_projection": D["proj"]}
    models = {}
    for name, feat in (("G", D["g"]), ("F", D["f"])):
        ap, depth, n_est, m = fit(None, feat[tr], y[tr], feat[va], y[va], name)
        models[name] = (m, depth, n_est, ap)
        scores[name] = m.predict_proba(feat)[:, 1]
    res = {"info": info, "val": [], "test": [], "chosen": {k: {"depth": v[1], "n_estimators": v[2], "val_ap": round(float(v[3]), 3)} for k, v in models.items()}}
    thr = {}
    for name, s in scores.items():
        thr[name] = best_thr(y[va], s[va])
        res["val"].append(report(name, y[va], s[va], thr[name], keys[va]))
    for name, s in scores.items():  # test, once, with the frozen thresholds
        res["test"].append(report(name, y[te], s[te], thr[name], keys[te]))
    # leave one clip out (training on the three others, all blocks), as a second view
    loo = []
    import xgboost as xgb
    for held in ("real02", "real03", "real04"):
        trn, tst = (D["clip"] != held) & (D["split"] >= 0), D["clip"] == held
        if y[tst].sum() == 0:
            continue
        depth, n_est = models["G"][1], models["G"][2]
        m = xgb.XGBClassifier(n_estimators=n_est, max_depth=depth, learning_rate=0.08, subsample=0.8, colsample_bytree=0.9,
                              min_child_weight=5, reg_lambda=2.0, eval_metric="aucpr", random_state=0, n_jobs=4)
        m.fit(D["g"][trn], y[trn])
        sg = m.predict_proba(D["g"][tst])[:, 1]
        loo.append({"held_out": held, "rows": int(tst.sum()), "positives": int(y[tst].sum()),
                    "ap_G": round(float(average_precision_score(y[tst], sg)), 3),
                    "ap_rule": round(float(average_precision_score(y[tst], D["rule"][tst])), 3),
                    "ap_rule_projection": round(float(average_precision_score(y[tst], D["proj"][tst])), 3)})
    res["leave_one_clip_out_G"] = loo
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if a.save_g:
        import hashlib
        a.save_g.mkdir(parents=True, exist_ok=True)
        # final G: all blocks except test, frozen hyperparameters
        m = models["G"][0]
        m.get_booster().save_model(str(a.save_g / "g.json"))
        (a.save_g / "g_features.json").write_text(json.dumps(G_COLS))
        print("saved", hashlib.md5((a.save_g / "g.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
