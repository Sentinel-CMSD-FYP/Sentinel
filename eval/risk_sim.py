"""Models G and F trained on simulated build ups, tested on real crowds (decision 0043).

Training and validation: JuPedSim scenarios from ``eval/sim_crowd.py``. Real tests: Juelich
experiment trajectories (``data/juelich``) and CroHD (``eval/risk_crohd.py`` inputs, real Model A).
Label, events and metrics of protocol 0027 (``risk_metrics.py``).

    python eval/risk_sim.py --out data/outputs/risk_sim/result_crit5.json
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import risk_crohd as RC
import risk_metrics as M

P = M.Protocol()
SIM = ROOT / "data" / "sim" / "jupedsim"
JU = ROOT / "data" / "juelich"
HZ, CELL = 5, 3.0
SPLITS = {"train": range(160), "val": range(160, 200), "sim_test": range(200, 240)}
NOISE_DRAWS = 10
THRESHOLDS = np.round(np.arange(0.05, 1.0001, 0.025), 3)
SCORERS = ("shipped_rule", "rule", "rule_projection", "G", "F")
CRIT = 5.0


# ---------- zones from positions (simulation, Juelich) ----------

def grid(rec: np.ndarray, x0: float, y0: float, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Density (ticks, rows, cols) and flow (ticks, rows, cols, 4) from (sample, id, x, y) at HZ."""
    rec = rec[np.argsort(rec[:, 0], kind="stable")]
    s = rec[:, 0].astype(int)
    r = np.floor((rec[:, 3] - y0) / CELL).astype(int)
    c = np.floor((rec[:, 2] - x0) / CELL).astype(int)
    inside = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
    n_ticks = int(s.max() // HZ)
    dens = np.zeros((n_ticks, rows, cols))
    flow = np.zeros((n_ticks, rows, cols, 4))
    bounds = np.searchsorted(s, np.arange(s.max() + 2))

    def at(i):
        a, b = bounds[i], bounds[i + 1]
        return rec[a:b], r[a:b], c[a:b], inside[a:b]

    for k in range(n_ticks):
        a, b = bounds[HZ * k + 1], bounds[HZ * (k + 1) + 1]
        m = inside[a:b]
        np.add.at(dens[k], (r[a:b][m], c[a:b][m]), 1.0)
        dens[k] /= HZ * CELL * CELL
        cur, rc, cc, ic = at(HZ * (k + 1))
        prev = at(HZ * k)[0]
        if not len(cur) or not len(prev):
            continue
        _, i1, i2 = np.intersect1d(cur[:, 1], prev[:, 1], return_indices=True)
        keep = ic[i1]
        i1, i2 = i1[keep], i2[keep]
        if not len(i1):
            continue
        v = cur[i1, 2:4] - prev[i2, 2:4]  # metres per second (one second apart)
        flow[k] = zone_flow(v, rc[i1], cc[i1], rows, cols, CELL, CELL)
    return dens, flow


def zone_flow(v: np.ndarray, r: np.ndarray, c: np.ndarray, rows: int, cols: int, dx: float, dy: float) -> np.ndarray:
    """Speed mean, speed variance, convergence, counter flow per zone from velocities (m/s)."""
    n = np.zeros((rows, cols))
    np.add.at(n, (r, c), 1)
    sp = np.hypot(v[:, 0], v[:, 1])
    s1, s2, vx, vy = (np.zeros((rows, cols)) for _ in range(4))
    np.add.at(s1, (r, c), sp)
    np.add.at(s2, (r, c), sp * sp)
    np.add.at(vx, (r, c), v[:, 0])
    np.add.at(vy, (r, c), v[:, 1])
    nn = np.maximum(n, 1)
    mean, mx, my = s1 / nn, vx / nn, vy / nn
    var = np.maximum(s2 / nn - mean ** 2, 0)
    conv = -(np.gradient(mx, dx, axis=1) + np.gradient(my, dy, axis=0)) if min(rows, cols) > 1 else np.zeros((rows, cols))
    against = ((v[:, 0] * mx[r, c] + v[:, 1] * my[r, c]) < 0) & (sp > 0.1)
    cf = np.zeros((rows, cols))
    np.add.at(cf, (r, c), against)
    return np.stack([mean, var, conv, cf / nn], -1)


def noisy(dens: np.ndarray, seed: int) -> np.ndarray:
    """Model A like input: per run bias (sd 0.15) times per zone AR(1) noise (sd 0.20, rho 0.8), log normal."""
    rng = np.random.default_rng(seed)
    z = np.zeros(dens.shape)
    z[0] = rng.normal(0, 0.20, dens.shape[1:])
    for t in range(1, len(z)):
        z[t] = 0.8 * z[t - 1] + np.sqrt(1 - 0.64) * rng.normal(0, 0.20, dens.shape[1:])
    return dens * np.exp(rng.normal(0, 0.15)) * np.exp(z)


# ---------- features and labels (as risk_crohd.features, any grid) ----------

def build(dens: np.ndarray, truth: np.ndarray, flow: np.ndarray, cell_w: float | np.ndarray, valid: np.ndarray | None = None) -> dict:
    n, rows, cols = dens.shape
    lvl = CRIT
    if valid is not None:
        dens = np.where(valid, dens, np.nan)
        truth = np.where(valid, truth, np.nan)
    trend = np.full_like(dens, np.nan)
    trend[2:] = (dens[2:] - dens[:-2]) / (2 * P.tick_s)
    p = np.pad(dens, ((0, 0), (1, 1), (1, 1)), constant_values=np.nan)
    nb = np.stack([p[:, :-2, 1:-1], p[:, 2:, 1:-1], p[:, 1:-1, :-2], p[:, 1:-1, 2:]])
    with np.errstate(all="ignore"):
        grad = np.nanmax(np.abs(nb - dens[None]), axis=0) / np.reshape(cell_w, (-1, 1, 1) if np.ndim(cell_w) else ())
    g = np.concatenate([np.stack([dens / lvl, trend / lvl, grad / lvl], -1), flow], -1)
    lag1 = np.concatenate([np.full((1, rows, cols), np.nan), dens[:-1]]) / lvl
    lag2 = np.concatenate([np.full((2, rows, cols), np.nan), dens[:-2]])[:n] / lvl
    nbr = np.stack([maximum_filter(np.nan_to_num(x), size=3) for x in dens]) / lvl
    with np.errstate(all="ignore"):
        glob_ = np.broadcast_to(np.nanmean(dens.reshape(n, -1), 1)[:, None, None], dens.shape) / lvl
    f = np.concatenate([np.stack([dens / lvl, lag1, lag2], -1), g[..., 1:], nbr[..., None], glob_[..., None]], -1)
    scored = np.isfinite(dens) & np.isfinite(trend)
    critical = np.nan_to_num(truth) >= CRIT
    label, use = np.zeros((n, rows, cols), bool), np.zeros((n, rows, cols), bool)
    for r in range(rows):
        for c in range(cols):
            label[:, r, c], use[:, r, c] = M.labels(critical[:, r, c], P)
    return {"G": g, "F": f, "rule": np.clip(np.nan_to_num(dens) / lvl, 0, 1),
            "rule_projection": np.clip(np.nan_to_num(dens + trend * P.horizon * P.tick_s) / lvl, 0, 1),
            "scored": scored, "critical": critical, "label": label, "use": use & scored}


# ---------- sources ----------

def sim_run(i: int) -> dict:
    z = np.load(SIM / f"s{i:03d}.npz")
    p = json.loads(str(z["meta"]))
    rows, cols = int(p["depth"] // CELL), int(p["width"] // CELL)
    dens, flow = grid(z["rec"].astype(float), 0.0, 0.0, rows, cols)
    return {"truth": dens, "flow": flow}


def juelich_files() -> list[Path]:
    fs = [Path(f) for f in sorted(glob.glob(str(JU / "**" / "*.txt"), recursive=True))
          if "MACOSX" not in f and "_download" not in f]
    return [f for f in fs if re.search(r"/(\d|entrance_)", str(f))]


def juelich_run(f: Path) -> dict:
    head = f.read_text(errors="ignore")[:2000]
    a = np.loadtxt(f, comments="#", usecols=(0, 1, 2, 3))
    fps = int(re.search(r"framerate:\s*(\d+)", head).group(1)) if "framerate" in head else 25
    if "/cm" in head:
        a[:, 2:4] /= 100.0
    step = fps // HZ
    a = a[a[:, 1].astype(int) % step == 0]
    rec = np.column_stack([a[:, 1] // step - a[:, 1].min() // step, a[:, 0], a[:, 2], a[:, 3]])
    x0, y0 = a[:, 2].min(), a[:, 3].min()
    rows, cols = int(np.ceil((a[:, 3].max() - y0) / CELL)), int(np.ceil((a[:, 2].max() - x0) / CELL))
    dens, flow = grid(rec, x0, y0, max(rows, 1), max(cols, 1))
    return {"truth": dens, "flow": flow}


def crohd_run(n: str) -> dict:
    """CroHD in the 0041 geometry: real Model A counts, true heads, flow from the head tracks."""
    from sentinel_ml.features import FeatureConfig
    from sentinel_ml.features.units import ground_for

    sc = RC.scene(n)
    meta = json.loads((RC.CLIPS / f"crohd{n}" / "clip.json").read_text())
    size = meta["frame_size"]
    cfg = FeatureConfig()
    ground = ground_for(tuple(size), meta.get("camera"), cfg.assumed_altitude_m, cfg.assumed_hfov_deg)
    gt = np.loadtxt(RC.GT / f"HT21-{n}" / "gt" / "gt.txt", delimiter=",")
    fr = gt[:, 0].astype(int) - 1
    cx, cy = gt[:, 2] + gt[:, 4] / 2, gt[:, 3] + gt[:, 5] / 2
    R_, C_ = RC.R, RC.C
    flows, dens_a, dens_t = [], [], []
    for i, t in enumerate(sc["ticks"]):
        kmap = RC.neighbourhoods(sc["area"][i])
        a = sc["a"][i]
        dens_a.append(RC.nb_density(np.nan_to_num(a), sc["area"][i], kmap) if np.isfinite(a).any() else np.full((R_, C_), np.nan))
        dens_t.append(RC.nb_density(sc["truth"][i], sc["area"][i], kmap))
        cur, prev = np.flatnonzero(fr == t), np.flatnonzero(fr == t - 25)
        _, i1, i2 = np.intersect1d(gt[cur, 1], gt[prev, 1], return_indices=True)
        if not len(i1):
            flows.append(np.zeros((R_, C_, 4)))
            continue
        j1, j2 = cur[i1], prev[i2]
        g = ground.for_frame(int(t))
        m_per_px = np.array([g.gsd_at(float(y)) for y in cy[j1]])
        v = np.column_stack([cx[j1] - cx[j2], cy[j1] - cy[j2]]) * np.nan_to_num(m_per_px)[:, None]
        r = np.clip((cy[j1] * R_ // size[1]).astype(int), 0, R_ - 1)
        c = np.clip((cx[j1] * C_ // size[0]).astype(int), 0, C_ - 1)
        flows.append(zone_flow(v, r, c, R_, C_, sc["zone_w"][i], sc["zone_w"][i]))
    return {"a": np.array(dens_a), "truth": np.array(dens_t), "flow": np.array(flows), "zone_w": sc["zone_w"]}


# ---------- evaluation ----------

def runs_of(items: list[dict], risks: list[np.ndarray]) -> list[M.Run]:
    return [M.Run(it["critical"], np.where(it["scored"], rk, 0.0), it["scored"]) for it, rk in zip(items, risks, strict=True)]


def score(models: dict, it: dict, s: str) -> np.ndarray:
    if s in ("G", "F"):
        x = it[s].reshape(-1, it[s].shape[-1])
        return models[s].predict_proba(x)[:, 1].reshape(it["scored"].shape)
    return it["rule" if s == "shipped_rule" else s]


def report(models: dict, ops: dict, items: list[dict]) -> dict:
    out = {}
    for s in SCORERS:
        runs = runs_of(items, [score(models, it, s) for it in items])
        res = M.evaluate(runs, ops[s]["threshold"], ops[s]["persist"], P)
        res.pop("lead_times_s", None)
        out[s] = {k: res[k] for k in ("events", "detected", "true_alerts", "false_alerts", "event_recall", "alert_precision",
                                      "event_f1", "median_lead_time_s", "false_alarms_per_hour")}
        out[s]["ap"] = M.auprc(runs, P)
    return out


def main() -> None:
    global CRIT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--critical", type=float, default=5.0)
    a = ap.parse_args()
    CRIT = RC.CRIT = a.critical

    sims = {i: sim_run(i) for i in range(240)}
    print("simulation loaded", flush=True)
    def sim_items(split, oracle=False):
        return [build(sims[i]["truth"] if oracle else noisy(sims[i]["truth"], i), sims[i]["truth"], sims[i]["flow"], CELL)
                for i in SPLITS[split]]
    train, val = sim_items("train"), sim_items("val")

    models = {}
    for kind in ("G", "F"):
        X = np.concatenate([it[kind][it["use"]] for it in train])
        y = np.concatenate([it["label"][it["use"]] for it in train])
        models[kind] = RC.fit(X, y, kind)
        print(kind, "trained on", len(y), "rows,", int(y.sum()), "positive", flush=True)
    ops = {"shipped_rule": {"threshold": 1.0, "persist": 3}}
    for s in SCORERS[1:]:
        runs = runs_of(val, [score(models, it, s) for it in val])
        op = M.choose_operating_point(runs, THRESHOLDS, (1, 3), P)
        ops[s] = {"threshold": op["threshold"], "persist": op["persist"], "val_recall": op["event_recall"],
                  "val_precision": op["alert_precision"], "val_f1": op["event_f1"], "val_fa_per_hour": op["false_alarms_per_hour"],
                  "meets_false_alarm_target": op["meets_false_alarm_target"]}
    print("operating points", json.dumps(ops), flush=True)

    ju = {f: juelich_run(f) for f in juelich_files()}
    event_file = next(f for f in ju if f.name == "entrance_1.txt")
    cro = {n: crohd_run(n) for n in RC.SCENES}

    def ju_items(fs, draws, oracle=False):
        return [build(ju[f]["truth"] if oracle else noisy(ju[f]["truth"], 7000 + d), ju[f]["truth"], ju[f]["flow"], CELL)
                for f in fs for d in range(1 if oracle else draws)]

    def cro_items(ns, oracle=False):
        return [build(cro[n]["truth"] if oracle else cro[n]["a"], cro[n]["truth"], cro[n]["flow"], cro[n]["zone_w"]) for n in ns]

    calm_files = [f for f in ju if f != event_file]
    res = {"protocol": "decision 0043", "critical_per_m2": CRIT, "operating_points": ops,
           "training_rows": {k: int(sum(it["use"].sum() for it in train)) for k in ("G",)},
           "training_positive_rows": int(sum(it["label"][it["use"]].sum() for it in train)),
           "data": {"sim_events": {sp: int(sum(sum(len([e for e in M.events(it["critical"][:, r, c], P) if e[0] >= P.horizon])
                                                   for r in range(it["critical"].shape[1]) for c in range(it["critical"].shape[2])) for it in items))
                                   for sp, items in (("train", train), ("val", val))},
                    "juelich_runs": len(ju), "juelich_calm_runs": len(calm_files)},
           "sets": {}}
    sets = {
        "sim_test_model_like": sim_items("sim_test"),
        "sim_test_oracle": sim_items("sim_test", True),
        "juelich_entrance1_model_like_10_draws": ju_items([event_file], NOISE_DRAWS),
        "juelich_entrance1_oracle": ju_items([event_file], 1, True),
        "crohd04_real_model_a": cro_items(["04"]),
        "crohd04_oracle": cro_items(["04"], True),
        "calm_juelich_model_like": ju_items(calm_files, 1),
        "calm_juelich_oracle": ju_items(calm_files, 1, True),
        "calm_crohd01_03_real_model_a": cro_items(["01", "02", "03"]),
    }
    sets["real_events_pooled_model"] = sets["juelich_entrance1_model_like_10_draws"] + sets["crohd04_real_model_a"] * NOISE_DRAWS
    sets["calm_all_model"] = sets["calm_juelich_model_like"] + sets["calm_crohd01_03_real_model_a"]
    for name, items in sets.items():
        res["sets"][name] = report(models, ops, items)
        print("==", name, flush=True)
        for s, v in res["sets"][name].items():
            print(f"  {s:16s} events {v['events']:4d} recall {v['event_recall']} precision {v['alert_precision']} "
                  f"F1 {v['event_f1']} lead {v['median_lead_time_s']} FA/h {v['false_alarms_per_hour']} AP {v['ap']}", flush=True)
    pool, calm = res["sets"]["real_events_pooled_model"], res["sets"]["calm_all_model"]
    base = max(("shipped_rule", "rule", "rule_projection"), key=lambda s: pool[s]["event_f1"] or -1)
    res["verdict"] = {s: {"best_baseline": base, "f1": pool[s]["event_f1"], "baseline_f1": pool[base]["event_f1"],
                          "recall": pool[s]["event_recall"], "baseline_recall": pool[base]["event_recall"],
                          "calm_fa_per_hour": calm[s]["false_alarms_per_hour"], "baseline_calm_fa_per_hour": calm[base]["false_alarms_per_hour"],
                          "adopt": bool((pool[s]["event_f1"] or 0) > (pool[base]["event_f1"] or 0)
                                        and (pool[s]["event_recall"] or 0) >= (pool[base]["event_recall"] or 0)
                                        and (calm[s]["false_alarms_per_hour"] or 0) <= 2 * max(calm[base]["false_alarms_per_hour"] or 0, 1e-9))}
                      for s in ("G", "F")}
    print("verdict", json.dumps(res["verdict"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
