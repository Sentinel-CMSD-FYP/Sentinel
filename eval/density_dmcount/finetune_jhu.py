"""Fine tune Model A (DM-Count) on JHU-CROWD++ mixed with DroneCrowd (decision 0040).

Why: the four real videos are dense, high angle scenes unlike DroneCrowd. JHU-CROWD++ (2,272 train,
500 val, 1,600 test images, head points, test labels public) is dense and unconstrained.

Protocol (fixed before the run):
* start from the current Model A (`data/weights/dmcount/finetune_e4.pth`);
* train on JHU train plus a DroneCrowd train subset (so DroneCrowd is not forgotten);
* select the epoch on JHU val MAE, but only among epochs whose DroneCrowd val mean relative
  error is at most `--guard` points above the start model (decision 0024 style guard);
* JHU test and DroneCrowd test are scored once, on the frozen checkpoint, by `score_jhu.py`.

    infra/pc/gpu-job.sh --wait python eval/density_dmcount/finetune_jhu.py --out runs/density_jhu
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml" / "src"))
from sentinel_ml.density.data import load_split_from_config
from sentinel_ml.density.dmcount import DOWNSAMPLE, DMCountNet
from sentinel_ml.density.train import (
    CropDataset,
    FullFrames,
    OTLoss,
    collate,
    save_atomic,
    train_epoch,
    validate,
)

JHU_ROOT = REPO / "data" / "jhu_crowd" / "jhu_crowd_v2.0"
MAX_SIDE = 2048
MIN_SIDE = 512


class JHUFrames:
    """JHU-CROWD++ split as frames: `.image` RGB, `.points` (N, 2), `.ref.clip`, `.ref.frame_id`."""

    def __init__(self, split: str, limit: int | None = None) -> None:
        d = JHU_ROOT / split
        self.names = sorted(p.stem for p in (d / "images").glob("*.jpg"))
        if limit:
            self.names = self.names[:limit]
        self.dir = d

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        name = self.names[i]
        bgr = cv2.imread(str(self.dir / "images" / f"{name}.jpg"))
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt = self.dir / "gt" / f"{name}.txt"
        pts = np.loadtxt(gt, ndmin=2)[:, :2].astype(np.float32) if gt.stat().st_size else np.zeros((0, 2), np.float32)
        h, w = img.shape[:2]
        k = 1.0
        if max(h, w) > MAX_SIDE:
            k = MAX_SIDE / max(h, w)
        if min(h, w) * k < MIN_SIDE:
            k = MIN_SIDE / min(h, w)
        if k != 1.0:
            img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
            pts = pts * np.float32(k)
        return SimpleNamespace(image=img, points=pts, ref=SimpleNamespace(clip=int(name), frame_id=0))


class Mixed:
    def __init__(self, *parts) -> None:
        self.parts = parts
        self.index = [(p, i) for p, ds in enumerate(parts) for i in range(len(ds))]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        p, j = self.index[i]
        return self.parts[p][j]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--init-weights", type=Path, default=REPO / "data/weights/dmcount/finetune_e4.pth")
    ap.add_argument("--dc-stride", type=int, default=2, help="keep every Nth frame of the DroneCrowd train subset (config stride 5 x this)")
    ap.add_argument("--guard", type=float, default=2.0, help="max points the DroneCrowd val mean relative error may rise")
    ap.add_argument("--limit", type=int, help="first N frames of each set (smoke test)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    cfg = yaml.safe_load((REPO / "ml/configs/density_train.yaml").read_text())
    data_cfg = yaml.safe_load((REPO / "ml/configs/density_data.yaml").read_text())
    dev = torch.device(a.device)
    random.seed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True

    dc_train = load_split_from_config(data_cfg, "train", repo=REPO)
    dc_train.refs = dc_train.refs[:: a.dc_stride]
    dc_val = load_split_from_config(data_cfg, "val", repo=REPO)
    jhu_train, jhu_val = JHUFrames("train", a.limit), JHUFrames("val", a.limit)
    if a.limit:
        dc_train.refs, dc_val.refs = dc_train.refs[: a.limit], dc_val.refs[: a.limit]
    train_ds = Mixed(jhu_train, dc_train)
    workers = int(cfg["num_workers"])
    train_dl = DataLoader(CropDataset(train_ds, int(cfg["crop_size"]), augment=cfg.get("augment")),
                          batch_size=int(cfg["batch_size"]), shuffle=True, num_workers=workers,
                          collate_fn=collate, pin_memory=True, persistent_workers=workers > 0,
                          timeout=600 if workers else 0)
    val_loaders = {name: DataLoader(FullFrames(ds), batch_size=1, num_workers=workers, timeout=600 if workers else 0)
                   for name, ds in (("jhu", jhu_val), ("dc", dc_val))}

    model = DMCountNet().to(dev)
    model.load_state_dict(torch.load(a.init_weights, map_location=dev, weights_only=True), strict=True)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    ot_loss = OTLoss(int(cfg["crop_size"]), DOWNSAMPLE, float(cfg["ot_reg"]), int(cfg["ot_iters"])).to(dev)

    a.out.mkdir(parents=True, exist_ok=True)
    base = {k: validate(model, dl, dev)[0] for k, dl in val_loaders.items()}
    print("start model val:", {k: {m: round(v, 2) for m, v in b.items()} for k, b in base.items()}, flush=True)
    limit_rel = base["dc"]["val_mean_rel_pct"] + a.guard
    best = {"epoch": 0, "jhu_mae": base["jhu"]["val_mae"]}
    hist = a.out / "history.csv"
    with hist.open("w", newline="") as f:
        csv.writer(f).writerow(["epoch", "loss", "jhu_mae", "jhu_rel", "dc_mae", "dc_rel", "guard_ok", "train_s"])
    print(f"train {len(train_ds)} frames ({len(train_dl)} steps), guard: DroneCrowd val rel <= {limit_rel:.1f}%", flush=True)
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        stats = train_epoch(model, train_dl, opt, ot_loss, cfg, dev, int(cfg["log_every"]))
        v = {k: validate(model, dl, dev)[0] for k, dl in val_loaders.items()}
        ok = v["dc"]["val_mean_rel_pct"] <= limit_rel
        print(f"epoch {epoch}: loss {stats['loss']:.2f} JHU val MAE {v['jhu']['val_mae']:.1f} rel {v['jhu']['val_mean_rel_pct']:.1f}% "
              f"| DC val MAE {v['dc']['val_mae']:.1f} rel {v['dc']['val_mean_rel_pct']:.1f}% guard {'ok' if ok else 'FAIL'}", flush=True)
        save_atomic(model.state_dict(), a.out / f"epoch_{epoch}.pth")
        if ok and v["jhu"]["val_mae"] < best["jhu_mae"]:
            best = {"epoch": epoch, "jhu_mae": v["jhu"]["val_mae"]}
            save_atomic(model.state_dict(), a.out / "best.pth")
            print(f"  new best (epoch {epoch})", flush=True)
        with hist.open("a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{stats['loss']:.3f}", f"{v['jhu']['val_mae']:.2f}",
                                    f"{v['jhu']['val_mean_rel_pct']:.2f}", f"{v['dc']['val_mae']:.2f}",
                                    f"{v['dc']['val_mean_rel_pct']:.2f}", ok, round(time.time() - t0)])
    print(f"best epoch {best['epoch']} (0 means no epoch beat the start model under the guard), JHU val MAE {best['jhu_mae']:.2f}")


if __name__ == "__main__":
    main()
