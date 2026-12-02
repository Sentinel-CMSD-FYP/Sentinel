"""Fine-tune Model B from the released checkpoint on the team's train clips (decision 0010).

The DOT repo supplies the model, loss, dataset and augmentation; this adds the split of
``data/manifests`` (val and test clips are never read), a shrink-and-pad scale augmentation and a
timed log. Needs the GPU image:

    python -m sentinel_ml.localization.finetune --config ml/configs/finetune_b.yaml --epochs 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from sentinel_ml.localization import data as D


def train_images(manifest: dict, folder: Path, every: int) -> list[Path]:
    """Every ``every``-th frame of the manifest's train clips, in file-name order.

    Raises ``ValueError`` if a train clip is also in val or test, or a train clip has no frames.
    """
    train = set(manifest["train"])
    overlap = train & (set(manifest["val"]) | set(manifest["test"]))
    if overlap:
        raise ValueError(f"clips {sorted(overlap)} are in train and in val or test")
    files = []
    found = set()
    for path in sorted((folder / "images").glob("img*.jpg")):
        match = D.FRAME_RE.match(path.name)
        if match and int(match.group(1)) in train:
            files.append(path)
            found.add(int(match.group(1)))
    if train - found:
        raise ValueError(f"no frames for train clips {sorted(train - found)}")
    return files[::every]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--max-steps", type=int, default=-1, help="stop early (smoke test)")
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    data_cfg = D.load_config(Path(cfg["data_config"]))
    manifest = json.loads(Path(data_cfg["manifest"]).read_text())
    files = train_images(manifest, Path(data_cfg["root"]) / data_cfg["train_dir"],
                         cfg["every"])

    import albumentations as A
    import cv2
    import pytorch_lightning as pl
    import torch
    import yaml as _yaml
    from torch.utils.data import DataLoader

    from sentinel_ml.localization.infer import restricted_torch_load

    repo = Path(cfg["repo_dir"]).resolve()
    sys.path.insert(0, str(repo))
    from src.datamodule.dot_datamodule import DotDatamodule
    from src.model.dot_regressor import DotRegressor

    pl.seed_everything(cfg["seed"], workers=True)
    base = _yaml.safe_load((repo / "configs" / "dronecrowd.yaml").read_text())
    # the empty root gives empty file lists; only the repo's augmentation is wanted from it
    module = DotDatamodule(root_data_path=cfg["out_dir"], dataset="dronecrowd", data_fold=-1,
                           batch_size=cfg["batch_size"], workers=cfg["workers"],
                           data_mean=base["data_mean"], data_std=base["data_std"],
                           image_size=base["image_size"], mask_size=base["mask_size"],
                           mosaic=base["mosaic"])
    dataset = module.train_dataset
    dataset.images_list = files
    scale = A.ShiftScaleRotate(shift_limit=0.0, scale_limit=(cfg["min_scale"] - 1.0, 0.0),
                               rotate_limit=0, border_mode=cv2.BORDER_CONSTANT, value=0,
                               p=cfg["scale_p"])
    dataset.transforms = A.Compose(
        [scale, *dataset.transforms.transforms],
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=True,
                                         label_fields=["labels", "shapes"]))
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
                        num_workers=cfg["workers"], collate_fn=dataset.collate_fn)

    with restricted_torch_load():
        model = DotRegressor.load_from_checkpoint(cfg["checkpoint"], map_location="cpu")
    model._lr = cfg["lr"]
    # the repo steps a cosine schedule with T_max = train_steps // 2: one decay over the run
    steps = len(loader) * a.epochs if a.max_steps < 0 else a.max_steps
    model._train_steps = 2 * steps

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    trainer = pl.Trainer(accelerator="gpu", devices=1, precision="16-mixed",
                         max_epochs=a.epochs, max_steps=a.max_steps, logger=False,
                         enable_checkpointing=False, limit_val_batches=0,
                         num_sanity_val_steps=0, enable_progress_bar=False, benchmark=True,
                         default_root_dir=str(out))
    torch.set_float32_matmul_precision("medium")
    print(f"{len(files)} frames, {len(loader)} steps per epoch, batch {cfg['batch_size']}",
          flush=True)
    start = time.perf_counter()
    trainer.fit(model, train_dataloaders=loader)
    seconds = time.perf_counter() - start
    path = out / f"b_finetune_e{a.epochs}.ckpt"
    trainer.save_checkpoint(path)
    loss = trainer.callback_metrics.get("train_loss_epoch")
    report = {"epochs": a.epochs, "steps": trainer.global_step, "frames": len(files),
              "seconds": round(seconds, 1), "train_loss": None if loss is None else float(loss),
              "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20),
              "checkpoint": str(path), "config": cfg}
    (out / f"train_e{a.epochs}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
