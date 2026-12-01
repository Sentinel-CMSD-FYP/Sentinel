"""Model C precision, recall and F1 per class on the val images, at the operating point the
pipeline uses (confidence and class wise NMS from the config; nothing is tuned here).

    python eval/infrastructure_yolo26/class_f1.py --out runs/infra_f1

A prediction counts for a ground truth object of the same class when their masks overlap with
IoU >= 0.5; each object is matched at most once, predictions taken highest score first. Val is
the scene split's 30 images (they also chose the best epoch, so the figures are optimistic).
They are reported for all of val and for the val images of labelling batch 1, the only batch a
person reviewed (the other batches are model drafts submitted unchecked).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from sentinel_ml.infrastructure import InfraConfig, InfraModel

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "ml" / "configs" / "infrastructure_yolo26.yaml"
IOU = 0.5
# Labelling batch 1 (2026.10.19): frame 150 of these clips, labelled and reviewed by hand.
BATCH1 = {f"img{c:03d}150" for c in (1, 6, 12, 22, 25, 31, 34, 39, 42, 45, 48, 51, 55, 58, 70,
                                     71, 74, 75, 76, 78, 81, 84, 85, 87, 88, 91, 100, 103, 106,
                                     110)}


def read_labels(path: Path, size: tuple[int, int]) -> list[tuple[int, np.ndarray]]:
    """[(class id, polygon in pixels)] of a YOLO segmentation label file."""
    w, h = size
    out = []
    for row in path.read_text().split("\n"):
        parts = row.split()
        if len(parts) >= 7:
            xy = np.array(parts[1:], np.float32).reshape(-1, 2) * (w, h)
            out.append((int(parts[0]), xy))
    return out


def mask_of(polygon: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    mask = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 1)
    return mask.astype(bool)


def match(preds: list[tuple[float, np.ndarray]], truths: list[np.ndarray],
          iou: float = IOU) -> tuple[int, int, int]:
    """(true positives, false positives, false negatives) of one class in one image.
    ``preds`` are (score, mask), ``truths`` masks."""
    free = list(range(len(truths)))
    tp = 0
    for _, mask in sorted(preds, key=lambda p: -p[0]):
        best, best_iou = None, iou
        for i in free:
            union = np.logical_or(mask, truths[i]).sum()
            value = np.logical_and(mask, truths[i]).sum() / union if union else 0.0
            if value >= best_iou:
                best, best_iou = i, value
        if best is not None:
            free.remove(best)
            tp += 1
    return tp, len(preds) - tp, len(free)


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def table(counts: dict[str, list[int]]) -> list[str]:
    def cell(v):
        return "none" if v is None else f"{v:.3f}"

    rows = ["| class | objects | TP | FP | FN | precision | recall | F1 |", "|" + "---|" * 8]
    total = [sum(c[i] for c in counts.values()) for i in range(3)]
    for name, c in [*counts.items(), ("all", total)]:
        r = prf(*c)
        rows.append(f"| {name} | {r['tp'] + r['fn']} | {r['tp']} | {r['fp']} | {r['fn']} | "
                    f"{cell(r['precision'])} | {cell(r['recall'])} | {cell(r['f1'])} |")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=REPO / "data" / "infra_labels")
    ap.add_argument("--split", type=Path, default=REPO / "data" / "manifests" / "infra_split.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device")
    args = ap.parse_args()

    raw = yaml.safe_load(CONFIG.read_text())
    cfg = InfraConfig.from_yaml(CONFIG).__dict__ | {"weights": str(REPO / raw["weights"])}
    if args.device:
        cfg["device"] = args.device
    model = InfraModel(InfraConfig(**cfg))
    names = list(raw["classes"])
    stems = json.loads(args.split.read_text())["val"]
    groups = {"val": stems, "val, batch 1 (reviewed)": [s for s in stems if s in BATCH1]}
    counts = {g: {n: [0, 0, 0] for n in names} for g in groups}
    for stem in stems:
        frame = cv2.imread(str(args.data / "images" / f"{stem}.jpg"))
        if frame is None:
            raise FileNotFoundError(stem)
        size = (frame.shape[1], frame.shape[0])
        truths = read_labels(args.data / "labels" / f"{stem}.txt", size)
        preds = model.predict(frame)
        for k, name in enumerate(names):
            got = match([(p["score"], mask_of(np.array(p["polygon"]), size))
                         for p in preds if p["cls"] == name],
                        [mask_of(xy, size) for c, xy in truths if c == k])
            for group, members in groups.items():
                if stem in members:
                    counts[group][name] = [a + b for a, b in zip(counts[group][name], got,
                                                                 strict=True)]
    args.out.mkdir(parents=True, exist_ok=True)
    text = [f"Model C, mask IoU {IOU}, confidence {cfg['conf']}, NMS IoU {cfg['nms_iou']}", ""]
    for group, members in groups.items():
        text += [f"## {group}: {len(members)} images", "", *table(counts[group]), ""]
    (args.out / "class_f1.md").write_text("\n".join(text))
    (args.out / "class_f1.json").write_text(json.dumps(
        {g: {n: prf(*c) for n, c in v.items()} for g, v in counts.items()}, indent=2))
    print("\n".join(text))


if __name__ == "__main__":
    main()
