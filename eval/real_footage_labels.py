"""Labelled crops of the real drone clips (roadmap phase 3, decision 0035): crops, pre fill, click tool.

The owner labels head points on fixed crops; Claude only prepares them. Steps:

    # 1. choose the crops (rule below, fixed before anyone labels) and cut them out
    python eval/real_footage_labels.py crops --clips real01,real02,real03,real04
    # 2. pre fill each crop with Model B points (CPU is enough: about 0.7 s per run)
    python eval/real_footage_labels.py prefill --device cpu
    # 3. the click tool on this PC: open http://127.0.0.1:8765 in Chrome
    python eval/real_footage_labels.py serve

Crop rule: 8 frames per clip at the middle of 8 equal parts of the clip (snapped to a density
sample, every 25 frames). Even slots take the 960 x 540 window with the most people by Model A;
odd slots take a window at a seeded random position. Only A's densest windows would avoid the
places where A fails (near the camera), so half the crops are random.

Pre fill: Model B (released) on the crop at four scales (the crop's own pixels and 1/2, 1/3, 1/4
of them, placed on B's 1920 x 1088 input); the scale with the most points is kept. The labels
therefore start from a model output and lean toward B: the record says so.

Files: the crop images are cut from the owner's footage and stay out of git
(``data/outputs/real_footage/crops``). The manifest and the labels are coordinates only and are
tracked (``eval/labels/real_footage``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CLIPS_ROOT = Path(os.environ.get("CLIPS_ROOT", REPO / "data" / "samples"))
IMAGES = REPO / "data" / "outputs" / "real_footage" / "crops"
LABELS = REPO / "eval" / "labels" / "real_footage"
SAMPLES = REPO / "data" / "samples"
PAGE = Path(__file__).resolve().parent / "real_footage_label_tool.html"
CROP_W, CROP_H = 960, 540
FRAMES_PER_CLIP = 8
EVERY = 25  # density sample spacing in frames
SEED = 35  # decision 0035
SCALES = (1.0, 0.5, 1 / 3, 0.25)
NET_W, NET_H = 1920, 1088
CROP_ID = re.compile(r"^real0[1-4]_f\d+$")


def frame_ids(n_frames: int, k: int = FRAMES_PER_CLIP) -> list[int]:
    """Middles of ``k`` equal parts of the clip, snapped down to a density sample."""
    return [int((i + 0.5) * n_frames / k) // EVERY * EVERY for i in range(k)]


def people_map(grid: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Zone counts spread evenly over the zone's pixels: (h, w) people per pixel."""
    w, h = size
    rows, cols = grid.shape
    ys = np.minimum((np.arange(h) * rows) // h, rows - 1)
    xs = np.minimum((np.arange(w) * cols) // w, cols - 1)
    zone_px = (h / rows) * (w / cols)
    return grid[ys][:, xs] / zone_px


def densest_window(grid: np.ndarray, size: tuple[int, int], cw: int = CROP_W, ch: int = CROP_H,
                   step: int = 20) -> tuple[int, int]:
    """Top left corner of the ``cw x ch`` window holding the most people by A."""
    w, h = size
    dens = people_map(np.asarray(grid, float), size)
    ii = np.pad(dens.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best, at = -1.0, (0, 0)
    for y in range(0, h - ch + 1, step):
        for x in range(0, w - cw + 1, step):
            s = ii[y + ch, x + cw] - ii[y, x + cw] - ii[y + ch, x] + ii[y, x]
            if s > best:
                best, at = s, (x, y)
    return at


def choose_crops(clip: dict, density: dict) -> list[dict]:
    w, h = clip["frame_size"]
    rng = np.random.default_rng([SEED, int(clip["clip_id"][-2:])])
    crops = []
    for i, fid in enumerate(frame_ids(clip["n_frames"])):
        if i % 2 == 0:
            x, y = densest_window(np.asarray(density["frames"][str(fid)]["density"]), (w, h))
            how = "densest by A"
        else:
            x, y = int(rng.integers(0, w - CROP_W + 1)), int(rng.integers(0, h - CROP_H + 1))
            how = "random"
        crops.append({"crop_id": f"{clip['clip_id']}_f{fid}", "clip_id": clip["clip_id"],
                      "frame": fid, "box": [x, y, CROP_W, CROP_H], "chosen": how})
    return crops


def read_frame(video: Path, fid: int) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read frame {fid} of {video}")
    return frame


def cmd_crops(a: argparse.Namespace) -> None:
    import cv2

    manifest = []
    IMAGES.mkdir(parents=True, exist_ok=True)
    for clip_id in a.clips.split(","):
        d = CLIPS_ROOT / clip_id
        clip = json.loads((d / "clip.json").read_text())
        density = json.loads((d / "layers" / "density.json").read_text())
        for c in choose_crops(clip, density):
            x, y, w, h = c["box"]
            frame = read_frame(d / "video.mp4", c["frame"])
            cv2.imwrite(str(IMAGES / f"{c['crop_id']}.png"), frame[y:y + h, x:x + w])
            manifest.append(c)
    LABELS.mkdir(parents=True, exist_ok=True)
    (LABELS / "crops.json").write_text(json.dumps(
        {"rule": __doc__.split("Crop rule: ")[1].split("\n\n")[0].replace("\n", " "),
         "crops": manifest}, indent=1) + "\n")
    print(f"{len(manifest)} crops -> {IMAGES}, manifest {LABELS / 'crops.json'}")


def on_canvas(crop: np.ndarray, scale: float) -> tuple[np.ndarray, float, float]:
    """The crop resized by ``scale`` on a mean grey 1920 x 1088 canvas, so B sees it unstretched.

    Returns the canvas and the factor from canvas pixels back to crop pixels (x and y).
    """
    import cv2

    h, w = crop.shape[:2]
    sw, sh = round(w * scale), round(h * scale)
    k = min(1.0, NET_W / sw, NET_H / sh)  # a crop larger than the input is shrunk to fit
    sw, sh = round(sw * k), round(sh * k)
    canvas = np.full((NET_H, NET_W, 3), 97, np.uint8)
    canvas[:sh, :sw] = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
    return canvas, w / sw, h / sh


def cmd_prefill(a: argparse.Namespace) -> None:
    import cv2
    from sentinel_ml.pipeline.registry import BUILDERS

    module = BUILDERS["points"](a.device)
    thr = module.cfg.score_thr
    manifest = json.loads((LABELS / "crops.json").read_text())["crops"]
    out = {}
    for c in manifest:
        crop = cv2.imread(str(IMAGES / f"{c['crop_id']}.png"))
        h, w = crop.shape[:2]
        tried = {}
        for s in SCALES:
            canvas, kx, ky = on_canvas(crop, s)
            pts = module.detector(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            pts = pts[pts[:, 2] >= thr]
            xy = pts[:, :2] * [kx, ky]
            keep = (xy[:, 0] < w) & (xy[:, 1] < h)
            tried[round(s, 3)] = np.round(xy[keep], 1).tolist()
        best = max(tried, key=lambda s: len(tried[s]))
        out[c["crop_id"]] = {"source": f"Model B released, score at least {thr:.2f}",
                             "scale": best, "counts_by_scale": {str(s): len(p) for s, p in tried.items()},
                             "points": tried[best]}
        print(c["crop_id"], {s: len(p) for s, p in tried.items()}, "kept", best)
    (LABELS / "prefill.json").write_text(json.dumps(out) + "\n")


def label_path(crop_id: str) -> Path:
    if not CROP_ID.match(crop_id):
        raise ValueError(crop_id)
    return LABELS / f"{crop_id}.json"


def check_label(doc: dict, crop: dict) -> dict:
    """The saved label, with points inside the crop; raises ValueError on a bad document."""
    w, h = crop["box"][2], crop["box"][3]
    pts = doc.get("points")
    if not isinstance(pts, list):
        raise TypeError("points must be a list")
    clean = []
    for p in pts:
        if not (isinstance(p, list) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p)):
            raise ValueError("each point is [x, y]")
        if not (0 <= p[0] < w and 0 <= p[1] < h):
            raise ValueError(f"point {p} is outside the crop")
        clean.append([round(float(p[0]), 1), round(float(p[1]), 1)])
    region = doc.get("region")
    if region is not None:
        ok = (isinstance(region, list) and len(region) == 4 and all(isinstance(v, (int, float)) for v in region)
              and region[2] > 0 and region[3] > 0 and region[0] >= 0 and region[1] >= 0
              and region[0] + region[2] <= w and region[1] + region[3] <= h)
        if not ok:
            raise ValueError("region is [x, y, w, h] inside the crop")
        region = [round(float(v), 1) for v in region]
    status = doc.get("status", "partial")
    if status not in ("partial", "done"):
        raise ValueError("status is partial or done")
    return {"crop_id": crop["crop_id"], "clip_id": crop["clip_id"], "frame": crop["frame"],
            "box": crop["box"], "status": status, "annotator": "owner",
            "started_from": doc.get("started_from", "Model B pre fill"),
            "note": str(doc.get("note", ""))[:500], "count": len(clean), "points": clean, "region": region,
            "updated": datetime.now(UTC).isoformat(timespec="seconds")}


class Handler(BaseHTTPRequestHandler):
    manifest: ClassVar[dict] = {}
    prefill: ClassVar[dict] = {}

    def log_message(self, *args) -> None:  # keep the terminal quiet
        pass

    def send(self, code: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, code: int, doc) -> None:
        self.send(code, json.dumps(doc).encode())

    def crop(self, crop_id: str) -> dict | None:
        return self.manifest.get(crop_id)

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/":
            return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/crops":
            rows = []
            for c in self.manifest.values():
                p = label_path(c["crop_id"])
                lab = json.loads(p.read_text()) if p.is_file() else None
                rows.append({**c, "status": lab["status"] if lab else "new",
                             "count": lab["count"] if lab else None,
                             "prefill": len(self.prefill.get(c["crop_id"], {}).get("points", []))})
            return self.send_json(200, rows)
        m = re.fullmatch(r"/api/labels/([\w]+)", path)
        if m and self.crop(m[1]):
            p = label_path(m[1])
            if p.is_file():
                return self.send_json(200, json.loads(p.read_text()))
            pre = self.prefill.get(m[1], {})
            return self.send_json(200, {"status": "new", "points": pre.get("points", []),
                                        "started_from": pre.get("source", "nothing"), "note": ""})
        m = re.fullmatch(r"/images/([\w]+)\.png", path)
        if m and self.crop(m[1]):
            return self.send(200, (IMAGES / f"{m[1]}.png").read_bytes(), "image/png")
        self.send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        m = re.fullmatch(r"/api/labels/([\w]+)", self.path)
        crop = self.crop(m[1]) if m else None
        if crop is None:
            return self.send_json(404, {"error": "not found"})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if size > 2_000_000:
                raise ValueError("too large")
            doc = check_label(json.loads(self.rfile.read(size)), crop)
        except (ValueError, TypeError) as e:  # JSONDecodeError is a ValueError
            return self.send_json(400, {"error": str(e)})
        path = label_path(crop["crop_id"])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=0) + "\n")
        tmp.replace(path)
        self.send_json(200, {"saved": doc["count"], "updated": doc["updated"]})


def cmd_serve(a: argparse.Namespace) -> None:
    Handler.manifest = {c["crop_id"]: c for c in
                        json.loads((LABELS / "crops.json").read_text())["crops"]}
    pre = LABELS / "prefill.json"
    Handler.prefill = json.loads(pre.read_text()) if pre.is_file() else {}
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)  # this PC only
    print(f"label tool on http://127.0.0.1:{a.port} ({len(Handler.manifest)} crops)")
    server.serve_forever()


def density_count_in_box(clip_id: str, frame: int, box: list) -> float | None:
    """Model A's count inside a crop box: the saved density grid of the clip at that frame, cells weighted by overlap."""
    f = SAMPLES / clip_id / "layers" / "density.json"
    if not f.is_file():
        return None
    d = json.loads(f.read_text())
    fr = d["frames"].get(str(frame))
    if fr is None:
        return None
    rows, cols = d["grid"]["rows"], d["grid"]["cols"]
    fw, fh = d["frame_size"]
    cw, ch = fw / cols, fh / rows
    x0, y0, bw, bh = box
    total = 0.0
    for r in range(rows):
        for c in range(cols):
            ox = max(0.0, min(x0 + bw, (c + 1) * cw) - max(x0, c * cw))
            oy = max(0.0, min(y0 + bh, (r + 1) * ch) - max(y0, r * ch))
            if ox and oy:
                total += fr["density"][r][c] * (ox * oy) / (cw * ch)
    return total


def cmd_score(a: argparse.Namespace) -> None:
    """Score model B against the saved labels (status done): point F1 at a pixel radius and count error.

    Dev clips (tune on these): real01, real02. Held out (score once, frozen): real03, real04.
    """
    import cv2
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    from sentinel_ml.pipeline.registry import BUILDERS

    module = BUILDERS["points"](a.device)
    thr = module.cfg.score_thr
    groups = {"dev": ("real01", "real02"), "held_out": ("real03", "real04")}
    tally: dict = {}
    per_crop = {}
    for p in sorted(LABELS.glob("real*_f*.json")):
        doc = json.loads(p.read_text())
        if doc.get("status") != "done":
            continue
        gt = np.array(doc["points"], float).reshape(-1, 2)
        crop = cv2.imread(str(IMAGES / f"{doc['crop_id']}.png"))
        h, w = crop.shape[:2]
        reg = doc.get("region")  # [x, y, w, h] inside the crop: only this part was labelled completely

        def inside(xy, reg=reg):
            if reg is None or not len(xy):
                return xy
            return xy[(xy[:, 0] >= reg[0]) & (xy[:, 0] < reg[0] + reg[2]) & (xy[:, 1] >= reg[1]) & (xy[:, 1] < reg[1] + reg[3])]

        gt = inside(gt)
        scale_rows = {}
        for s in SCALES:
            canvas, kx, ky = on_canvas(crop, s)
            pts = module.detector(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            pts = pts[pts[:, 2] >= thr]
            xy = pts[:, :2] * [kx, ky]
            xy = inside(xy[(xy[:, 0] < w) & (xy[:, 1] < h)])
            tp = 0
            if len(xy) and len(gt):
                r, c = linear_sum_assignment(cdist(xy, gt))
                tp = int((cdist(xy, gt)[r, c] <= a.radius).sum())
            scale_rows[round(s, 3)] = (tp, len(xy), len(gt))
        best = max(scale_rows, key=lambda s: scale_rows[s][1])  # the prefill rule: most points
        bx, by = doc["box"][0], doc["box"][1]
        abox = doc["box"] if reg is None else [bx + reg[0], by + reg[1], reg[2], reg[3]]
        a_count = density_count_in_box(doc["clip_id"], doc["frame"], abox)
        per_crop[doc["crop_id"]] = {"gt": len(gt), "best_scale": best, "tp_pred_gt": scale_rows[best],
                                    "a_count": None if a_count is None else round(a_count, 1)}
        group = next((g for g, clips in groups.items() if doc["clip_id"] in clips), "other")
        for key in (group, doc["clip_id"]):
            t = tally.setdefault(key, [0, 0, 0, 0.0, 0, 0.0, 0.0])
            tp, npred, ngt = scale_rows[best]
            t[0] += tp; t[1] += npred; t[2] += ngt; t[3] += abs(npred - ngt); t[4] += 1
            if a_count is not None:
                t[5] += a_count; t[6] += abs(a_count - ngt)
    report = {}
    for key, (tp, npred, ngt, abserr, n, a_sum, a_abs) in tally.items():
        pr = tp / npred if npred else 0.0
        rc = tp / ngt if ngt else 0.0
        report[key] = {"crops": n, "gt": ngt, "pred": npred, "precision": round(pr, 3), "recall": round(rc, 3),
                       "f1": round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0,
                       "count_error_pct": round(100 * abs(npred - ngt) / ngt, 1) if ngt else None,
                       "mae_per_crop": round(abserr / n, 1),
                       "a_count": round(a_sum, 1),
                       "a_count_error_pct": round(100 * abs(a_sum - ngt) / ngt, 1) if ngt else None,
                       "a_mae_per_crop": round(a_abs / n, 1)}
        print(key, report[key])
    (LABELS / "score_b.json").write_text(json.dumps({"radius_px": a.radius, "report": report, "per_crop": per_crop}, indent=1) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("crops")
    pc.add_argument("--clips", default="real01,real02,real03,real04")
    pp = sub.add_parser("prefill")
    pp.add_argument("--device", default="cpu")
    ps = sub.add_parser("serve")
    ps.add_argument("--port", type=int, default=8765)
    pe = sub.add_parser("score")
    pe.add_argument("--device", default="cuda")
    pe.add_argument("--radius", type=float, default=10.0)
    a = p.parse_args()
    {"crops": cmd_crops, "prefill": cmd_prefill, "serve": cmd_serve, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
