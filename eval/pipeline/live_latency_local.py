"""Live latency on a local GPU, the same measurement as the Kaggle kernel (step 29, sprint p2/p3).

Same method as ``eval/pipeline/kaggle/live_latency/run.py``:
* the source is 1200 frames (DroneCrowd test 11, 23, 70 and train 71 back to back, 48 s);
* each stream starts at a different clip;
* each stream is ``manage.py run_stream <frames> --fps 25 --modules all`` (frames read at real
  time, every model, samples written as made);
* N workers start together and are summarised by ``live_latency.summarize``. That gives capture
  to sample ready per layer over the time all N were live, plus nvidia-smi peak GPU memory.

The differences are local paths, frames symlinked from the dataset (local disk, no copy), and a
fresh ``CLIPS_ROOT`` under ``--out``. ``--modules all`` now includes the Tier 2 ``risk`` layer.
Run it under the team GPU lock:

    infra/pc/gpu-job.sh python eval/pipeline/live_latency_local.py \\
        --dronecrowd data/dronecrowd --counts 1 3 4 --out runs/p2/ada4000/live
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from live_latency import summarize, table

SOURCE = [("test_data-001/test_data", "011"), ("test_data-001/test_data", "023"),
          ("test_data-001/test_data", "070"), ("train_data-002/train_data", "071")]


def gpu() -> tuple[str, int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True,
                         check=False).stdout.strip().splitlines()
    if not out:
        return "none", -1
    name, used = out[0].rsplit(",", 1)
    return name.strip(), int(used)


def make_sources(dronecrowd: Path, frames: Path, n: int) -> list[Path]:
    """``n`` folders of the 1200 frame source, each rotated to start at a different clip."""
    names = []
    for split, seq in SOURCE:
        names += sorted((dronecrowd / split / "images").glob(f"img{seq}*.jpg"))
    if len(names) != 1200:
        raise SystemExit(f"expected 1200 source frames, found {len(names)} under {dronecrowd}")
    folders = []
    for i in range(n):
        folder = frames / f"s{i}"
        folder.mkdir(parents=True)
        start = i * len(names) // len(SOURCE)
        for j, src in enumerate(names[start:] + names[:start]):
            (folder / f"{j:04d}.jpg").symlink_to(src.resolve())
        folders.append(folder)
    return folders


def run_streams(n: int, sources: list[Path], env: dict, out: Path, timeout_s: float) -> dict:
    streams = Path(env["CLIPS_ROOT"]) / ".streams"
    before = set(streams.iterdir()) if streams.is_dir() else set()
    peak, deadline = 0, time.monotonic() + timeout_s
    backend = REPO / "apps" / "backend"
    with contextlib.ExitStack() as stack:
        logs = [stack.enter_context(open(out / f"stream_{n}_{i}.log", "w")) for i in range(n)]
        procs = [subprocess.Popen([sys.executable, "manage.py", "run_stream", str(sources[i]),
                                   "--fps", "25", "--modules", "all", "--name", f"s{i}"],
                                  env=env, cwd=backend, stdout=logs[i], stderr=subprocess.STDOUT)
                 for i in range(n)]
        while any(p.poll() is None for p in procs):
            if time.monotonic() > deadline:
                for p in procs:
                    p.kill()
                raise RuntimeError(f"{n} streams did not finish in {timeout_s:.0f} s")
            peak = max(peak, gpu()[1])
            time.sleep(1)
    codes = [p.returncode for p in procs]
    print(f"{n} streams: exit codes {codes}, GPU memory peak {peak} MB", flush=True)
    if any(codes) or not streams.is_dir():
        raise SystemExit(f"{n} streams: a worker failed (exit codes {codes}); see "
                         f"{out}/stream_{n}_*.log")
    folders = sorted(set(streams.iterdir()) - before)
    dest = out / f"streams_{n}"
    for f in folders:
        (dest / f.name).mkdir(parents=True)
        for name in ("samples.jsonl", "status.json", "log.txt"):
            if (f / name).exists():
                shutil.copy2(f / name, dest / f.name / name)
    result = summarize(folders)
    result["gpu_memory_peak_mb"] = peak
    result["exit_codes"] = codes
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dronecrowd", type=Path, default=REPO / "data" / "dronecrowd")
    ap.add_argument("--counts", type=int, nargs="+", default=[1, 3, 4])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--timeout", type=float, default=900, help="s per stream count")
    a = ap.parse_args()

    out = a.out.resolve()
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new --out")
    out.mkdir(parents=True)
    clips = out / "clips"
    clips.mkdir()
    sources = make_sources(a.dronecrowd, out / "frames", max(a.counts))
    name, _ = gpu()
    env = {**os.environ, "PYTHONPATH": str(REPO / "ml" / "src"), "CLIPS_ROOT": str(clips),
           "PIPELINE_DEVICE": "cuda", "MAX_STREAMS": str(max(a.counts)),
           "YOLO_CONFIG_DIR": str(out / "ultralytics")}
    meta = {"gpu": name, "machine": platform.node(), "cpu_threads": os.cpu_count(),
            "source": "DroneCrowd test 11, 23, 70 + train 71, 1200 frames, 25 fps"}
    print(json.dumps(meta), flush=True)
    results = []
    for n in a.counts:
        results.append(run_streams(n, sources, env, out, a.timeout))
        (out / "result.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    (out / "latency.md").write_text(table(results) + "\n")
    print(table(results))
    shutil.rmtree(out / "frames", ignore_errors=True)  # symlinks only


if __name__ == "__main__":
    main()
