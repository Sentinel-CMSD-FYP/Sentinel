"""Upload a video to a drone through the public tunnel, as the site's Footage source panel does.

Phase 5 item 5 of the roadmap: does a real video reach the GPU PC through ngrok, how long does
it take, and does the drone then replay it with its ground scale measured. The request is the
panel's own (multipart ``file`` and ``name`` to ``/drones/<id>/source``), signed as an
administrator with the server's own secret (as ``soak_check.py``), so no password is typed. With
``--reset-after`` the drone gets its seeded clip back; ``--remove-clip`` deletes the clip the
upload created (only that folder, by the id the server returned).

    set -a; . ../.secrets/site.env; set +a
    PYTHONPATH=$PWD/ml/src:$PWD/apps/backend python eval/pipeline/upload_check.py \\
        --base https://<tunnel> --drone D-04 --file ../drone-footage-videos/04_...mp4 \\
        --reset-after --remove-clip
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import load_check as L

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", required=True, help="the backend as the browser reaches it")
    p.add_argument("--drone", default="D-04")
    p.add_argument("--file", type=Path, required=True)
    p.add_argument("--name", default="Upload check")
    p.add_argument("--admin", default="s.iqbal")
    p.add_argument("--reset-after", action="store_true")
    p.add_argument("--remove-clip", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    headers = {"Authorization": f"Bearer {L.token_for(a.admin)}",
               "ngrok-skip-browser-warning": "1"}
    url = f"{a.base}/api/v1/drones/{a.drone}/source"
    size_mb = a.file.stat().st_size / 1e6
    start = time.perf_counter()
    with a.file.open("rb") as f:
        r = requests.post(url, headers=headers, files={"file": (a.file.name, f, "video/mp4")},
                          data={"name": a.name}, timeout=900)
    seconds = time.perf_counter() - start
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    clip_id = body.get("sourceClipId")
    out = {"status": r.status_code, "size_mb": round(size_mb, 1), "seconds": round(seconds, 1),
           "mb_per_s": round(size_mb / seconds, 2), "clip_id": clip_id,
           "error": body.get("error") if r.status_code >= 400 else None}
    if clip_id:
        lib = requests.get(f"{a.base}/api/v1/footage", headers=headers, timeout=60).json()
        entry = next((c for c in lib if c["clipId"] == clip_id), None)
        camera = (entry or {}).get("camera") or {}
        out["scale_fits"] = len(camera.get("scale_fits") or [])
        out["scale_seconds"] = (camera.get("scale_source") or {}).get("seconds")
    print(json.dumps(out), flush=True)
    if a.reset_after:
        requests.post(url, headers=headers, json={"reset": True}, timeout=120)
    keep = clip_id is None or clip_id.startswith(("real0", "seq", "live_"))
    if a.remove_clip and not keep:
        clips = REPO / "data" / "samples" / clip_id
        if clips.is_dir() and (clips / "clip.json").is_file():
            shutil.rmtree(clips)  # the clip this check created, nothing else
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
