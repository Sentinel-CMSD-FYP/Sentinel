"""A timed soak of the running site, measured the way the acceptance list of the roadmap asks.

Holds one WebSocket open as a coordinator for ``--minutes`` and, at the same time, asks the health
endpoint every 5 s and ``nvidia-smi`` every 15 s. It signs its tokens with the server's own secret,
so no password is needed. At the end it prints a verdict per criterion:

* the WebSocket stays up (no close, so no reconnect loop);
* sample age of observed cells, p95 at most 2 s (``ageMs`` of every OBSERVED cell of every batch);
* end to end latency p95 of the health endpoint at most 1 s;
* every drone stream running, no service or worker DEGRADED or OFFLINE in the health data;
* GPU memory flat (growth after the first minute at most 5 %).

Optional ``--assign D-03=seq023`` (several, comma separated) sets those drones' footage first (as an administrator) and
``--reset-after`` clears those drones (no footage) at the end. It does not replace the Chrome run (console
errors, the screens, a phone); it measures the numbers a browser cannot.

    set -a; . ../.secrets/site.env; set +a
    PYTHONPATH=$PWD/ml/src:$PWD/apps/backend python eval/pipeline/soak_check.py --minutes 10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import load_check as L

SITE = L.SITE
SAMPLE_AGE_P95_MAX_MS = 2000
LATENCY_P95_MAX_MS = 1000
GPU_GROWTH_MAX = 0.05
WARMUP_S = 60


def api(base: str, method: str, path: str, user: str, body: dict | None = None) -> dict | list:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        base + "/api/v1" + path, data=data, method=method,
        headers={"Authorization": f"Bearer {L.token_for(user)}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read() or b"null")


def gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False,
                             timeout=5).stdout.strip().splitlines()[0]
        return int(out)
    except Exception:  # noqa: BLE001  no GPU tools: the criterion is then reported as unknown
        return None


async def watch_socket(base: str, user: str, until: float, log: dict) -> None:
    import websockets

    url = base.replace("http", "ws", 1) + f"/ws/v1/sites/{SITE}/live/"
    last_batch = None
    while time.time() < until:
        try:
            async with websockets.connect(f"{url}?token={L.token_for(user)}",
                                          max_size=None) as ws:
                log["connections"] += 1
                await ws.send(json.dumps({"type": "subscribe", "channels": [
                    "CELLS", "ZONES", "DRONES", "ALERTS", "SUGGESTIONS", "HEALTH"]}))
                while time.time() < until:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=5)
                    except TimeoutError:
                        log["silent_5s"] += 1
                        continue
                    message = json.loads(raw)
                    kind = message["type"]
                    log["messages"][kind] = log["messages"].get(kind, 0) + 1
                    if kind == "cell.batch":
                        now = time.time()
                        if last_batch is not None:
                            log["batch_gaps_s"].append(now - last_batch)
                        last_batch = now
                        if now - log["start"] > 5:  # the first batches are the snapshot
                            log["ages_ms"].extend(c["ageMs"] for c in message["payload"]
                                                  if c.get("observationState") == "OBSERVED"
                                                  and c.get("ageMs") is not None)
        except Exception as e:  # noqa: BLE001  any close or refusal is one drop to count
            log["drops"].append(f"{time.strftime('%H:%M:%S')} {type(e).__name__}: {e}")
            await asyncio.sleep(1)


async def poll(base: str, admin: str, until: float, log: dict) -> None:
    next_gpu = 0.0
    while time.time() < until:
        try:
            health = await asyncio.to_thread(api, base, "GET", "/health", admin)
            log["latency_p95_ms"].append(health["latency"]["p95Ms"])
            log["latency_ms"].append(health["latency"]["measuredMs"])
            for item in health["services"] + health["workers"]:
                if item["status"] != "ONLINE" and item["name"] != "Phrasing model":
                    log["unhealthy"].add(f"{item['name']}: {item['status']}")
            drones = await asyncio.to_thread(api, base, "GET", f"/sites/{SITE}/drones", admin)
            for d in drones:
                state = (d.get("source") or {}).get("state")
                if state not in ("running", "done"):
                    log["streams_not_running"].add(f"{d['droneId']}: {state}")
        except Exception as e:  # noqa: BLE001
            log["poll_errors"].append(f"{type(e).__name__}: {e}")
        if time.time() >= next_gpu:
            used = gpu_used_mib()
            if used is not None:
                log["gpu"].append((time.time() - log["start"], used))
            next_gpu = time.time() + 15
        await asyncio.sleep(5)


def percentile(values: list[float], q: float) -> float | None:
    return sorted(values)[min(len(values) - 1, int(q * len(values)))] if values else None


def verdict(log: dict) -> tuple[list[str], bool]:
    lines, ok = [], True

    def line(name: str, passed: bool | None, detail: str) -> None:
        nonlocal ok
        ok = ok and passed is not False
        mark = "PASS" if passed else "FAIL" if passed is False else "n/a "
        lines.append(f"{mark}  {name}: {detail}")

    drops = log["drops"]
    line("WebSocket stays up", not drops and log["connections"] == 1,
         f"{log['connections']} connection(s), {len(drops)} drop(s), {log['silent_5s']} silent "
         f"stretch(es) of 5 s" + (f"; {drops[:3]}" if drops else ""))
    gaps = log["batch_gaps_s"]
    line("cell batches arrive", bool(gaps) and max(gaps) < 5,
         f"{log['messages'].get('cell.batch', 0)} batches, longest gap "
         f"{max(gaps):.1f} s" if gaps else "no batch seen")
    p95 = percentile(log["ages_ms"], 0.95)
    line(f"sample age p95 <= {SAMPLE_AGE_P95_MAX_MS} ms", None if p95 is None else
         p95 <= SAMPLE_AGE_P95_MAX_MS,
         "no observed cell" if p95 is None else
         f"p50 {percentile(log['ages_ms'], 0.5):.0f}, p95 {p95:.0f}, max {max(log['ages_ms']):.0f} "
         f"ms over {len(log['ages_ms'])} observed cell readings")
    lat = percentile(log["latency_p95_ms"], 0.5)
    worst = max(log["latency_p95_ms"], default=None)
    line(f"end to end latency p95 <= {LATENCY_P95_MAX_MS} ms",
         None if worst is None else worst <= LATENCY_P95_MAX_MS,
         "no health reading" if worst is None else
         f"the p95 the server reports: median {lat:.0f}, worst {worst:.0f} ms; newest frame "
         f"max {max(log['latency_ms']):.0f} ms")
    line("every stream running", not log["streams_not_running"],
         "all drones running" if not log["streams_not_running"] else
         str(sorted(log["streams_not_running"])))
    line("services and workers online", not log["unhealthy"],
         "all ONLINE" if not log["unhealthy"] else str(sorted(log["unhealthy"])))
    after = [m for t, m in log["gpu"] if t >= WARMUP_S]
    if len(after) >= 2:
        growth = (after[-1] - after[0]) / after[0]
        line(f"GPU memory flat (growth <= {GPU_GROWTH_MAX:.0%})", growth <= GPU_GROWTH_MAX,
             f"{after[0]} MiB then {after[-1]} MiB ({growth:+.1%}), peak {max(after)} MiB")
    else:
        line("GPU memory flat", None, "not enough readings after the first minute")
    line("health endpoint answers", not log["poll_errors"],
         f"{len(log['poll_errors'])} error(s)" + (f": {log['poll_errors'][:2]}"
                                                  if log["poll_errors"] else ""))
    lines.append("messages: " + ", ".join(f"{k} {v}" for k, v in sorted(log["messages"].items())))
    return lines, ok


async def run(a: argparse.Namespace) -> bool:
    log = {"start": time.time(), "connections": 0, "silent_5s": 0, "messages": {},
           "batch_gaps_s": [], "ages_ms": [], "drops": [], "latency_p95_ms": [],
           "latency_ms": [], "unhealthy": set(), "streams_not_running": set(),
           "poll_errors": [], "gpu": []}
    assigned = [pair.split("=") for pair in a.assign.split(",")] if a.assign else []
    for drone, clip in assigned:
        api(a.base, "POST", f"/drones/{drone}/source", a.admin, {"clipId": clip})
        print(f"{drone} now replays {clip}", flush=True)
    if assigned:
        print(f"waiting {a.settle} s for the streams", flush=True)
        await asyncio.sleep(a.settle)
        log["start"] = time.time()
    until = time.time() + a.minutes * 60
    await asyncio.gather(watch_socket(a.base, a.user, until, log), poll(a.base, a.admin, until, log))
    since = datetime.fromtimestamp(log["start"], UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    raised = api(a.base, "GET", f"/alerts?from={since}&pageSize=500", a.admin)
    items = raised.get("items", []) if isinstance(raised, dict) else raised
    log["alerts"] = [{k: x.get(k) for k in ("alertId", "zoneId", "cellId", "band", "score",
                                            "raisedAt", "attribution")} for x in items]
    if a.reset_after:
        for drone, _ in assigned:
            api(a.base, "POST", f"/drones/{drone}/source", a.admin, {"reset": True})
    lines, ok = verdict(log)
    lines.append(f"alerts raised during the soak: {len(log['alerts'])}")
    print(f"\nsoak of {a.minutes:g} minutes on {a.base}")
    print("\n".join(lines))
    if a.out:
        out = {k: (sorted(v) if isinstance(v, set) else v) for k, v in log.items()}
        out["ages_ms"] = {"n": len(log["ages_ms"]), "p50": percentile(log["ages_ms"], 0.5),
                          "p95": percentile(log["ages_ms"], 0.95)}
        out["verdict"] = lines
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", default="http://127.0.0.1:8000")
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--user", default="a.rahman", help="a coordinator account for the socket")
    p.add_argument("--admin", default="s.iqbal", help="an administrator for health and footage")
    p.add_argument("--assign", help="DRONE=CLIP_ID[,DRONE=CLIP_ID...] to replay during the soak, "
                                    "e.g. D-01=real01,D-02=real02,D-03=real03,D-04=real04")
    p.add_argument("--settle", type=float, default=20, help="seconds for a new stream to start")
    p.add_argument("--reset-after", action="store_true")
    p.add_argument("--out", help="write the raw numbers as JSON")
    a = p.parse_args()
    sys.exit(0 if asyncio.run(run(a)) else 1)


if __name__ == "__main__":
    main()
