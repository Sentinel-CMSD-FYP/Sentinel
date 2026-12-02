"""Load check of the site API: every GET endpoint, concurrent, against a running backend.

Signs a short lived token for the administrator account with the server's own secret (so no
password is needed and none is printed), then asks every endpoint ``--rounds`` times from
``--workers`` threads and reports latency percentiles and status codes. It reads only; it never
changes state. A 5xx, a timeout or a connection error is a failure (exit 1).

    set -a; . ../.secrets/site.env; set +a        # the same environment as the server
    PYTHONPATH=$PWD/ml/src:$PWD/apps/backend python eval/pipeline/load_check.py
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime, timedelta

SITE = "site-01"


def token_for(user: str) -> str:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
    import django

    django.setup()
    from apps.ops.auth import make_token

    return make_token(user, "access")


def get(base: str, path: str, token: str, timeout: float) -> tuple[int, float, bytes]:
    request = urllib.request.Request(base + "/api/v1" + path, headers={
        "Authorization": f"Bearer {token}", "Accept": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            return response.status, time.perf_counter() - start, body
    except urllib.error.HTTPError as e:
        return e.code, time.perf_counter() - start, e.read()
    except Exception as e:  # noqa: BLE001  a timeout or a refused connection
        return 0, time.perf_counter() - start, str(e).encode()


def iso(t: datetime) -> str:
    return t.isoformat().replace("+00:00", "Z")


def endpoints(base: str, token: str, timeout: float) -> list[str]:
    """The GET paths to hit, with ids taken from the running site."""
    now = datetime.now(UTC)
    window = urllib.parse.urlencode({"from": iso(now - timedelta(minutes=10)), "to": iso(now)})
    status, _, body = get(base, f"/sites/{SITE}/drones", token, timeout)
    drones = json.loads(body) if status == 200 else []
    status, _, body = get(base, f"/sites/{SITE}/state", token, timeout)
    cells = json.loads(body).get("cells", []) if status == 200 else []
    cell = cells[0]["cellId"] if cells else "c-0-0"
    drone = drones[0]["droneId"] if drones else "D-01"
    return ["/auth/me", "/sites", f"/sites/{SITE}", f"/sites/{SITE}/state",
            f"/sites/{SITE}/grid", f"/sites/{SITE}/zones",
            f"/sites/{SITE}/zones/history?{window}&step=5000", f"/sites/{SITE}/exits",
            f"/sites/{SITE}/thresholds", f"/sites/{SITE}/drones",
            f"/sites/{SITE}/replay?{window}&step=5000", f"/sites/{SITE}/analytics?{window}",
            f"/cells/{cell}/history?{window}", f"/drones/{drone}", "/alerts", "/suggestions", "/history/events", "/health",
            "/users", "/roles", "/audit-log", "/footage"]


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", default="http://127.0.0.1:8000")
    p.add_argument("--user", default="s.iqbal", help="an active administrator account")
    p.add_argument("--rounds", type=int, default=30, help="requests per endpoint")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--timeout", type=float, default=10.0)
    p.add_argument("--p95_max_s", type=float, default=1.0, help="report slower endpoints")
    a = p.parse_args()
    token = token_for(a.user)
    paths = endpoints(a.base, token, a.timeout)
    jobs = [path for path in paths for _ in range(a.rounds)]
    results: dict[str, list[tuple[int, float]]] = {path: [] for path in paths}
    start = time.perf_counter()
    with cf.ThreadPoolExecutor(a.workers) as pool:
        futures = {pool.submit(get, a.base, path, token, a.timeout): path for path in jobs}
        for done in cf.as_completed(futures):
            status, seconds, _ = done.result()
            results[futures[done]].append((status, seconds))
    wall = time.perf_counter() - start
    failed, slow = [], []
    print(f"{len(jobs)} requests, {a.workers} workers, {wall:.1f} s, {len(jobs) / wall:.0f} per s")
    print(f"{'endpoint':<62} {'codes':<14} {'p50 ms':>7} {'p95 ms':>7} {'max ms':>7}")
    for path, rows in results.items():
        seconds = [s for _, s in rows]
        codes: dict[int, int] = {}
        for code, _ in rows:
            codes[code] = codes.get(code, 0) + 1
        if any(code == 0 or code >= 500 for code in codes):
            failed.append(path)
        p95 = percentile(seconds, 0.95)
        if p95 > a.p95_max_s:
            slow.append(path)
        label = path.split("?")[0]
        print(f"{label:<62} {','.join(f'{c}x{n}' for c, n in sorted(codes.items())):<14} "
              f"{statistics.median(seconds) * 1000:7.0f} {p95 * 1000:7.0f} {max(seconds) * 1000:7.0f}")
    if slow:
        print("slower than the p95 limit:", ", ".join(slow))
    if failed:
        print("FAILED (5xx, timeout or no connection):", ", ".join(failed))
        sys.exit(1)
    print("no 5xx, no timeout")


if __name__ == "__main__":
    main()
