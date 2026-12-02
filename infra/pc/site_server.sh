#!/usr/bin/env bash
# The site map backend on the GPU PC: Django API, live engine and WebSocket, with the four drone
# streams (density, flow, risk) on the GPU. Holds the team GPU lock while it runs.
#   infra/pc/site_server.sh [port]          (default 8000, listens on 127.0.0.1 only)
# A tunnel (docs/deploy.md) makes it reachable from the deployed frontend.
# Environment, all optional: PIPELINE_DEVICE (cuda), MAX_STREAMS (8), CORS_ALLOWED_ORIGINS,
# CORS_ALLOWED_ORIGIN_REGEXES, DJANGO_ALLOWED_HOSTS, DJANGO_SECRET_KEY, DJANGO_DEBUG,
# SENTINEL_TIER1_API. With DJANGO_DEBUG=0 it runs manage.py check_production first.
# SENTINEL_ENV_FILE: a file of export lines sourced first (kept outside the repository).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PORT="${1:-8000}"
PY="${SENTINEL_PYTHON:-$REPO/../.venv/bin/python}"
[ -x "$PY" ] || PY="$REPO/.venv/bin/python"
[ -x "$PY" ] || { echo "no Python venv found (set SENTINEL_PYTHON)"; exit 1; }

if [ -n "${SENTINEL_ENV_FILE:-}" ]; then
  # shellcheck disable=SC1090
  . "$SENTINEL_ENV_FILE"
fi
cd "$REPO/apps/backend"
export PYTHONPATH="$REPO/ml/src"
export SENTINEL_ENGINE=1 PIPELINE_DEVICE="${PIPELINE_DEVICE:-cuda}" MAX_STREAMS="${MAX_STREAMS:-8}"
"$PY" manage.py migrate --verbosity 0
"$PY" manage.py seed_site
# Production (DJANGO_DEBUG=0, the tunnel): refuse to start with test passwords or dev settings.
if [ "${DJANGO_DEBUG:-1}" = "0" ]; then
  "$PY" manage.py check_production || exit 1
fi
exec "$REPO/infra/pc/gpu-job.sh" "$PY" -m uvicorn config.asgi:application \
    --host 127.0.0.1 --port "$PORT" --ws websockets-sansio --proxy-headers
