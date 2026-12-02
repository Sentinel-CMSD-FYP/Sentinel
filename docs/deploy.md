# Running and deploying the site map

The site map (`apps/web`, the Sentinel frontend) talks to the Django backend (`apps/backend`,
app `apps.ops`): the SRS REST API under `/api/v1` and the live WebSocket
`/ws/v1/sites/site-01/live/`. The backend runs on the GPU PC, because every drone stream runs the
density, flow and risk models there. Online, the frontend is a static site on Vercel and reaches
the GPU PC through a tunnel.

```
browser ── https ──> Vercel (apps/web, static)
   │
   └── https + wss ──> tunnel (ngrok) ──> GPU PC 127.0.0.1:8000
                                           uvicorn: API, WebSocket, live engine
                                           4 drone stream workers on the GPU
```

## What the live picture is

Each drone of the fleet (D-01 to D-04) replays one DroneCrowd clip as a live stream, looped,
with Models A (density), D (flow) and the Tier 2 risk rule. The engine (`apps/ops/engine.py`)
writes their outputs once a second onto the 5 m cells under the drone's footprint and applies
the SRS honesty rules: a cell is scored only after 30 s of continuous observation, it turns stale
2 s after its last observation and becomes a gap after 10 s. Zones, alerts with their attribution,
ranked and safeguarded suggestions, outcomes, history, replay, analytics, accounts and the audit
log all come from this backend.

Two things are configured rather than measured, and the UI says so:

* where a drone is on the site: DroneCrowd has no flight log, so its footprint is placed by its
  zone assignment, and battery and registration read "No telemetry";
* the camera: an assumed altitude of 57.4 m with a 69.71 degree lens, which makes the 1920 px
  frame 80 m wide, so every 120 px zone of the density and risk grids is one 5 m cell.
  This is site geometry and differs from the 60 m and 84 degrees assumed for footage without a
  camera (`ml/configs/risk.yaml`); see decision 0033.

The DroneCrowd crowds stay far below the alert threshold: the densest annotated zone of the test
clips is about 1.4 people per m2 at this camera against a critical 5 (decision 0023), so a risk of
about 0.28 at most against 0.70, and alerts are rare with this footage. Risk here is scored from
A's counts alone (`count_rule` `a_only`, decision 0033). That is the honest reading; lowering a zone's threshold in
Configuration, Thresholds is the way to see the alert path during a demo.

## Locally

Terminal 1, the backend (holds the team GPU lock while it runs):

```
infra/pc/site_server.sh
```

It migrates the database, seeds the site (`manage.py seed_site`), then starts uvicorn on
127.0.0.1:8000 with the live engine. The drone streams appear under `data/samples/.streams`; a
stream stops by itself 30 s after the server is gone.

Terminal 2, the frontend:

```
cd apps/web
npm ci
npm run dev
```

Open http://127.0.0.1:5174. The dev server forwards `/api` and `/ws` to the backend, so the
browser sees one origin. The seeded test accounts are `a.rahman` (coordinator), `s.iqbal`
(administrator), `m.tariq` (drone operator) and `n.hassan` (IT), password `sentinel` until
`set_passwords` (below) has been run on that database.

`VITE_BACKEND=mock npm run dev` runs the self contained proposal defence demo instead, with no
backend.

## Online

### 1. Before the backend is reachable from outside

The seeded accounts share a known password. Give every active account a new random password;
the command writes them to a file outside the repository that only you can read (mode 600), and
that file is the only copy:

```
cd apps/backend
PYTHONPATH=../../ml/src ../../../.venv/bin/python manage.py set_passwords --out ~/.sentinel/site_passwords.txt
```

Hand each person their own line. An administrator can change any password later in Accounts.

For a demo, passwords the owner chose (easy to remember) can be set instead. Put lines of the form
`username role password` in the file (other lines are ignored, a later line for the same account
wins, at least 8 characters) and run it with `--from`; it prints only the usernames:

```
PYTHONPATH=../../ml/src ../../../.venv/bin/python manage.py set_passwords --from ~/.sentinel/site_passwords.txt
```

Keep the production settings in a file outside the repository, for example
`~/.sentinel/site.env` (mode 600):

```
export DJANGO_DEBUG=0
export DJANGO_SECRET_KEY="<python -c 'import secrets; print(secrets.token_urlsafe(50))'>"
export DJANGO_ALLOWED_HOSTS="127.0.0.1,localhost,<your tunnel domain>"
export CORS_ALLOWED_ORIGINS="https://<your vercel domain>"
# optional, for Vercel preview builds:
export CORS_ALLOWED_ORIGIN_REGEXES='^https://sentinel[a-z0-9_]*\.vercel\.app$'
```

Then start the backend with it:

```
SENTINEL_ENV_FILE=~/.sentinel/site.env infra/pc/site_server.sh
```

With `DJANGO_DEBUG=0` the script first runs `manage.py check_production`, which refuses to start
while DEBUG is on, the secret key is missing or short, no https origin is allowed, the Tier 1 API
is mounted, or an active account still accepts the seed password.

What production changes:

* Only the site map API (`apps.ops`) is served. The Tier 1 viewer API (clips, uploads, model
  runs, live streams of `apps/frontend`) has no sign in, so it is mounted only while DEBUG is on
  or with `SENTINEL_TIER1_API=1`. Use the Tier 1 viewer locally.
* Sign in is refused for 15 minutes after 5 failed attempts for one username from one address,
  or 20 from one address (the login screen says so).
* The demo account list is not shown on a built site (only in dev, the mock demo, or with
  `VITE_SHOW_DEMO_ACCOUNTS=true`).
* `VITE_ACCOUNT_PICKER=true` (set on the Vercel project for the demo) turns the username field into
  a dropdown of the four active accounts with their roles (a deactivated account is not offered). It
  fills in no password: each person types it.

### 2. The tunnel (ngrok)

Why a tunnel: Vercel cannot reach a PC behind a router or campus network, and SSH alone only lets in
people with an account on this PC. ngrok gives an https address that forwards to port 8000,
WebSockets included, and its free plan includes one fixed domain, so the address the frontend is
built with never changes.

1. Create an ngrok account (the account owner does this) and copy the authtoken.
2. Install the agent on the GPU PC and run `ngrok config add-authtoken <token>` once.
3. In the ngrok dashboard, claim the free static domain.
4. Start it next to the backend: `ngrok http --url=https://<static domain> 8000`.

Check from any machine: `curl https://<static domain>/api/v1/health` answers `{"status": "ok"}`.

To check before relying on it: the free plan shows a warning page to browsers. The frontend
sends the `ngrok-skip-browser-warning` header on every API call, but a browser WebSocket cannot
send headers. If the live map stays on "Connecting" through the tunnel, use a Cloudflare tunnel
instead (`cloudflared tunnel --url http://127.0.0.1:8000`, no warning page; its quick tunnel
address changes on every start, which the `?api=` override below covers).

### 3. Vercel

1. Import the GitHub repository in Vercel (New Project).
2. Root Directory: `apps/web`. Framework preset: Vite (also set in `apps/web/vercel.json`).
3. Environment variable: `VITE_API_BASE = https://<tunnel domain>` (no trailing slash).
4. Deploy. `vercel.json` sends every path to `index.html`, so direct links such as `/fleet/D-01`
   work.

If the tunnel address changes, the deployed site can be pointed at the new one without a
rebuild: open it once as `https://<vercel domain>/?api=https://<new tunnel domain>`. The browser
remembers it; `?api=` with nothing after it goes back to the built in address.

## Checks

| Suite | Command |
| --- | --- |
| backend | `cd apps/backend && PYTHONPATH=../../ml/src ../../../.venv/bin/python -m pytest` |
| frontend | `cd apps/web && npm test && npm run lint && npm run build` |

### Checks against the running site

Both scripts sign their own short lived tokens with the server's secret, so they need the same
environment as the server and no password. They never change state, except that the soak can set
one drone's footage and put it back.

```
set -a; . ../.secrets/site.env; set +a
export PYTHONPATH=$PWD/ml/src:$PWD/apps/backend
../.venv/bin/python eval/pipeline/load_check.py --rounds 30 --workers 8
../.venv/bin/python eval/pipeline/soak_check.py --minutes 10 --assign D-03=seq023 --reset-after
```

* `load_check.py` asks every GET endpoint of the site API many times at once and prints latency
  percentiles and status codes. A 5xx, a timeout or a refused connection fails it. On 2026.12.02 with
  4 streams running: about 120 requests per second, no failure; the slowest endpoint is `replay`
  (10 minutes of history: 0.1 s alone, about 1.2 s with 12 callers at once, one Python process).
* `soak_check.py` holds a WebSocket for the given minutes and checks the acceptance list of the
  roadmap: socket stays up, sample age p95 (at most 2 s), the end to end latency p95 the server
  reports (at most 1 s), every stream running, every service ONLINE, GPU memory flat. It does not
  replace the browser run (console errors, screens, a phone).

### Large answers are compressed

The replay of ten minutes at one sample a second is about 90 MB of JSON. Through the tunnel it took
26 s and the Replay screen reported that the frames could not be loaded. `GzipLargeJsonMiddleware`
(`apps/ops/middleware.py`) now gzips plain JSON answers above 64 KB for clients that accept it: the
same request is 5.5 MB and the screen loads. Streaming answers are not touched. Found in the Chrome
run of 2026.12.02.
