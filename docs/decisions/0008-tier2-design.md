# 0008 Tier 2 design: zone grid, window, dwell rule, features and the risk layer

Date: 2026.11.09   Owner: Ahmar   Status: SUPERSEDED on 2026.12.02 by decisions 0022 and 0023
(Ahmed) as merged in 0033. What survives: the zone grid (section 1), the dwell rule (the window of
valid ticks), "unscored is never low", and the risk layer as a plain grid layer. What was replaced:
the `@feature` registry, our window buffer and rule (critical density 4, flag at 0.7).
Context: sprint plan task p1. Fixes the pieces other people's code depends on. Nothing below is a
measured fact; values marked "start" are chosen on the simulation validation set, not by hand.
Code: `ml/src/sentinel_ml/features/` (window, interface, density features) and
`ml/src/sentinel_ml/risk/` (module, rule score); config `ml/configs/risk.yaml`.

## 1. Zone grid

Tier 2 works on **density's 9 x 16 grid** (120 px zones at 1920 x 1080). Flow (6 x 10) is resampled
onto it by nearest cell centre; a flow cell that is invalid makes the zones it covers invalid for
flow. Track rows are assigned to the zone holding their (x, y). `Window.zone_of(x, y)` does it.

## 2. Tick, window, dwell rule

* **Tick**: one per second (`every` = 25 frames at 25 fps), the rate of density and flow.
* **Window**: the last `W` ticks. `W` = 10 is the start value; it is chosen on validation (grid of
  5, 10, 15, 20) and written back here.
* **Dwell rule**: a zone is scored only when **every layer its features read** was valid in that
  zone for `W` ticks in a row. A gap in any tick (sample missing, cell invalid, model skipped a
  frame live) restarts that zone's count. The window never shows an old score as a new one.
* A zone that is not scored has `valid` 0 and `risk` 0 in the layer; the viewer draws it grey
  ("not enough history"). `history` (0 to W) says how far along it is.
* Flow stores a sample under the first frame of its pair, so it exists `gap` (5) frames later. The
  risk module therefore scores tick `t` when frame `t + lag` is processed (`lag` = 5) and stores the
  result under `t`, aligned with density. Replay and live use the same code path
  (`WindowBuffer.push`), so they give the same numbers on the same samples.

## 3. Feature interface

`@feature(name, needs=(layers), owner=...)` registers `fn(window) -> (rows, cols)` float array,
NaN where not computable. `Window` has `density`, `u`, `v`, `speed` (each `(W, rows, cols)`, NaN
where invalid), `tracks` (per tick, the `(frame_id, rows [id, x, y, score])` seen that second),
`dt`, `frame_size`, `flow_units`, `zone_area_m2` and `zone_of`. A feature must be a pure function
of the window (no clock, disk or global state). A wrong output shape raises.

| Feature | Owner | Reads | Status |
|---|---|---|---|
| `density_mean`, `density_trend`, `density_gradient` | Ahmar | density | in main |
| `convergence`, `counter_flow`, `speed_variance` | Mahid | flow | to write against the stub |
| `stop_start` | Ahmed | tracks | to write against the stub |

The risk module computes the features listed in `risk.yaml`; one that is not registered is logged
and skipped, so the pipeline works while the others are still being written.

## 4. Risk layer format

A plain `grid` layer named `risk` (schema unchanged; unknown top-level keys are ignored by readers).

| Field (per frame entry) | Meaning |
|---|---|
| `valid` | 1 where the zone is scored (dwell met) |
| `risk` | 0 to 1; meaningful only where `valid` is 1 |
| `flag` | 1 where `risk >= flag_at` |
| `history` | ticks of valid history, 0 to W |
| `top1` .. `topK` | index into `feature_names` of the features that pushed the zone up most, -1 for none; set only for flagged zones |

Layer level extras: `feature_names`, `window`, `flag_at`, `scorer` (`rule`, later `G` or `F+G`).
`max_age_frames` = 25: a risk sample is a gap after one second, never a value. Samples are stored
under the tick frame id (multiples of 25).

## 5. Rule score (the baseline wired first)

`risk = clip((mean + trend * horizon + 0.25 * gradient) / critical_per_zone, 0, 1)`, where
`critical_per_zone = critical_per_m2 * zone_area_m2`. The terms are the explanation for a flag, so
top features are exact for this scorer. Zone area comes from camera altitude and FOV when
`clip.json` has them, otherwise an assumed area (DroneCrowd has no altitude, so a number built on
it is labelled assumed). `critical_per_m2` = 4.0 is a **placeholder**: decision m2 (Mahid + Ahmed)
replaces it with a cited value and units before any training.

## 6. Open items (owner)

* Critical density value and horizon H (Mahid + Ahmed, spec m2).
* W by validation (Ahmed, baselines a10).
* Trained G and F plug in as `scorer` objects `(features, window) -> (risk, contributions)`
  (Ahmar, p8a). Contributions must be per feature so `top1..K` stay valid.
