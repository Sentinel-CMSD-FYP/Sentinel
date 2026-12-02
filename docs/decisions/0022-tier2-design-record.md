# 0022 Tier 2 design record: zones, timing, features and the risk layer
Date: 2026-12-01   Owner: Ahmed
**Status: DRAFT. Not agreed by Mahid or Ahmar. Nothing here is implemented or measured.**
Context: Tier 2 turns the Tier 1 layers into a per-zone crowd-risk score with reasons (sprint plan `docs/Sentinel_Sprint_Plan.html`, tasks p1, p5, p6, p7). The shared formats must be fixed before anyone writes code. Full scope is intended (no cuts decided). Decision support only.

## 1. Zone grid
- Risk is computed on **9 rows x 16 columns** over the original frame (Model A's grid; 120 x 120 px at 1920x1080, `frame / 16` by `frame / 9` at other sizes).
- A zone is (row, col), row 0 at the top. Coordinates stay x = column, y = row in original pixels.
- Flow arrives on 6 x 10 cells. It is resampled onto 9 x 16 by **area overlap**: each zone takes the overlap-weighted mean of the valid flow cells under it. A zone is invalid for flow if valid cells cover less than 50 % of its area.
- Points and tracks are assigned to the zone containing their (x, y).

## 2. Timing and causality
- A **tick** happens at frames `tick_offset + n * every` (offset 5, every 25, as A and D sample now; 1 Hz only at 25 fps). All durations are stored in seconds as `frame / fps`, never assumed.
- **Why the offset** (added 2026-12-01, found while building the skeleton): D stores a sample under frame `k` but computes it at `k + gap` (5), and it expires after 25 frames. A tick on frame `k + 25` would find the new sample not ready and the old one expired, so flow would never be usable. At `k + 5` D's sample of that period exists and A's is 5 frames old.
- **Causality rule:** the sample at frame `t` may use only data that exists at frame `t`. A D sample stored under frame `k` was computed with frame `k + gap` (gap 5), so it may be used only when `k + gap <= t`. A uses frame `t` or earlier; points and tracks use frames `<= t`.
- A sample older than its layer's `max_age_frames` is missing, never repeated or interpolated.
- Replay and live use the same code path.

## 3. Units
- Features use metres and seconds, so that simulation and video mean the same thing: density in people per m2, speed in m/s.
- Pixels are converted with `sentinel_ml.geometry` (straight-down camera) from `altitude_m` and `hfov_deg` in `clip.json`.
- **DroneCrowd has neither.** Those clips use an assumed altitude and field of view, written into the output as `assumed`. Their metric values are not measurements.
- Assumed values (2026-12-01): **altitude 60 m** (approved by Ahmed; Model E assumes the same) and **horizontal field of view 84 degrees**, the value the team already uses (decision 0006). Ahmed asked for the value with the best current result; no result depends measurably on it, because there is no metric ground truth, so consistency decided it. For comparison, an 84 degree *diagonal* lens (DJI Phantom 4 Pro spec sheets) would give 76.2 degrees horizontal on 16:9, which makes every distance and speed about 13 % smaller. DroneCrowd used several DJI drones, so any single value is an approximation.
- The conversion holds only for near straight-down views. Slanted footage is outside the supported conditions.

## 4. People per zone
- Follows the Tier 1 step-10 rule: if A's frame total is above 200, the zone count comes from A; otherwise from B's points in the zone. The source is recorded per zone (`count_source`: 0 = B, 1 = A).
- Known weakness: if A undercounts a dense frame below 200, the rule picks B. See the validity rules.

## 5. Features per zone and tick
All are computed over a window of the last `W` ticks. Exact formulas are fixed in the feature code with unit tests on synthetic input with known answers.
| name | meaning | unit | input |
|---|---|---|---|
| `density` | people per ground area, latest tick | people/m2 | A or B |
| `density_trend` | slope of density over the window | people/m2/s | A or B |
| `density_gradient` | difference to the neighbouring zones | people/m2 per m | A or B |
| `speed_mean` | mean flow speed | m/s | D |
| `speed_var` | variance of speed in the zone: inside D's cells plus between them | (m/s)^2 | D |
| `convergence` | negative divergence of the flow field (inward movement is positive) | 1/s | D |
| `counter_flow` | disagreement of flow directions in the neighbourhood, 0 = one direction, 1 = opposing | 0 to 1 | D |
| `stop_go` | share of tracks that alternate between stopped and moving within the window (details: decision 0029) | 0 to 1 | E, camera shift from D |
- D's layer gained `speed_var` (variance inside each cell) on 2026-12-01, so `speed_var` includes it. A zone smaller than a D cell takes that cell as uniform. Mahid to be told.
- `convergence` and `counter_flow` are computed on D's own 6 x 10 grid (neighbouring cells, 3 x 3 for `counter_flow`) and then resampled onto the zones.
- The feature order is fixed in one list in code; trained models are loaded only if their stored order matches.

## 6. Validity: unreliable input is never scored as safe
- A zone is **scored** at tick `t` only if its required inputs are valid in all `W` ticks. Otherwise `valid = 0` ("not enough history or data"), which must not be read as low risk.
- Required inputs: density and flow. A missing D sample (for example a failed camera-motion fit) breaks the window.
- `stop_go` is **optional**: it has its own flag `stop_go_valid`, 1 only when the zone has at least `N_min` tracks and tracked points are at least a share `r_min` of B's points. Dense scenes may have none.
- **Detector disagreement:** if A reports many people in a zone and B reports almost none, B and E are marked unreliable for that zone (`b_reliable = 0`) and the count is not taken from B.
- This cannot catch A and B failing together. The system makes no claim outside daytime, near straight-down drone views of the tested kind.

## 7. Risk score and alert
- `risk` is a number from 0 to 1 per scored zone. First version: a rule on `density` and `convergence`. Later: Model G (XGBoost), optionally fed by Model F (LSTM). The layer format does not change.
- **Alert persistence:** `flag = 1` only after `risk >= threshold` for `K` consecutive scored ticks. This is separate from the window rule in section 6. An invalid tick resets the count.
- Every flagged zone carries its reasons (requirement FR5).

## 8. Risk layer format
A normal `grid` layer (`docs/layers/schemas/layer_grid.schema.json`), so no schema change.
- `layer` `"risk"`, `grid` 9 x 16, `units` `"risk_0_1"`, `max_age_frames` = `every`.
- `fields`: `risk`, `flag`, `count_source`, `b_reliable`, `stop_go_valid`, then one `why_<feature>` per feature (its contribution to the score; larger means more responsible).
- `valid` = 0 where the zone is not scored; the other numbers there are ignored (contract rule).
- Extra top-level keys: `scorer` (`rule`, `g`, `fg`), `window_ticks`, `threshold`, `persist_ticks`, `geometry` (`stated`, `telemetry` or `assumed`).
- The viewer currently leaves invalid cells blank. Showing them grey as "not enough history" needs a frontend change (Mahid's part of the plan).

## 9. Code layout
- `ml/src/sentinel_ml/features/`: resampling, feature functions, window buffer.
- `ml/src/sentinel_ml/risk/`: scorers, persistence, `RiskModule` (name `risk`, `needs` density, flow, points, tracks), registered in the pipeline.
- `ml/configs/risk.yaml` holds every number below. Tier 1 model code is not changed.

## 10. Numbers not decided yet (proposals, to be chosen on validation unless noted)
| setting | starting value | how it gets fixed |
|---|---|---|
| `W` window | 10 ticks | compared on validation (5, 10, 20) |
| `K` persistence | 3 ticks | on validation |
| risk threshold | none | on validation |
| `N_min`, `r_min` (stop_go) | 3 tracks, 0.5 | on validation |
| stopped / moving speeds | none | from a cited source or validation |
| critical density (for the rule score and the label) | none; sources: congestion risk above 4 to 5 /m2 and, quoting Fruin, a fluid mass at about 7 /m2 (Helbing and Mukerji 2012, arXiv 1206.5856) | team choice |
| A against B disagreement | none | on DroneCrowd validation |
| assumed altitude, HFOV for DroneCrowd | 60 m, 84 deg (section 3) | team to agree; labelled `assumed` |
| critical density, horizon `H`, label | not here | simulation scenario spec (next record), with citation |
| splits, metrics, false-alarm definition | not here | evaluation protocol, written before any training |

## For the team to agree
- **Ahmar:** zone grid, `every`, count-source rule, `RiskModule` in the pipeline.
- **Mahid:** flow resampling, per-cell variance (change D or use neighbours), risk layer fields, grey "not enough history" in the viewer.
- **All:** units and the assumed camera values; that invalid never means safe.

Alternatives and why not: D's 6 x 10 grid (too coarse for zones, and A's counts cannot be split without inventing detail); pixel units (simulation and video would not compare); filling gaps by interpolation (breaks the contract and hides failures).
Open issues: no labelled real crowd-crush data exists in the repo, so the risk model is trained on simulation; D's accuracy table is still missing; geometry rests on assumed camera values.
