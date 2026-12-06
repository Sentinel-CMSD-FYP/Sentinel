# Tier 1 tick list (sprint [3-5]) and Tier 2 handover

Date: 2026.10.21, v2 2026.11.12 (rows 7, 8, 10, 11, 16, 17, 18 re-measured on the RTX 4000 Ada), v3 2026.12.01 (end of sprint: team results merged from `docs/tier1-status.md` and decisions 0014 to 0026, live site engine added as s4.3)   Owner: Ahmar   Status: DRAFT for team review
Context: the sprint asks to go through Phase 0 sheet s4.1 to 4.2 row by row, put the measured number
beside each target and mark pass, fail or gap. The Phase 0 sheet itself is not in the repo and is
unsigned, so the rows below are rebuilt from the sprint task targets (`guide/Sentinel Tier 1 Sprint.html`),
decision 0005 (count protocol), 0006 (geometry), 0007 (Models A and C) and Ahmed's `docs/project-log.md`.
Each row names its source. Check the rows against the real sheet when it is signed.

Hardware v2 (2026.11.12): the shared GPU PC, NVIDIA RTX 4000 Ada (20 GB), Intel i7-14700 (28
threads), torch 2.15 + CUDA. Raw results in `runs/p2/ada4000/` (gitignored), made with
`eval/pipeline/fps_bench.py` (A, C, A + C streams), `eval/benchmark_be.py` (B + E) and
`eval/pipeline/live_latency_local.py` (live, the step 29 method: DroneCrowd test 11, 23, 70 + train 71,
1200 frames at 25 fps, all models incl. risk, 1 / 3 / 4 streams at once). The RTX 4070 was never
available; the 4000 Ada replaces it as the target GPU. Old numbers stay in each row as "Old".

Hardware v1: no RTX 4070 was available. GPU numbers are a Kaggle Tesla T4, CPU numbers this PC (Ryzen 5
3600, no CUDA). Rows that need the 4070 read "gap: Kaggle T4 number, 4070 pending" and are filled on
the GPU machine (step 31b, `docs/run_tier1.md` section 7).

Verdicts: pass, fail or gap. "(provisional)" = the target figure is unsigned or provisional, so the
verdict is a reading of the draft, not a sign off (keeps decision 0005). Fails are listed, not hidden.
Latency is judged against the sprint target of 3 s only (team choice; the SRS asks for 2 s at p95).

## s4.1 Quantitative targets

DroneCrowd official test split (30 clips, 9000 frames, all clips incl. night) unless stated.

| # | Target | Source | Measured | Verdict |
|---|---|---|---|---|
| 1 | A density, sparse (< 100 people) count error ≤ 15% (MAE main number) | sprint [2-5], 0005 | 25.1%, MAE 17.3 (day only 10.2%). v3: retraining with scale and low light augmentation (0024) gave no checkpoint past the val guard, so `finetune_e4` stays and test was not scored again (0026) | fail, night drives it (night approved as out of scope, 0019); v4 (0040, 2026.12.04): `jhu_e5` (JHU-CROWD++ plus DroneCrowd) sparse 23.7% (MAE 16.4, day only 10.0%), tested once. Still above 15%, night drives it. REVERTED the same day: worse on the real footage crops (0040), finetune_e4 numbers stand |
| 2 | A density, moderate (100 to 200) ≤ 15% | sprint [2-5], 0005 | 28.0%, MAE 39.9 (day only 24.6%); unchanged after 0026 | fail; v4 (0040): `jhu_e5` moderate 24.1% (MAE 34.6, day only 20.5%), was 28.0%. Still above 15%. Reverted (0040), finetune_e4 numbers stand |
| 3 | A density, dense (> 200) ≤ 25% | sprint [2-5], 0005 | 8.0%, MAE 18.6 | pass (provisional); v4 (0040): `jhu_e5` dense 9.3% (MAE 22.0), was 8.0%, inside the 2 point guard; JHU-CROWD++ test dense 200 to 1000 16.3%, very dense 25.2%. Reverted (0040), finetune_e4 stays |
| 4 | System count per bucket with the chosen split (B points for sparse and moderate, A for dense; step 10) | sprint [2-7] | sparse 24.2% (B), moderate 26.3% (B), dense 8.0% (A) | sparse and moderate fail, dense pass (provisional) |
| 5 | B point localisation F1 at 10 px | sprint [0-3], [0-4] | 0.689 (P 0.718, R 0.662) | gap: no numeric target set (log 11 Oct) |
| 6 | E tracking count error ≤ 25% with the 45 frame filter (supervisor approved, reported 2026.11.30; signature not confirmed) | sprint [0-7], 0019 | v3: **16.8%** filtered (median 11.6%) with the per clip score threshold (0017; third look at test, not blind); IDF1 0.465, HOTA 0.361. Old (v2): 37.9% filtered, IDF1 0.388 | pass on DroneCrowd, with limits (not blind, offline filter, about 1 ID switch per person) |
| 7 | B + E ≥ 5 FPS per stream on the RTX 4070 | sprint [0-9] | **4000 Ada:** `benchmark_be.py` (B shared, one tracker per stream): 10.8 FPS at 1 stream, 4.0 at 3, 3.1 at 4 (all streams together ~12 FPS, B 85 ms per frame alone). Live run: points ran on 10.3 FPS of frames at 1 stream, 3.7 to 3.9 at 3, 2.7 to 2.8 at 4 (the rest dropped by design). Old: T4 4.9 to 5.3, CPU 0.9 | pass at 1 stream; fail at 3 and 4 (B's GPU throughput, ~12 FPS in total, is shared). v3: opt in fp16 for B (0014, val F1 0.8635 to 0.8629) gives 12.98 / 5.65 / 4.35 FPS lowest stream at 1 / 3 / 4: 3 streams pass (p95 4.90 just under), 4 streams still fail |
| 8 | A density keeps its 1 sample per second per stream (no numeric FPS target) | sprint [2-11] | **4000 Ada:** fp16 55 ms per frame (18.2 FPS) alone, 164 ms under 4 streams; live: 48 of 48 samples at 1, 3 and 4 streams, none dropped. Old: T4 140 / 295 ms | pass |
| 9 | C infrastructure mAP (no numeric target) | sprint [2-9] | mask mAP50 0.318, `mAP50-95` 0.185 (30 val images); obstruction 0.778, wall 0.492, barrier 0.002, gate_exit 0 | gap: no numeric target; barrier and gate_exit not learned. v3 per class F1 (val, 0025): obstruction 0.758, wall 0.474, barrier 0, gate_exit 0, all 0.663 (P 0.766, R 0.584) |
| 10 | C speed: runs every few seconds per stream | sprint [2-11] | **4000 Ada:** fp16 14.5 ms per frame (69 FPS) alone, 44 ms under 4 streams; live: 10 of 10 runs per stream at 1 to 4 streams. Old: T4 41 ms | pass |
| 11 | D flow fits the ≥ 5 FPS / 3 s budget when sharing the GPU | sprint [1-8] | **4000 Ada box** (flow is Farneback on the CPU, i7-14700, 28 threads): live capture to ready median 0.33 s at 1 stream, 0.34 at 3, 0.40 at 4 (p90 0.34 / 0.38 / 0.46); 96 of 96 runs per stream. Old: T4 box 1.3 / 4.2 / 5.5 s | pass |
| 12 | D flow accuracy against the DroneCrowd trajectory proxy | sprint [1-7], [1-12] | report B.1 row 8: flow recovers up to 0.88 of annotated head speed. m3 (val, 30 clips): end point error 1.66 px against 3.69 px for no motion (skill 0.551) at downscale 0.5, window 9 | gap: no numeric target |
| 13 | Geometry px to m on an object of known size | sprint [1-6], 0006 | unit test: 4.5 m car back within 2 to 3%; seq011 parked cars imply 86 m (assumed 60 m), so DroneCrowd altitude is unknown | pass (unit test); real footage gap (row 15) |
| 14 | Walking speed comes out near 1.2 m/s | sprint [1-10] | seq011 tracks, moving median 1.03 m/s (p90 1.30) at the car implied altitude; flow cell means 0.05 m/s (cells mix people and still ground) | pass for tracks (altitude assumed); flow cells far below |
| 15 | Own 40 to 80 m footage through the whole pipeline, geometry checked | sprint [1-9], [3-n2] | software ready (upload with camera fields, `geometry_check.py`); no footage exists | not required (Ahmar, 2026.12.03): the four real drone videos in `drone-footage-videos/` are the Tier 1 footage |
| 16 | End to end latency ≤ 3 s, 1 stream | sprint [3-4] | **4000 Ada**, live, median / p90 capture to ready: density 0.09 / 0.11, points and tracks 1.08 / 1.10, infrastructure 0.14 / 0.82, flow 0.33 / 0.34, risk 0.21 / 0.21 s; reader at real time (25 fps, at most 0.08 s late). In the browser (`browser_latency.js`): received ≤ 1.21 / 1.32 s, drawn ≤ 1.19 / 1.38 s (points/tracks, the slowest). Old: T4 box points 1.4 s, reader 19.5 fps | pass |
| 17 | End to end latency ≤ 3 s with 3 and 4 concurrent streams | sprint [3-4] | **4000 Ada**, live, median / p90: 3 streams worst layer points/tracks 1.23 / 1.40 s, 4 streams 1.34 / 1.52 s; density ≤ 0.30 / 0.41, flow ≤ 0.40 / 0.46, infrastructure ≤ 0.58 / 0.77, risk ≤ 0.31 / 0.43 s. Every reader keeps 25 fps (at most 0.21 s late). In the browser at 3 streams: received ≤ 1.39 / 1.52 s, drawn ≤ 1.54 / 1.73 s (drawn is pessimistic: the page redrew at ~1 picture/s). Old: T4 box flow 4.2 / 5.5 s, reader 7.2 / 5.1 fps | pass (points run on fewer frames, see #7) |
| 18 | 3 to 4 concurrent streams on one GPU | sprint [0-11], [2-11] | **4000 Ada:** A + C only, 4 streams: slowest stream 85 video FPS, 7.8 GB peak, 81% GPU. All models live (incl. risk), 4 streams: all read 1200 of 1200 frames at real time, every layer under 3 s, 8.9 GB peak (2.2 GB at 1, 6.7 GB at 3). Old: T4 A + C 30.3 FPS; all five live no stream at 25 fps | pass (B covers fewer frames per stream at 3 to 4, see #7) |

## s4.2 Qualitative checks

| # | Check | Source | Result | Verdict |
|---|---|---|---|---|
| 19 | Track IDs do not flicker or swap on the best and worst clips | sprint [0-8] ("qualitative by design") | v3 (0011, 0013): stable by eye on clips 16, 22, 23, 24, 101 where B finds the people; 17, 18, 108 fail because B misses people; TrackEval counts about 2 tracks per person in dense clips | pass by eye only, not supported by TrackEval in dense clips (Ahmed gives the final label) |
| 20 | Combined overlay: points, tracks, flow arrows, density, infrastructure, with toggles | sprint [3-3] | all five layers on the 4 demo clips, single and split views, faint density, coarse arrows, polygon hover (step 25) | pass |
| 21 | One stream shown live in the frontend | sprint [3-n3] | live mode with MJPEG picture, samples drawn as they arrive, grid of 1 to 4 streams (steps 28, 29) | pass |
| 22 | Night clips | project log 18 Oct (out of scope) | A 85.0% (bias -85%), B 45.4%, seq070 density ~5 vs GT 42 | reported, no target (out of scope) |
| 23 | Dusk clips | project log 18 Oct (no target) | A val dusk 19.3% (bias -19.3%) | reported, no target |

Summary (v3, 2026.12.01):
* Pass: #3, #6, #8, #10, #11, #16, #17, #18, #20, #21, #24 to #27; in part #4 (dense), #7 (1 stream,
  and 3 streams with fp16), #13 (unit test), #14 (tracks), #19 (by eye).
* Fail: #1, #2 (A sparse and moderate; retraining did not help, 0026); in part #4 (sparse,
  moderate); #7 at 4 streams even with fp16 (4.35 FPS).
* Gap, no target or no data: #5, #9, #12, #15, #28.
* Changed since v2: #6 fail to pass (0017), #7 at 3 streams with fp16, #19 judged, #9 and #12 got
  numbers, s4.3 added.

Sources for every number: 0007 (A, C, A + C streams), `docs/pipeline.md` "Live latency" (rows 16 and 17),
`docs/project-log.md` summary table (B, E), `docs/pipeline_models.md` (D timing),
`data/outputs/geometry_check/seq011_60m/` (rows 13, 14), `data/samples/seq0*/clip.json` `produced_by`
(row 7).

## s4.3 Site system (added v3): the live engine behind the Sentinel frontend

Measured on the RTX 4000 Ada with 4 looping DroneCrowd streams (density, flow and risk on the GPU),
`apps/backend/apps/ops`, 2026.12.01 (`../progress.md` 8.2 in the workspace).

| # | Check | Source | Measured | Verdict |
|---|---|---|---|---|
| 24 | Site map updates once a second from 4 drones | SRS FR1, 3.1 | soak 12 min: 721 ticks, largest gap 1.03 s, no tick over 3 s, no backend errors | pass |
| 25 | Tick latency of the fused grid ≤ 3 s (SRS asks 2 s at p95) | sprint [3-4], SRS | median about 0.26 s, p95 0.35 s (0.74 s in the window with a worker restart); browser about 1.2 s | pass |
| 26 | Honest states: stale after 2 s, gap after 10 s, observed only after 30 s dwell | SRS | server killed under an open map: banner, stale, gap, automatic reconnect, scores back after the dwell | pass |
| 27 | A failed stream worker comes back | reliability | silent worker replaced after 10 s, measured 12 s (was 62 s) | pass |
| 28 | Risk flags scored against labels | rule 5 | rule score only, no labelled crowd risk data, so no F1. Real footage without camera facts: ground scale now measured from people and vehicles (0035 section 11; labelled crops imply 0.2 to 6.2 people/m2, vehicle widths within about 10 %); real02 flags 8 zones, real04 39, real01 and real03 none, where the assumed camera flagged nothing. 2026.12.04: G and F tested on CroHD (dense video, counted heads, 0041 and 0042): the rule ranks future critical zones best (average precision 0.234 at 5 per m2), G and F lower; event metrics not valid (too few events). Trained on simulation (0043, 0044): better ranking than the rule on the real Juelich build up (G 0.325, F 0.372, rule 0.147), alerts do not transfer, not adopted. Rule density smoothed over 2 s (0045): CroHD HT21-04 test event F1 0.552 to 0.599 at 5 per m2, adopted | gap |

GPU memory 5.5 GB with 4 streams. Server memory still grows slowly while the one hour history
fills (117 to 150 MB over 12 min); a longer soak is not done.

## What Tier 2 consumes

Note v3: two Tier 2 implementations exist (this branch, decision 0008, used by the live site engine,
and `feat/ml-tier2-risk`, decisions 0022 and 0023). The team picks one before the merge.

Every output is a layer in a clip folder (`<CLIPS_ROOT>/<clip_id>/layers/<name>.json`, contract
`docs/layers/`, `schema_version` 1, string frame keys, `frame_size` [1920, 1080] for DroneCrowd), served
by `GET /api/v1/clips/<id>/layers/<name>`; live streams send the same sample shape through
`GET /api/v1/streams/<id>/samples?after=`. A sample older than `max_age_frames` is a gap, never a value.

| Layer | Type | Content | Rate (25 fps) | `max_age_frames` | Model |
|---|---|---|---|---|---|
| `density` | grid 9x16 (120 px zones) | field `density`, `people_per_cell`; zones sum to the frame count | every 25 frames (1 Hz) | 25 | A, `finetune_e4` fp16 |
| `flow` | grid 6x10 | fields `u`, `v`, `speed`; `px_per_frame`, or `m_per_s` when `clip.json` has a `camera` block | every 25 frames, pair gap 5 | 25 | D, Farneback, camera motion removed |
| `infrastructure` | polygons | per object `cls` (gate_exit, barrier, wall, obstruction), `score`, `box`, `polygon` | every 125 frames (5 s) | 125 | C, `model_c_best.pt` fp16 + NMS |
| `points` | points | rows `[x, y, score]`, score ≥ 0.2 | every frame | 1 | B, `dot_pd_dronecrowd_51.00` |
| `tracks` | tracks | rows `[track_id, x, y, score]`, score ≥ 0.35; `camera_motion_compensated` false | every frame B runs on | 1 | E, `tracker_e2_candidate.yaml` |

Metadata Tier 2 can rely on: `clip.json` `fps`, `frame_size`, optional `camera` (`altitude_m`, `hfov_deg`,
`altitude_source` assumed, stated or telemetry), `produced_by` per layer (model, weights md5, every,
device, seconds). Density for dense zones comes from A and counts for sparse and moderate zones from B
(step 10 decision); the > 200 rule is per frame today, not per zone.

## Gaps carried into Tier 2

* Accuracy: night undercount (A 85%, B 45%); low altitude overcount by A (clips 17, 18, ~70%); moderate
  bucket above 15% for A and B; E IDF1 0.465 (count error 16.8% only with the per clip threshold), limited by B's misses; C barrier and
  gate_exit not learned (58 and 10 labels), 120 of 150 C images never reviewed by a person.
* Speed (v3): GPU numbers are now on the RTX 4000 Ada, which replaced the 4070 as the target. The CPU
  side is not a limit on this PC (25 fps readers at 4 streams). B + E at 4 streams stays below 5 FPS
  even with fp16.
* Live: the tracker assumes B runs every frame, so when live frames are skipped it associates over longer
  gaps than tuned; points and tracks of a saved stream flicker on replay (`max_age_frames` 1 with skipped
  frames).
* Data: no own 40 to 80 m footage, so geometry and m/s rest on assumed altitudes; the per zone dense
  threshold; the Phase 0 sheet is unsigned, so every verdict above stays provisional.
* Team: D proxy error table (Mahid), E-4 judgement and B+E on the 4070 (Ahmed), Mahid to accept the
  `polygons` type and the frontend changes flagged in `progress.md`.

## Added 2026.12.01: Model C per class (val, 30 images, confidence 0.25, mask IoU 0.5)

F1 (precision, recall): obstruction 0.758 (0.844, 0.689), wall 0.474 (0.574, 0.404), barrier 0
and gate_exit 0 (nothing predicted), all 0.663 (0.766, 0.584). Optimistic: val chose the epoch and
23 of its images were never reviewed. Details: `docs/decisions/0025-model-c-class-f1.md`.


## Added 2026.12.01: Model A retraining (decision 0026)

Scale and low light augmentation, 18 checkpoints, val only. None passed the guard of decision 0024,
so `finetune_e4` stays and test was not scored. Closest: low light epoch 6 (S 16.9 against 30.9),
rejected for plain dense error 11.1% against 7.7%. Details: `docs/decisions/0026-density-retrain-result.md`.

## Added 2026.12.02: proxy evaluation, Model B epoch 5, A against B (decision 0034)

* Model B epoch 5 (val, 3000 frames, F1 at 10 px, precision, recall): normal 0.8715 (0.878, 0.865)
  against released 0.8636 (0.877, 0.850); shrunk to 60 % 0.7652 (0.812, 0.724) against 0.6983
  (0.782, 0.631). Rule of 0010 met. Default config still the released weights (file not in git).
* Tier 2 proxy on DroneCrowd (a proxy, called one): level 0.15 people per m2, B only counts with
  epoch 5. Val F1 0.866, test (scored once) precision 0.856, recall 0.754, **F1 0.801**, 95 % CI
  0.737 to 0.850. No zone reaches the real critical 5 per m2.
* A against B: where they disagree the annotation sides with B, so the 0022 check is not built.


## Added 2026.12.02: real drone footage, phase 1 (decision 0035)

* Four owner supplied clips (real01 to real04, no labels, assumed camera) ingested and run through
  A, B (released and epoch 5), flow, tracks, risk and C. No accuracy score is possible yet: no
  labels. Counts disagree sharply: A over B median 4.5, 51, 16 and 251. By eye B misses the dense
  crowds where people are larger than in DroneCrowd and A undercounts near the camera.
* Flow withheld on 0 of 168 samples, including the moving clips (real02 zoom median 7.6 % per s):
  there is no gate on measured camera motion yet. real03 pans steadily, so it is not static.
* Offline speed: B about 90 ms per frame at any source size; A 56 ms (1080p) to 236 ms (4K) per
  sample; flow 108 to 364 ms per sample. Risk flagged no zone on any clip.

Real footage, Model A (decision 0035 section 8, 2026.12.02): per zone max of `finetune_e4` and the
public QNRF weights at half size. Dev crops MAE 214.1 to 76.3; DroneCrowd val MAE 15.4 unchanged;
held out real03 and real04, scored once: MAE 24.1, mean relative error 11.1%. B on real footage:
still misses 96% (open).

Live soak of the four real videos (2026.12.02, decision 0035 section 12): 10 min, WebSocket 0 drops,
sample age p95 1328 ms (pass), end to end latency p95 median 1398 ms (target 1000, FAIL), GPU memory
flat at 12173 MiB, 2 alerts raised (zone c A-1003, zone a A-1004). Upload of real04 through the
tunnel: 38.8 MB in 38.4 s, scale measured (2 fits, 8.6 s).


## Added 2026.12.06: real footage hand labelled points (decision 0046)

* 13 development crops (real01 x 5, real02 x 8, 5,803 heads) labelled by hand by Mahid and Ahmar and scored on a Kaggle T4 (the 4000 Ada is gone; accuracy only, no latency rows changed).
* Model A (product layer, `finetune_e4` plus QNRF maximum): count error 3.7% in total (real01 8.4% over, real02 4.7% under), MAE 46.6 per crop, mean relative error per crop 13.0% (median 6.4%) without the near empty crop. Worst crops: real01_f575 32% over, real02_f125 62% under. Development clips only; real03 and real04 have no point labels.
* Model B (released): point F1 0.053 at 10 px (precision 0.897, recall 0.027), 175 of 5,803 heads found, count error 97%. Row 5 (B point F1) now has a real footage figure; it stays a gap against DroneCrowd because no numeric target was set.
* No fine tune of A or B on these labels (decision 0046). Row 28 is unchanged: no labelled risk events exist.
