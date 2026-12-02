# 0035 Real drone footage: validation, test and optimization (phase 1: first run and failure list)
Date: 2026-12-02   Owner: Ahmar
Context: the owner supplied four real drone videos of crowds (workspace folder
`drone-footage-videos/`, not in git, never downloaded by us). The plan is the roadmap section "Plan
from 2026.12.02 night". This record grows phase by phase; this first part holds phase 1: ingest,
one GPU run of every model on every clip, and the failure list. The clips have no labels, so
nothing below is an accuracy score. Counts are what the models report; where a judgement is made
it comes from looking at frames with the model output drawn on them, and it says so.

Numbers come from `manage.py ingest_clip`, `manage.py run_models <clip> --modules
risk,infrastructure` (density A, flow D, points B released, tracks E, risk, infrastructure C) and
`eval/real_footage.py` (B epoch 5 counts, camera motion per flow sample, the summary). Saved files:
`data/outputs/real_footage/` (not in git); the layers are in the clip library (`data/samples/real0x`).

## 1. Split (fixed before any number was looked at)

Counts: development real01 and real02, held out real03 and real04. Flow: real04 (static drone) is a
held out evaluation, the motion gate is tuned on real01 and real02. Default chosen by Claude on
2026.12.02; the owner may change it before phase 2.

## 2. Ingest (CPU, H.264 at CRF 18, size and frame rate kept)

| clip | name in the library | pixels | fps | frames | ingest time | clip size |
|---|---|---|---|---|---|---|
| real01 | Real 01: slightly dense crowd, rising camera | 1920 x 1080 | 23.98 | 1859 | 25 s | 285 MB |
| real02 | Real 02: dense crowd, hilly ground, fast drone | 3840 x 2026 | 23.98 | 743 | 33 s | 189 MB |
| real03 | Real 03: dense event crowd | 3840 x 2160 | 29.97 | 269 | 11 s | 53 MB |
| real04 | Real 04: narrow street, static drone | 1080 x 1920 | 59.94 | 1303 | 11 s | 48 MB |

Frame counts equal the source files. No camera block: every clip runs with the assumed camera.

## 3. First run (GPU window 16:21 to 16:35, site backend stopped by PID, team lock held)

| clip | A people per sample, mean (min to max) | B released points per frame, mean | B epoch 5, mean | A over B released (median) | B jitter in 1 s, released |
|---|---|---|---|---|---|
| real01 | 1703 (622 to 2452) | 375.6 | 450.1 | 4.5 | 20.2 |
| real02 | 764 (387 to 1065) | 17.4 | 10.5 | 51 | 4.6 |
| real03 | 896 (579 to 1078) | 56.2 | 38.4 | 16 | 10.4 |
| real04 | 505 (448 to 583) | 2.0 | 0.9 | 251 | 1.2 |

On DroneCrowd A and B agree to within tens of percent; here they differ by a factor of 4 to 251.

| clip | A ms per sample | B ms per frame | flow ms per sample | C ms per sample | all modules, share of real time |
|---|---|---|---|---|---|
| real01 (1080p) | 56 | 90 | 111 | 53 | 0.42 x |
| real02 (4K) | 217 | 93 | 337 | 67 | 0.36 x |
| real03 (4K) | 236 | 94 | 364 | 133 | 0.28 x |
| real04 (portrait, 60 fps) | 57 | 91 | 108 | 73 | 0.17 x |

B runs on every frame and takes about 90 ms whatever the source size (it resizes to 1920 x 1088), so
offline B is the bottleneck: about 11 frames per second. The live site chain (A, flow, risk) does
not run B. GPU memory: B peak 453 MiB allocated (torch); the whole run never showed more than 785
MiB in `nvidia-smi` sampled once per second (A's short 4K peaks may fall between samples).

Camera motion per flow sample (fit of shift, zoom and rotation over the whole frame):

| clip | shift px per frame, median (max) | zoom % per s, median | share of samples with shift above 1 px per frame | inlier share, median | flow samples withheld |
|---|---|---|---|---|---|
| real01 | 0.65 (9.88) | 0.61 | 0.20 | 0.88 | 0 of 75 |
| real02 | 3.77 (6.29) | 7.64 | 0.90 | 0.81 | 0 of 30 |
| real03 | 3.39 (3.54) | 0.13 | 1.00 | 0.86 | 0 of 11 |
| real04 | 0.06 (1.68) | 0.04 | 0.08 | 0.78 | 0 of 52 |

Risk (rule scorer): no zone flagged on any clip; highest zone risk 0.25, 0.44, 0.25 and 0.05.

## 4. Failure list per clip (phase 1)

All clips:
1. **B fails on large people.** B was trained on DroneCrowd, where a person is a few pixels wide
   seen from above. In these clips people are several times larger (lower altitude, oblique view),
   and B finds almost nobody in the dense parts. A sees where the crowd is but undercounts where
   people are large (near the camera). Both point to the input scale: phase 4a (shrink the frame so
   people reach DroneCrowd size) is now the main experiment, and it needs the phase 3 labels to be
   judged.
2. **No gate for a moving drone.** The flow layer removes the fitted camera motion and withholds a
   sample only when less than 0.5 of the frame agrees with the fit. That never happened (inlier
   share 0.67 or more everywhere), so flow is shown on all moving footage. The live TRANSIT state is
   the simulated drone flying to its zone, not something read from the video. A gate on measured
   camera motion (shift and zoom) has to be built (phase 4h), tuned on real01 and real02.
3. **Sampling counts frames, not seconds.** Density and flow sample every 25 frames and the flow pair
   is 5 frames apart, whatever the frame rate: at 60 fps that is 2.4 samples per second with a pair
   83 ms apart, at 24 fps about 1 per second and 208 ms.
4. **Risk shows nothing.** With A undercounting and the assumed camera, no zone gets near the flag
   level, even on real04, which looks very dense. Without event labels this is a plausibility
   finding, not a score.

real01 (development; 1080p, the camera climbs):
* Low part (frame 100): A gives 0 in the top two rows of zones, which hold a packed crowd; B finds
  16 people in a frame of well over a thousand.
* After the climb (frame 1200, top down, people small as in DroneCrowd): B 511, A 2320, both
  plausible in layout. So this clip covers the altitude range by itself, useful for 4a.
* B puts many points on the red and green plastic chairs; it misses the densest core.
* A gives 0 on the car park (correct); C counts cars and tents as obstructions (426 in 15 samples).
* Camera: a fast move in the first second (9.9 px per frame), then slow drift with zoom between
  minus 1.7 and plus 0.9 % per s. Flow kept everywhere.

real02 (development; 4K, hilly, fast drone):
* Oblique view of a very large crowd. B finds 3 to 49 points per frame; A about 764, which looks
  far too low by eye (estimate, no label).
* Camera: zoom builds to 12 % per s, shift up to 6.3 px per frame. After motion removal the median
  cell speed is still 2.2 px per frame, about 17 times real04's: hills and trees move differently
  from the ground (parallax), so drone motion shows as crowd flow. This is the case the gate must
  catch.

real03 (held out for counts; 4K, event, 9 s):
* Not static: a steady pan of 3.4 px per frame on every sample. It counts as a moving clip for flow.
* B finds 25 to 107 points, nearly all on the sparse plaza at the right edge; none inside the
  packed runners. A undercounts near the camera (zones with about 40 visible runners get 11 or 12).

real04 (held out for counts and the flow evaluation clip; portrait, 60 fps, static):
* Static as stated: shift median 0.06 px per frame; one short move near frames 200 to 300 (up to
  1.7 px per frame). Median cell speed 0.13 px per frame.
* B finds 0 to 8 people in a street of thousands. B also stretches the portrait frame to
  1920 x 1088, a 3.1 times aspect distortion, on top of the scale problem.
* A about 505, clearly too low by eye; near rows of zones get 1 to 5 where 5 to 15 large people
  stand.
* Tracks: 3 identities in 22 s, so tracks and stop and go features are empty here.
* Site: the drone footprint is always laid out as 16:9 landscape (`geometry.footprint_size` is
  called without the clip's frame size), while zone area uses the real aspect. A portrait clip on
  the site map is therefore drawn with the wrong shape. To fix in phase 5.

Operations:
* Stopping the backend with SIGTERM did not write the stream stop files; the four workers would end
  on their own after the 30 s reader timeout. Procedure for a GPU window: stop the backend PID, wait
  35 s, check `nvidia-smi`, then take the lock.

## 5. What this changes in the plan

* Phase 3 (labels) comes before phase 2's comparisons matter: without counts on crops, the scale
  experiment cannot choose. A count per crop is enough for MAE; points give F1.
* Phase 4a moves to the front, with "shrink to people size" as the first variant for A and B.
* Phase 4h is building a gate, not tuning one.
* Model B epoch 5 is not a fix here: higher than released on real01 (1.2 times the points), lower on
  the other three.

## 6. Crops and pre fill for the labels (phase 3 start)

Owner decision (2026.12.02): the owner corrects points that Claude pre fills; the camera stays
assumed (altitude, field of view, source and licence are not known). Crops: 32 of 960 x 540, rule
in `eval/real_footage_labels.py` and `eval/labels/real_footage/crops.json` (fixed before any
label). Pre fill: Model B released on each crop at four scales (crop pixels 1, 1/2, 1/3, 1/4 on B's
input). Finding: B finds fewer people the more the crop is shrunk (real01: 4 to 113 points at
scale 1, nearly none at 1/2 and below), and on the 4K and portrait crops it finds 0 to 16 at any
scale while the dense crops hold roughly 150 to 300 people by eye. So shrinking the input does not
rescue B; its failure here is the view and the look of the scene (oblique, large, varied people),
not only the size. Experiment 4a keeps its scale variants but cannot be expected to fix B; a B
fine tune on real crops or relying on A for these scenes are the candidates to test.

## 7. Labels by Claude and the baseline count error on the development clips

Owner decision (2026.12.02 night): Claude counts the crops now; Ahmar adds or corrects head points
later (roadmap, "LATER STEP FOR AHMAR"), which will give F1, precision and recall.

Labels: `eval/labels/real_footage/counts_claude.json`, all 32 crops, people per cell of a 4 x 4
grid, each quarter of a crop viewed enlarged 2 times, counted by the head; heads hidden under
umbrellas, tents or trees are not guessed. Single annotator, rough. Repeatability: 3 crops counted
again from another view gave 1007 and 1000, 481 and 500, 414 and 448 (differences 0.7, 4.0 and
8.2 percent). Crops hold 0 to 1007 people; two are empty or nearly so (real03_f100 road, 0;
real02_f675 bushland, 6) and check false counts.

Baseline on the development crops (`eval/real_footage_counts.py --split dev`, released config,
no change made; the held out clips are not scored yet):

| clip | model | MAE | bias | mean relative error | people, labels against model |
|---|---|---|---|---|---|
| real01 | A | 270.1 | -197.9 | 0.334 | 6341 against 4758 |
| real01 | B released | 736.1 | -736.1 | 0.924 | 6341 against 452 |
| real01 | B epoch 5 | 699.4 | -699.4 | 0.876 | 6341 against 746 |
| real02 | A | 158.1 | -158.1 | 0.610 | 2483 against 1219 |
| real02 | B released | 309.9 | -309.9 | 0.999 | 2483 against 4 |
| real02 | B epoch 5 | 310.0 | -310.0 | 0.999 | 2483 against 3 |

Reading: A is the usable model here and undercounts by about a third (real01, top down) to more
than half (real02, oblique, people large). B misses nearly everyone at any scale; epoch 5 helps
only on real01. With labels this rough, a phase 4 change is kept only if the dev MAE falls by at
least 10 percent (more than the repeat differences above) and the DroneCrowd val guard holds.

## 8. Experiment 4a: Model A, input scale and a second model (frozen 2026.12.02)

Input scale alone does not help: the DroneCrowd model (`finetune_e4`) is best at its native scale
on the dev crops (MAE 212.4; scale 0.5 gives 376, 0.75 254, 1.25 238, 1.5 343, 2.0 546;
`eval/real_footage_scale.py`, `data/outputs/real_footage/scale_dev.json`).

The authors' public DM-Count weights (downloaded with the owner's approval into
`data/weights/dmcount_public/`, gitignored; QNRF md5 160a6bf5) behave the other way round: on the
dev crops QNRF at half size gives MAE 114.9, but on DroneCrowd it undercounts by 75 percent (val
MAE 135.9, decision 0007). Each model undercounts where the other is right, so the density layer
now keeps, per 9 x 16 zone, the larger of the two counts (`DensityLayerConfig.wide_weights`,
`wide_scale`; `combined_zones` in `sentinel_ml/density/layer.py`).

Scored with `eval/density_wide.py` (same code as the layer), tuned on dev and DroneCrowd val only:

| set | DroneCrowd model alone | max with QNRF x0.5 | max with QNRF x0.75 | max with QNRF x1.0 |
|---|---|---|---|---|
| DroneCrowd val, 300 frames, MAE (relative) | 15.4 (13.8%) | 15.4 (14.5%) | 15.7 (15.1%) | 16.5 (16.2%) |
| real01 dev crops, MAE | 270.1 | 92.3 | 329.1 | 568.4 |
| real02 dev crops, MAE | 158.1 | 60.2 | 42.5 | 41.3 |
| dev crops together, MAE (bias) | 214.1 (-178.0) | 76.3 (-24.6) | 185.8 (+154.2) | 304.9 (+293.8) |

Frozen: QNRF at x0.5 (config name `A_e4_plus_qnrf_max_x0.5`). Held out clips scored once with it
(`eval/real_footage_counts.py --split held_out`, logged in
`eval/labels/real_footage/held_out_scored.json`):

| clip | A MAE | A bias | A mean relative error | B released, mean relative error |
|---|---|---|---|---|
| real03 | 23.2 | -6.7 | 16.6% | 91.6% |
| real04 | 24.9 | +4.8 | 6.3% | 99.9% |
| both | 24.1 | -1.0 | 11.1% | 96.1% |

The labels are Claude's rough counts (repeat differences up to 8 percent), so differences below
about 10 percent are not meaningful. Cost: A now runs two networks per sample (one at half size);
real01, 75 samples, 5.2 s. Without the QNRF file the layer falls back to the DroneCrowd model and
logs a warning. B is unchanged and still misses nearly everyone on real footage; that is next.

## 9. Experiment 4h: drone motion gate for flow (frozen 2026.12.02)

Problem (section 4, item 2): the camera fit never failed, so flow was shown on moving footage,
where parallax from zoom and fast moves shows up as crowd flow.

Hover envelope (`eval/camera_envelope.py`, all 82 DroneCrowd train and val clips, 984 samples,
same flow settings as the product): camera shift at most 0.0036 frame widths per second, zoom at
most 0.65 % per s, rotation at most 0.36 degrees per s; flow left after camera removal (median
cell speed) p99 0.0019 widths per s.

Gate (`FlowLayerConfig.max_zoom_percent_per_s` 2.0 and `max_shift_widths_per_s` 0.04, in
`flow_layer.yaml`; off when unset or without an fps, so the export tool is unchanged): a sample
whose fitted zoom or shift is above either value is withheld like an unreliable one. The camera
fit itself stays available to the tracks. Set on real01 and real02, where the crowd is seated or
slow, so flow left above twice the DroneCrowd p99 there is taken as camera artifact (a proxy, no
labels):

| clip | samples | withheld | proxy precision | proxy recall |
|---|---|---|---|---|
| real01 (dev) | 75 | 5 (the fast start, the turn at 175 to 250) | 5 of 5 | 5 of 6 |
| real02 (dev) | 30 | 28 (all but two, zoom 2.5 to 12 % per s) | 26 of 28 | 26 of 26 |
| dev together | 105 | 33 | 0.94 | 0.97 (F1 0.95) |
| real03 (held out, once) | 11 | 0 | none withheld | 0 of 7 |
| real04 (held out, once) | 66 | 6 (frames 200 to 325, a jolt) | 6 of 6 | 6 of 20 |

On the held out clips the proxy is not valid: real03 is runners at a race start and real04 shoppers
walking close to the camera, so fast flow there is mostly real crowd motion while the camera is
nearly still (real03 zoom at most 0.33 % per s; real04 static). Held out proxy F1 0.36, precision
1.0. What carries over: the gate withheld nothing wrongly. Logged in `held_out_scored.json`.

Risk after sections 8 and 9: inputs on all four clips; no flag anywhere, maximum zone risk 0.06 on
real04, which is a packed market street. The cause is the assumed camera (60 m, 84 degrees):
these clips are filmed much lower, so each zone is given far too much ground and the people per
m2 come out low. Open: a ground scale for footage without camera facts (section 10, next).

## 10. Model B on real footage: density fill (frozen 2026.12.02)

B misses about 96 % of the people on all four clips, at any input scale (section 6). Its points
feed the tracks (E), stop and go and the points shown on the map. Density peaks of A place people
less precisely (DroneCrowd val point F1 at 10 px: 0.55, recall 0.46, against B's 0.86; one peak per
3 x 3 cell neighbourhood cannot split close neighbours), so they are used only where B clearly
fails (`sentinel_ml/localization/fill.py`, `fill` in `points_layer.yaml`): every 25 frames, per
9 x 16 zone, if A sees at least 3 people and B finds fewer than `ratio` times A's count, B's points
there are replaced by A's `round(count)` strongest peaks, from whichever of A's two models gave the
zone its count, until the next check. Filled points have score 0.5 (layer contract updated).

Ratio chosen on DroneCrowd val and the dev crops (`eval/points_fill.py`):

| ratio | DroneCrowd val F1 at 10 px (P, R) | real01 points MAE | real02 points MAE | dev MAE (bias) |
|---|---|---|---|---|
| B alone | 0.8638 (0.856, 0.871) | 736.1 | 309.9 | 523.0 (-523.0) |
| 0.3 | 0.8583 (0.845, 0.872) | 91.0 | 60.5 | 75.8 (-41.5) |
| 0.5 | 0.8529 (0.835, 0.872) | 92.6 | 60.5 | 76.6 (-29.7) |

Frozen: 0.3, the largest ratio that keeps the DroneCrowd F1 within 0.01 of B alone (guard). Cost:
while zones are filled, A's two networks also run on every frame.

Held out clips, scored once with the frozen fill (config `B_fill_ratio0.3`): people from the
points in the crop box, MAE 29.9, bias +0.9, mean relative error 9.8 % (real03 11.4 %, real04
8.5 %), against 96 % missed by B alone.

Time cost and the tracker: with about a thousand points per frame, tracking real01 took 611 s.
The tracker built a full distance table between every point and every live track (2322 x 6198 on
real01); pairs beyond the gate have similarity 0 anyway, so `_similarity` now finds only the
pairs within the gate with a KD tree and computes their distances with the same formula. The
output is identical (checked frame by frame on real01, real03, seq011 and seq070) and real01
goes from 297 to 90 ms per frame (seq011 2.6 to 2.2 ms). Full rebuild times with the fill, before
the tracker change: real01 points 318 s and tracks 611 s; real04 points 213 s and tracks 70 s.

## 11. Ground scale measured from objects of known size (frozen 2026.12.02)

Problem: the four clips state no altitude or field of view, so risk used the assumed nadir camera
(60 m, 84 degrees) and gave every zone far too much ground. On the close, slanted views people per
m2 came out ten to a hundred times too low (real04 at most 0.30 people/m2) and no zone was ever
flagged. Imported footage has the same gap.

Method (`ml/src/sentinel_ml/geometry/scale_estimate.py` and `known_objects.py`, config
`ml/configs/ground_scale.yaml`):

* The COCO YOLO26 small model (`data/weights/yolo26_coco/yolo26s-seg.pt`, Ultralytics v8.4.0
  asset, downloaded with Ahmar's approval) runs on one frame per second, at the frame's own size
  (at most 3840 px). On frames larger than 1920 px a second pass at 1920 px adds vehicles only.
* A person's box is about 0.5 m wide, a car's longer box side about 4.6 m. Each object gives
  pixels per metre at its image row. For a pinhole camera over flat ground that scale is linear in
  the row, `a + b y`, zero at the horizon row. The fit is a weighted line through band medians.
* Size comes from people, or from cars when fewer than 15 people are found (real01: 1 person,
  about 1500 cars). A car seen at an angle shows its width as the longer side, so cars are not
  trusted for size when people are there.
* The horizon row does not depend on the size assumed, so people and vehicles (cars, with trucks
  and buses when there are fewer than 10 cars) each propose one, and the strongest perspective is
  kept: a detector misses small, far objects, which only flattens a fit.
* Ground depth is foreshortened by the sine of the angle below the horizon, with the focal length
  from an assumed 84 degree field of view. The scale is not used below half the scale of the
  highest measured objects; those zones near the horizon are unscored.
* A 10 s stretch gets its own fit when its scale at the middle row differs by more than 15 %
  (real01's drone changes height).
* The fits go into clip.json `camera.scale_fits` (schema updated). They are measured by
  `run_models` when risk runs and by uploads before the models, only for clips without a stated
  altitude. Risk, flow speeds and stop and go then use the scale per zone and per pixel row; the
  risk layer says `geometry: measured`. Zones under 9 m2 take the density of their 3 x 3
  neighbourhood. The site map hands a clip's fits to each drone that replays it.

What did not work, and why the detection runs at full size: at 1920 px on the 4K clips YOLO finds
mostly the large people at the edges, and in real02 (hilly, people on raised roofs) those stand
nearer the camera than the ground. The scale at the bottom came out 173 px/m against about 110 by
eye, and the labelled crops implied up to 13.5 people/m2, which is not physical. A lower band
quantile (0.35, 0.25) did not fix it. At full size real02 gives 102 px/m there.

Fits and checks (`eval/scale_check.py`, `data/outputs/real_footage/scale_check.json`). The people
per m2 are the labelled crop counts of section 7 over each crop's ground area, so they check the
scale against something it was not fitted on: a whole 960 x 540 crop above about 7 people/m2 would
not be physical. Time is detection plus fitting on the RTX 4000 Ada.

| clip | sized from | fits | frame width, middle row | labelled crops, people/m2 (median, max) | time |
|---|---|---|---|---|---|
| real01 | 1507 cars | 3 (height changes) | 117 to 149 m | 0.24, 0.41 | 6.4 s |
| real02 | 780 people | 3 | 43 to 73 m | 1.48, 6.15 | 5.6 s |
| real03 | 314 people, horizon from 42 vehicles | 1 | 35 m | 1.88, 3.27 | 2.1 s |
| real04 | 149 people | 2 | 13 to 16 m | 4.26, 5.83 | 1.5 s |
| seq011 | none found | none, assumed camera kept | | | 0.5 s |

Vehicles of known width in real03 (frame 225, measured by hand, not used for size): a car seen
along the road 2.02 m (about 1.8 m), the ambulance from behind 2.19 m (about 2.0 m), both about
10 % over. Expected accuracy: about 10 to 20 % in length near the measured objects, so 20 to 40 %
in area and density; more where the ground is not flat (real02).

Risk, replayed from the stored layers (`eval/risk_replay.py`, so the four inputs are the same for
both cameras; `data/outputs/real_footage/risk_ground_scale.json`):

| clip | assumed 60 m camera: density part p95, zones ever flagged | measured: density part p95, zones ever flagged |
|---|---|---|
| real01 | 0.156, 0 | 0.094, 0 (a spread out crowd, 0.2 to 0.4 people/m2) |
| real02 | 0.196, 0 | 0.856, 8 (the packed street in the middle) |
| real03 | 0.187, 0 | 0.973, 0 (9 s of video: one tick has a full window) |
| real04 | 0.030, 0 | 1.0, 39 of 144 (the packed market street; crops 4.3 people/m2 on average) |

Also changed: risk may score a zone on its density features alone when D has no valid flow there
(`flow_optional` in `risk.yaml`). real02's drone moves too fast for the flow gate (section 9), so
before this no zone of real02 was ever scored. Without flow, risk misses only convergence, so
it can understate a risk but never invent one. There are no labelled risk events, so risk F1
cannot be measured on these clips; the checks above are of the scale and the densities.

Cost: 1.5 to 6.5 s once per clip before the models run; risk itself is unchanged (0.2 to 0.9 s
per clip). The replayed layers are now the clips' risk layers.

## 12. Live run of the four real videos (2026.12.02 evening)

Ten minute soak of the site backend on this PC through the tunnel, drones D-01 to D-04 replaying
real01 to real04 (`data/outputs/real_footage/soak_real_four.json`, `eval/pipeline/soak_check.py`).

| check | result |
|---|---|
| WebSocket | 1 connection, 0 drops, 0 silent stretches of 5 s: pass |
| cell batches | 601, gaps 0.91 to 1.13 s: pass |
| sample age | p50 604 ms, p95 1328 ms, max 1797 ms over 302836 readings (target 2000): pass |
| end to end latency p95 | server median 1398 ms, worst 1613 ms, newest frame max 869 ms (target 1000): FAIL |
| streams, services, health | all running and online, 0 health errors, 0 poll errors: pass |
| GPU memory | 12173 MiB at start and end (+0.0 %), peak 12538 MiB: pass |
| messages | 1803 zone.update, 2404 drone.update, 109 health.update, 2 alert.raised, 2 suggestion.created |

Alerts: two were raised in the window, both CRITICAL and still OPEN: A-1003 in zone c (cell
C-014-011, score 0.943, density 2.4 people/m2) and A-1004 in zone a (cell C-023-026, score 1.0,
density feature value 0.166, so its score came from other terms). A-1004 looks high for its
density and is the one to inspect. The soak script's own "alerts raised: 0" is a bug in its
`/alerts?from=` query (the field is `items`, the filter or its time format does not match), not a
product fault.

Latency: the p95 target of 1000 ms is missed with four real streams on one GPU (median 1398 ms).
The sample age target holds, so the map stays fresh; the delay is the pipeline depth of the
frame to cell path. Known gap, not changed here.

Upload through the tunnel (`eval/pipeline/upload_check.py`, real04, 38.8 MB): HTTP 200 in 38.4 s
(1.01 MB/s through ngrok), no error, ground scale measured with 2 fits in 8.6 s. The clip was
removed and D-04 was reset afterwards.

## 13. People figure on the drone page (2026.12.02 night)

The drone page showed estimated people as density times 25 m2 over the cells of the drone's site
footprint. The footprint is placed with the assumed 57 m camera while the densities use the
measured ground scale, so real04 read 22,266 people. The page now shows the density model's count
over the whole frame (`peopleInFrame` in the drones payload): real04 about 800, real02 760 to 1500,
real03 950 to 1250, real01 2300 to 2400. These are model counts, not labelled truth; the held out
count error of A is 11.1 % (section 8). The site map cells keep the assumed footprint placement.
