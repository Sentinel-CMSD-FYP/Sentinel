# 0036. No dummy data: an empty Live map until footage runs

Status: accepted (Ahmar, 2026.12.02 night). Rule: the product shows what the backend measured from
real footage, or an honest empty state that says what to do next.

## What changed

1. The seed holds a neutral site and nothing about a place. `apps/ops/seed.py` creates the site
   "Sentinel site" (a 60 by 40 grid of 5 m cells, origin 0, 0 as a local frame), the four drones
   (labels Drone 1 to Drone 4, no source clip, no zone) and the test accounts. No zones, no exits,
   no thresholds, no alerts. A database that still has the older seed (site "Mina, Jamarat
   Bridge") has its site replaced at the next start; accounts are kept.
2. A zone is derived from footage. `Engine.set_source` gives a drone a clip, then
   `_derive_zone` places the ground the clip covers (the drone footprint, sized from the camera and
   the video shape) on a part of the grid no other drone holds, names the zone after the clip and
   gives it default thresholds. The drone observes it at once (no transit). Reset
   (`{"reset": true}`) clears the source: open alerts of the zone are cleared, the zone and its
   thresholds are deleted and the drone returns to idle (an `IdleSource` that never reads).
3. The four samples are `footage.SAMPLE_CLIPS` (real01 to real04); the library marks them with
   `sample: true` so the web can offer them.
4. The Live map (S02) draws nothing until some drone covers ground. It then shows one card:
   "Please import a video to run Sentinel over it, or select one of the four sample videos to see
   how Sentinel runs." with "Import a video" (opens the drone page with the import panel) and one
   button per sample. Roles that cannot assign a drone see the same text and who to ask.
5. No satellite imagery. The Esri tile layer is removed from `SiteMap`, so no screen draws a place
   that was not measured; the grid origin of the web (`SITE_ORIGIN_LAT_LON`) is 0, 0.
6. The web reads the site configuration again when a drone starts or stops covering ground
   (`onCoverageChange`), so a derived zone appears at once on every screen.

## Left as is

* `VITE_BACKEND=mock` (the self contained proposal defence demo) keeps its scripted data. It is a
  separate build mode and is not the product.
* The photograph and caption on the sign in page are a historical record, not data.

## Tests

Backend `test_ops.py`: seed holds no venue data, a legacy venue is replaced and accounts are kept,
a zone is derived from footage and cleared on reset (the older tests build a fixed test venue in
`install_test_venue`). Web: `LiveEmptyState.test.tsx`, `siteGrid.test.ts`, footage panel tests.

## Latency measurement (2026.12.02 night, four streams on the RTX 4000 Ada)

Soak of 4 minutes to 5 minutes, `eval/pipeline/soak_check.py` with real01 to real04 on D-01 to D-04:

| Run | sample age p95 | end to end p95 the server reports | newest frame max |
| --- | --- | --- | --- |
| before, `max_lag_s` 1.0 | 1345 ms | 1433 ms median, 1565 ms worst | 643 ms |
| after, `SENTINEL_MAX_LAG_S` 0.4 | 1324 ms | 1432 ms median, 1517 ms worst | 621 ms |

Where the time goes, from one stream's `samples.jsonl`: a density sample is ready 0.52 s after its
frame was captured (model time with four processes sharing the GPU, half precision already), and a
new sample arrives every 0.83 s. The engine publishes once per second (SRS 2.7, 1 Hz), so a reading
shown on screen is 0.52 s plus up to one tick old, and the figure counts the re reads of a sample
that is waiting for its successor. Lowering the frame lag changed nothing, so queueing is not the
cause. The newest frame reaches the engine within 0.65 s (inside the 1 s goal); the 1 Hz tick and
the density model time share the rest. Reaching 1 s at p95 needs a faster density model (a smaller
input or TensorRT) or a tick faster than 1 Hz, which the SRS fixes at 1 Hz. The lag knob stays
configurable (`SENTINEL_MAX_LAG_S`, default 1.0). This is a known gap, recorded in the tick list.

Root cause confirmed afterwards: one stream alone has density ready 0.08 s and flow 0.34 s after
capture; with four streams the GPU sits at 90 to 100 percent utilisation and density is ready 0.5 s
after capture. The delay is GPU throughput shared by four streams (flow costs about four times the
density model), not queueing or the tick. The next lever is less GPU work per second (flow at a
lower rate, or a smaller input), which changes risk inputs and needs an F1 check first; not done.

## Latency, second round (2026.12.02 late night): flow width cap and a 2 Hz engine

1. **Flow cost.** `eval/flow_downscale_check.py` (real01 to real04, first 20 s at 1 Hz, camera motion
   removed, reference = the live setting, downscale 0.5, no cap). Flow time per sample, and agreement
   of the cell velocities with the reference (correlation of u and v, mean absolute speed difference):

   | clip (frame) | no cap | cap 960 px | cap 640 px | cap 480 px |
   | --- | --- | --- | --- | --- |
   | real01 (1920 x 1080) | 169 ms | 167 ms (1.00, 1.00, 0.000) | 106 ms (0.99, 0.96, 0.017) | 78 ms (0.97, 0.91, 0.028) |
   | real02 (3840 x 2026) | 3228 ms | 1022 ms (1.00, 1.00, 0.013) | 727 ms (1.00, 1.00, 0.021) | 576 ms (0.99, 0.99, 0.034) |
   | real03 (3840 x 2160) | 365 ms | 114 ms (1.00, 0.94, 0.117) | 74 ms (0.99, 0.82, 0.161) | 57 ms (0.99, 0.72, 0.185) |
   | real04 (1080 x 1920) | 119 ms | 119 ms (same) | 119 ms (same) | 102 ms (1.00, 1.00, 0.002) |

   `max_width: 960` is now in `flow_layer.yaml` (`FarnebackConfig.max_width`, test added): a 4K frame no
   longer takes 3 s per sample. real03 loses some agreement in v (0.94), the price of the cap.
   The soak did not move (end to end median 1416 ms before and after), so flow was not the limit
   at four streams; it was a risk for 4K clips.
2. **One stream is not faster.** One drone alone: end to end median 1171 ms, two drones 1122 ms, four
   1416 ms. The floor is the 1 Hz sampling of the models plus the 1 Hz engine tick, not the GPU.
3. **Engine at 2 Hz** (`TICK_S` 0.5): the engine reads the streams and publishes twice a second, so a
   reading reaches the map up to half a second after it is ready instead of up to a second. History,
   replay and the stored zone series stay at one summary per second (`RECORD_S`), as the SRS asks. The
   latency figure now counts a reading once, when it first reaches the map.

| run (four streams, 4 minutes) | sample age p95 | end to end p95 the server reports (median, worst) | newest frame max |
| --- | --- | --- | --- |
| 1 Hz engine | 1392 ms | 1416 ms, 1541 ms | 657 ms |
| 2 Hz engine | 1364 ms | **1048 ms**, 1228 ms | 608 ms |

The goal of 1000 ms is missed by 48 ms at the median of the p95 figures. A 4 Hz engine would pass but
the map feed already carries every cell twice a second; the next lever is sending only changed cells.

**F1 and count error are unchanged by these edits.** Only the flow resolution cap on 4K clips and the
engine read rate changed; the density, points and risk models and thresholds are untouched, so the
numbers stay: Model B points F1 at 10 px on DroneCrowd val 0.8715 (epoch 5), risk proxy zone tick F1
val 0.866 and test 0.801 (decision 0034), A count error on real footage in section 8 of 0035.
