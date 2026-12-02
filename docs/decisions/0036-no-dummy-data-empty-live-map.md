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
