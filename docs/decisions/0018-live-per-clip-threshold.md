# 0018 Live version of the per-clip score threshold: protocol (fixed before it runs)
Date: 2026-11-30   Owner: Ahmed
Context: decision 0017 scored candidate C offline: the clip's median score `m` came from the first 100 frames and was applied to the whole clip, which a live stream cannot do. This adds a live (causal) version inside the tracker and checks it on val only.

## Design
New opt-in tracker settings (all off by default, so no existing result or config changes): `adaptive_r` (None = off), `adaptive_floor` (0.20), `adaptive_frames` (100). With `adaptive_r` set, `score_thr` is the cap. On every processed frame the tracker adds that frame's point scores >= `adaptive_floor` to a buffer while fewer than `adaptive_frames` frames have been seen; the threshold for the frame is `clamp(adaptive_r x median(buffer), floor, score_thr)`; after `adaptive_frames` frames the median is frozen. Only the current and earlier frames are used. A frame with an empty buffer uses the cap. `adaptive_r` = 0.7237, the value calibrated on val in decision 0016 (not recalibrated).

## Acceptance rule (val only; the test split is not touched)
The live version is accepted if, on the 10 val clips with the frozen tracker, its mean filtered (>= 45 frames) count error is at most **1.0 point above offline C** (6.8 %) and its mean GT-people coverage is at least **0.88**. If it fails, the offline C result stays and the live version is not used.

## Limits stated in advance
- Val cannot show the gain on unseen footage; it can only show the live version behaves like offline C.
- The live version has not been scored on test. Scoring it there would be a fourth look. Until then the test result of 0017 applies to offline C only.
- The first frames of a stream use a threshold estimated from few points, so their tracks can differ from offline C.

## Result (run 2026-11-30, `eval/score_thr_live_check.py`)
Source: DroneCrowd val, 10 clips, frozen tracker, B trained on these clips.
| | count error, every ID | count error, >= 45 frames | ids per person | coverage |
|---|---|---|---|---|
| reference (fixed 0.35) | 54.7 % | 11.2 % | 1.55 | 0.904 |
| offline C | 66.9 % | 6.8 % | 1.67 | 0.924 |
| **live C** | 67.1 % | **6.8 %** | 1.67 | 0.924 |
**Accepted** by the rule above. The live version matches offline C on val.

## How to use it (opt-in; the pipeline default is unchanged)
`build_module("tracks", ..., adaptive_r=0.7237)` or `replace(TrackerConfig(...), adaptive_r=0.7237)`. Changing the pipeline default is a team decision and should follow a GPU B+E benchmark (not run yet) and one more check on footage we have not tuned on.
Evidence: `data/outputs/score_thr_candidates/live_check.json`; tests `ml/tests/test_adaptive_threshold.py`.

## Speed with the live threshold (2026-11-30, RTX 4000 Ada, no other compute job listed before the run)
Source: `eval/benchmark_be.py`, DroneCrowd test clips 11, 15, 16, 17 (as in decisions 0012 and 0014), 250 timed frames per stream after 10 warm-up, frame_stride 1, net 1920x1088. Tracker configs: `tracker_selected_e2.yaml` (fixed 0.35, "ref") and `tracker_live_c.yaml` (same plus `adaptive_r` 0.7237, "live C"). Code: `dbbc66c` plus the config file committed afterwards. Script and log: `data/outputs/e6/step_live_c.sh`, `live_c_bench.log`; results `data/outputs/benchmark/livec_*.json`. Lowest stream, average FPS (p95 in brackets); target 5 per stream:

| B precision | streams | fixed 0.35 | live C | change |
|---|---|---|---|---|
| fp32 | 1 | 10.10 (10.04) | 9.97 (9.92) | -1.3 % |
| fp32 | 3 | 4.50 (3.68) | 4.50 (3.68) | 0 |
| fp32 | 4 | 3.35 (2.74) | 3.28 (2.63) | -2.1 % |
| fp16 | 1 | 13.23 (13.14) | 12.70 (12.61) | -4.0 % |
| fp16 | 3 | 5.72 (5.02) | 5.67 (4.92) | -0.9 % |
| fp16 | 4 | 4.31 (3.86) | 4.17 (3.75) | -3.2 % |

- The live threshold costs 0 to 4 % of speed, so it does not change which targets are met: 1 stream meets 5 FPS in both precisions; 3 streams meet it only with fp16 (5.67 average, p95 4.92 just under); 4 streams miss in both.
- One run per setting, so differences of a few percent are within normal run-to-run variation.
- Not measured: tracking accuracy at these frame rates, runs with teammates' jobs, the effect of the threshold on the number of tracks shown to the user.
