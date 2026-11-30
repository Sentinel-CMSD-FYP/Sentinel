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
