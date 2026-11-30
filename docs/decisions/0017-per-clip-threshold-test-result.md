# 0017 Per-clip score threshold: test result
Date: 2026-11-30   Owner: Ahmed
Context: decision 0016 fixed the rule before any run. On val the rule chose candidate C (per-clip threshold). This is the single test scoring of C. Run with `eval/score_thr_test.py`, `ml/configs/score_thr_test.yaml`, then `eval/track_count_error.py` on the same tracks.
Decision: C is the tracker's score threshold from here on (for DroneCrowd-style footage); it is a candidate for the team pipeline, not yet in it.

## Result (source: DroneCrowd official test split, 30 clips, 5,092 people, frozen tracker `tracker_selected.yaml` apart from the score threshold, B released weights)
**This is the third look at the test split and it is not blind.** The cause was found by looking at the test clips (decision 0016), and test was scored twice before (run 1: 38.7 %, run 2: 37.9 %). The rule and the constant `r` = 0.7237 were fixed on val.

| | run 1 (fixed 0.35, same tracker) | run 2 (fixed 0.35, max_age 3 s) | **C (per clip)** |
|---|---|---|---|
| Count error, >= 45 frames (the target's measure), all 30 clips | 38.7 % | 37.9 % | **16.8 %** (median 11.6 %) |
| Same, day clips only (27) | 35.6 % | 35.2 % | 16.0 % |
| Count error, every ID | 48.5 % | 35.2 % | 104.5 % |
| IDs per person, every ID | n/a | 1.15 | 2.05 |
| Clips with filtered error <= 35 % / <= 25 % | 17 / 11 | 17 / 12 | 25 / 22 |
| HOTA, mean over clips (IoU 0.5, >= 45 frames) | 0.297 | 0.299 | 0.361 |
| IDF1, mean over clips | 0.378 | 0.382 | 0.465 |
| DetA / AssA | 0.235 / 0.408 | 0.239 / 0.406 | 0.309 / 0.434 |
| ID switches (totals, >= 45 frames) | 3,215 | 3,611 | 5,120 |
| IDs output (>= 45 frames) / GT people | 3,470 / 5,092 | 3,455 / 5,092 | 5,246 / 5,092 |

Night clips (69, 70, 74, out of scope per the supervisor): filtered 24.3 % (3 clips).

## Against the targets (both unsigned, pending the supervisor)
- 35 % (provisional): **met**, 16.8 %.
- 25 % (draft sheet, stretch): **met**, 16.8 %.
Read this with the limits below before using it.

## What the number does and does not mean
- **The improvement is real in the detections:** DetA rose from 0.239 to 0.309 and IDF1 from 0.382 to 0.465, so more of the right people are now followed. Day-only the error is 16.0 %.
- **The count is close to the truth partly by cancellation.** 5,246 long IDs for 5,092 people looks right, but there are still 5,120 ID switches (about 1 per person), more than before because more people are now tracked. Long fragments of one person offset the people still missed. The count error therefore does not prove identities are stable. ID stability stays "met by eye only".
- **Unfiltered, the picture is worse:** 2.05 IDs per person (104.5 % error). Only the 45-frame filter removes the short fragments. The filter needs the whole clip, so it is an offline measure.
- **Not blind and not unseen:** the rule was found on test clips. A fair estimate for unseen footage needs our own footage or a clean split.
- **C is computed offline here.** The median score uses the clip's first 100 frames and is applied to the whole clip. A live version would use a running median for the first 100 frames; this has not been tested.
- **Speed:** B+E FPS with C has not been run on the GPU. The tracker alone was timed on this PC's CPU (clips 11, 22, 111, 17, 1,200 frames, one run each): 499 frames/s with the fixed 0.35 and 288 frames/s with C, about 3.5 ms per frame against roughly 100 ms per frame for B+E at 10 FPS. B's cost does not change. The full B+E number still needs the GPU benchmark.
- **Run 2 differs from this run in `max_age`** (3 s against 25 frames). The clean comparison is run 1 (same tracker, fixed 0.35).
- The released B weights were probably selected using test frames (decision 0003), so B's test numbers may be slightly optimistic.

Evidence: `data/outputs/trackeval_c/test/results.json`, `data/outputs/track_count_error_c/test/track_count_error.{json,csv}`, `data/outputs/score_thr_candidates/results.json` (val). Commands: `python eval/score_thr_test.py --config ml/configs/score_thr_test.yaml --allow-test`, `python eval/track_count_error.py --config ... --split test --tracks-dir data/outputs/tracks_c/test --tracker-config ml/configs/tracker_selected.yaml`.
Alternatives & why not: retraining B (needs GPU and a fixed Kaggle budget); changing the metric.
Open issues: supervisor sign-off on 25 % or 35 %; C in the team pipeline and its speed; an unseen-footage check.
