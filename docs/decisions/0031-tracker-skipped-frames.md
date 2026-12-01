# 0031 The tracker with skipped Model B frames
Date: 2026-12-01   Owner: Ahmed
Context: sprint task a6. Live, B processes only some frames, irregularly. The tracker counted every processed frame as one step, so after a skip it predicted too little movement and let a lost track live longer than `max_age_s`. Saved live points and tracks also flickered on replay (`max_age_frames` 1 with skipped frames).

## Rule, fixed before the measurement
`PointTracker.update` takes `steps`, the number of B sampling intervals since the last update: it predicts that many intervals and adds the skipped ones to the miss count (without resetting a new track's hits). `steps` = 1 is the old behaviour.
Measured on DroneCrowd val (10 clips, B's saved fp32 points) with each frame kept at random with probability p in {0.5, 0.2, 0.1}, seeds 0, 1, 2, old against new. **The tracks module uses the new behaviour only if at every p the filtered count error is at most 1 point worse and ids per person is not higher.** Reported as well: GT-people coverage and purity. Test is not touched.

## Result: not adopted
`eval/live_gap_check.py`, means over 10 val clips and seeds 0 to 2; B was trained on these clips, so only old against new means anything. Filtered = ids seen in at least `ceil(45 p)` processed frames.

| p (frames kept) | tracker | count error, filtered | count error, every id | ids per person | coverage | purity |
|---|---|---|---|---|---|---|
| 0.5 | old | 12.91 % | 25.58 % | 1.256 | 0.874 | 0.948 |
| 0.5 | steps | 12.70 % | 31.46 % | 1.315 | 0.875 | 0.940 |
| 0.2 | old | 10.95 % | 20.41 % | 1.203 | 0.837 | 0.935 |
| 0.2 | steps | 13.17 % | 21.49 % | 1.215 | 0.847 | 0.920 |
| 0.1 | old | 16.86 % | 25.30 % | 1.233 | 0.803 | 0.890 |
| 0.1 | steps | 16.77 % | 20.66 % | 1.194 | 0.812 | 0.901 |

The rule fails at p = 0.5 (more ids per person) and p = 0.2 (filtered error 2.2 points worse). **The tracks module keeps the old behaviour.** `steps` stays in the tracker as an option, default 1, with tests; nothing calls it with another value in the pipeline. Why it does not help was not investigated.
So the plan's "max age in seconds" is converted assuming B's configured sampling; under live skipping a lost track can live longer than 3 s. That stays a stated limit.

## Stable ids with frames removed
`ml/tests/test_tracker_skips.py`: two synthetic heads walking at a steady speed keep their ids when most frames are removed. Synthetic and easy; the table above is the evidence on real footage, where ids per person rise above 1.

## Replay flicker: fixed
The `points` and `tracks` layers now set `max_age_frames` to the 90th percentile of the gaps between processed frames (at least the configured value, at most 25 frames), so a saved live stream no longer blanks between samples. With every frame processed the value stays 1. A gap longer than that still shows as a gap. Not checked on a real live recording.
Open issues: identity metrics at irregular rates; a live replay watched by a person.
