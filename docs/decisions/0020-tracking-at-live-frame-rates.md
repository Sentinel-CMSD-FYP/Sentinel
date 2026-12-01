# 0020 Tracking quality at live frame rates: protocol (fixed before it runs)
Date: 2026-11-30   Owner: Ahmed
Context: with several streams on one GPU, B and E process only some frames (decision 0015: about 2 of every 5 frames with 1 stream, about 1 of every 6 to 10 with 3 or 4). Every tracking number so far was measured on all frames. This measures what a slower frame rate does to the count error. It is a measurement, not a tuning step: nothing is selected and no setting changes.

## Method
- Source: DroneCrowd val, 10 clips, B's saved fp32 points (every frame, scores down to 0.05). Val is optimistic (B trained on these clips), so only the difference between settings and strides means anything. Test is not touched.
- Simulated slow stream: the tracker is given every k-th frame, k in {1, 2, 3, 6, 10} (25 / k frames per second of video: 25, 12.5, 8.3, 4.2, 2.5). The points file header says `frame_stride` k so `max_age_s` 3.0 means 3 seconds of video, as in the pipeline. This simulates regular skipping; a real busy GPU skips irregularly.
- Ground truth is cut to the same frames (people and counts are those visible in the processed frames).
- The 45-frame filter becomes `ceil(45 / k)` processed frames, so it keeps meaning "about 1.8 seconds of video".
- Two trackers, everything else frozen: fixed `score_thr` 0.35 (`tracker_selected_e2.yaml`) and the live per-stream threshold (`tracker_live_c.yaml`, decision 0018).
- Reported for each: count error with the filter, count error for every ID, ids per person, GT-people coverage.
- `min_hits` (3 processed frames) and `adaptive_frames` (100 processed frames) are in processed frames, not seconds, and are not changed here. At k = 10 they mean about 1.2 s and 40 s of video, which is part of what is being measured.

## No pass or fail rule
The 25 % target applies to full-rate tracking. This only shows how the result changes. If it degrades a lot, that becomes a stated limit and a next step, decided separately.

## Result (run 2026-11-30, `eval/live_rate_check.py`, CPU only)
Source: DroneCrowd val, 10 clips, B fp32 points, frozen tracker; B trained on these clips. Regular frame skipping, not a real busy GPU. Filter = about 1.8 s of video (`ceil(45 / k)` processed frames).

| every k-th frame | video fps | tracker | count error, filtered | count error, every ID | ids per person | coverage |
|---|---|---|---|---|---|---|
| 1 | 25 | fixed 0.35 | 11.6 % | 40.4 % | 1.40 | 0.890 |
| 1 | 25 | live C | 6.6 % | 54.1 % | 1.54 | 0.911 |
| 2 | 12.5 | fixed 0.35 | 14.0 % | 22.5 % | 1.23 | 0.873 |
| 2 | 12.5 | live C | 7.4 % | 32.1 % | 1.32 | 0.902 |
| 3 | 8.3 | fixed 0.35 | 14.9 % | 15.0 % | 1.15 | 0.866 |
| 3 | 8.3 | live C | 7.9 % | 24.3 % | 1.24 | 0.901 |
| 6 | 4.2 | fixed 0.35 | 18.1 % | 8.2 % | 1.05 | 0.845 |
| 6 | 4.2 | live C | 11.3 % | 12.6 % | 1.13 | 0.880 |
| 10 | 2.5 | fixed 0.35 | 20.8 % | 6.3 % | 0.99 | 0.822 |
| 10 | 2.5 | live C | 13.5 % | 7.8 % | 1.07 | 0.865 |

What it shows (val, so only the differences matter):
- The filtered count error rises slowly as frames are skipped: live C goes from 6.6 % at 25 fps to 7.4 % at 12.5 fps (about the 1-stream case) and 13.5 % at 2.5 fps (about the 3 to 4 stream case). The fixed threshold is worse at every rate and degrades more (11.6 % to 20.8 %).
- Coverage of real people falls with skipping (live C 0.911 to 0.865). At 2.5 fps people are missed more, and part of why the unfiltered error falls is that tracks break less often because there are fewer frames to break in, not because identities are better.
- The count error is not an identity measure. Identity quality (IDF1, ID switches) at these rates was not measured.
- The pattern is the same on both trackers, so the live threshold's gain holds at slow rates on val. Whether it holds on unseen footage is not shown.
- Not measured: irregular frame drops of a real busy GPU; test split; IDF1.
Evidence: `data/outputs/score_thr_candidates/live_rate_check.json`; tests `ml/tests/test_live_rate_check.py`.
