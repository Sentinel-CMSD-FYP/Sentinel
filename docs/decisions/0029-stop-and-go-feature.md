# 0029 The stop-and-go feature
Date: 2026-12-01   Owner: Ahmed
Context: sprint task a8: the share of tracks per zone that alternate between stopped and moving, from Model E's tracks (decision 0022, section 5).
Decision (settings in `ml/configs/risk.yaml`, **not tuned**):
- One speed per second per track: displacement over 1 s minus the camera's shift, in m/s on the ground (assumed 60 m, 84 degrees unless the clip states them). Look back 10 s.
- **Stopped below 0.2 m/s, moving above 0.5 m/s**; in between a track keeps its state, so jitter around one threshold counts no change. A missing step forgets the state.
- Sources: 0.2 m/s is the "fully stopped" cut-off of a motion-capture study of pedestrian stopping and starting (https://www.sciencedirect.com/science/article/pii/S2214367X23001102, **seen only as a search summary, full text not read**); 0.5 m/s is used as a stopping threshold on trajectory data (arXiv 2502.16847, sentence checked). A single-file experiment used 0.05 m/s (arXiv 1602.03053). There is no standard value.
- A track alternates with at least 2 state changes (moving, stopped, moving or the reverse). It needs at least 5 speeds. A zone is judged with at least 3 such tracks that are at least half of B's points there.
- Camera shift in the pipeline: D's fitted shift per sample, taken as constant for that second. Without an estimate the step has no speed; stillness of the camera is never assumed. Zoom and rotation are not removed.
- Where the zone counts come from A (dense frames) the coverage rule compares with A's counts.
- The feature is optional: `stop_go_valid` says where it exists. The rule score does not use it.

Evidence:
- Unit tests on synthetic tracks with known pulses: `ml/tests/test_stop_go.py`.
- Sanity run on real footage, `eval/stop_go_check.py`, **DroneCrowd val, 10 clips, saved Model E tracks (2026-10-16 run), saved per-frame camera shifts, assumed camera**, against the same code on ground-truth tracks. This is not an accuracy figure: there are no stop-and-go labels, and B was trained on these clips, so it is optimistic.

| 10 val clips | Model E tracks | ground-truth tracks |
|---|---|---|
| 1 s speed samples | 13,938 | 16,696 |
| median speed (m/s) | 0.529 | 0.522 |
| share below 0.2 / above 0.5 m/s | 19.4 % / 53.6 % | 19.0 % / 53.0 % |
| judged zone-ticks (20 ticks in all) | 235 | 365 |
| mean stop-and-go share in judged zones | 0.033 | 0.032 |

  At the 230 zone-ticks judged by both: mean absolute difference 0.043, Pearson r 0.40; non-zero in both at 9 (E non-zero 31, ground truth 40).
- One speed plot looked at (`clip_089`, the four tracks with most changes): speeds fall smoothly to a stop and rise again, so those changes are not single-sample jitter.

Reading: the overall speed distribution of E's tracks is close to the ground truth, but **the per-zone share agrees only weakly**, and E judges fewer zones (it loses tracks). Treat `stop_go` as a noisy input; its value to a risk model is unproven.
Alternatives & why not: frame-to-frame speed (a 3 px jitter is several m/s at 25 fps); one threshold (counts jitter as pulses); assuming a still camera (a 1 px per frame drift is about 1.4 m/s at the assumed height).
Open issues: thresholds and window on validation once simulation labels exist; 10 s may be too short to see crowd stop-and-go waves (their period was not checked in Helbing et al. 2007); live use needs the camera shift on every step; zoom and rotation.
